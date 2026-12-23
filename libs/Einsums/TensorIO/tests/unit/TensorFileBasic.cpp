//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file TensorFileBasic.cpp
/// @brief Unit tests for the .etn tensor file format and TensorFile class.

#include <Einsums/Comm/Collectives.hpp>
#include <Einsums/Comm/Runtime.hpp>
#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorAlgebra/Detail/Index.hpp>
#include <Einsums/TensorIO/Checkpoint.hpp>
#include <Einsums/TensorIO/DistributedTensorFile.hpp>
#include <Einsums/TensorIO/GraphIO.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "FileCalls.hpp"

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::tensor_io;

// Helper: create a temp file path and clean up after test.
// Uses per-rank paths for serial TensorFile tests to avoid contention under MPI.
namespace {
struct TempFile {
    std::string path;
    bool        distributed; ///< True for distributed tests (shared path across ranks)
    TempFile(std::string const &name = "test.etn", bool dist = false) : distributed(dist) {
        if (dist) {
            // Shared path: all ranks use the same file
            path = (std::filesystem::temp_directory_path() / ("einsums_test_" + name)).string();
        } else {
            // Per-rank path to avoid contention
            path = (std::filesystem::temp_directory_path() / ("einsums_test_r" + std::to_string(comm::world_rank()) + "_" + name)).string();
        }
    }
    ~TempFile() { std::remove(path.c_str()); }
};

/// Call @p fn with a value of each supported element type in turn.
template <typename Fn>
void for_each_scalar_type(Fn &&fn) {
    std::apply([&](auto... tags) { (fn(tags), ...); }, testing::AllScalarTypes{});
}

/// Overwrite one field of the named entry's record in a closed .etn file, to stand in for a damaged file.
template <typename Field>
void patch_entry_field(std::string const &path, std::string const &name, size_t field_offset, Field value) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    REQUIRE(f.good());
    FileHeader header{};
    f.read(reinterpret_cast<char *>(&header), sizeof(header));
    for (uint32_t i = 0; i < header.num_tensors; ++i) {
        auto const  record = static_cast<std::streamoff>(header.entry_table_offset + i * sizeof(TensorEntry));
        TensorEntry entry{};
        f.seekg(record);
        f.read(reinterpret_cast<char *>(&entry), sizeof(entry));
        if (entry.get_name() == name) {
            f.seekp(record + static_cast<std::streamoff>(field_offset));
            f.write(reinterpret_cast<char const *>(&value), sizeof(value));
            REQUIRE(f.good());
            // Checksum the damage, as a writer that recorded it would have, so a reader sees the
            // record itself rather than a table torn by a crash.
            if (header.version >= ETN_VERSION_CHECKSUMS) {
                std::vector<TensorEntry> table(header.num_tensors);
                f.seekg(static_cast<std::streamoff>(header.entry_table_offset));
                f.read(reinterpret_cast<char *>(table.data()), static_cast<std::streamsize>(table.size() * sizeof(TensorEntry)));
                header.table_crc  = tensor_io::detail::crc32c(table.data(), table.size() * sizeof(TensorEntry));
                header.header_crc = tensor_io::detail::header_checksum(header);
                f.seekp(0);
                f.write(reinterpret_cast<char const *>(&header), sizeof(header));
                REQUIRE(f.good());
            }
            return;
        }
    }
    FAIL("entry " << name << " not found in " << path);
}
} // namespace

// ═══════════════════════════════════════════════════════════════════════════════
// Format sanity
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("Format - header and entry sizes", "[TensorIO][Format]") {
    CHECK(sizeof(FileHeader) == 64);
    CHECK(sizeof(TensorEntry) == 160);
    CHECK(ETN_DATA_ALIGNMENT == 64);
}

TEST_CASE("Format - header init and validate", "[TensorIO][Format]") {
    FileHeader h;
    h.init();
    CHECK(h.is_valid());
    // A new file starts at the version every release reads; an entry stored in another order is
    // what moves it to ETN_VERSION.
    CHECK(h.version == ETN_VERSION_DECLARED_ORDER);
    CHECK(h.num_tensors == 0);
}

TEST_CASE("Format - dtype mapping", "[TensorIO][Format]") {
    CHECK(dtype_for<float>() == DType::Float32);
    CHECK(dtype_for<double>() == DType::Float64);
    CHECK(dtype_for<std::complex<float>>() == DType::Complex64);
    CHECK(dtype_for<std::complex<double>>() == DType::Complex128);
    CHECK(dtype_for<int32_t>() == DType::Int32);
    CHECK(dtype_for<int64_t>() == DType::Int64);

    CHECK(dtype_size(DType::Float32) == 4);
    CHECK(dtype_size(DType::Float64) == 8);
    CHECK(dtype_size(DType::Complex128) == 16);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Write and read round-trip
// ═══════════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("TensorFile - write and read matrix", "[TensorIO][RoundTrip]", testing::AllScalarTypes) {
    TempFile const tmp("matrix.etn");

    auto A = create_random_tensor<TestType>("A", 10, 8);

    // Write
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
        CHECK(out.num_tensors() == 1);
    }

    // Read back
    auto B = create_zero_tensor<TestType>("B", 10, 8);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        CHECK(in.contains("A"));
        CHECK(in.num_tensors() == 1);
        CHECK(in.dims("A") == std::vector<size_t>{10, 8});
        CHECK(in.dtype("A") == dtype_for<TestType>());

        in.read("A", B);
    }

    // Verify
    for (size_t i = 0; i < A.size(); i++) {
        CHECK(A.data()[i] == B.data()[i]);
    }
}

TEMPLATE_LIST_TEST_CASE("TensorFile - write and read vector", "[TensorIO][RoundTrip]", testing::AllScalarTypes) {
    TempFile const tmp("vector.etn");

    auto V = create_random_tensor<TestType>("V", 100);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("V", V);
    }

    // Start from a different extent: read resizes the destination to the stored dims.
    auto W = create_zero_tensor<TestType>("W", 7);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read("V", W);
    }

    REQUIRE(W.dim(0) == 100);
    for (size_t i = 0; i < V.size(); i++) {
        CHECK(V.data()[i] == W.data()[i]);
    }
}

TEMPLATE_LIST_TEST_CASE("TensorFile - write and read rank-4 tensor", "[TensorIO][RoundTrip]", testing::AllScalarTypes) {
    TempFile const tmp("rank4.etn");

    auto T = create_random_tensor<TestType>("T", 4, 3, 5, 2);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("T", T);
    }

    auto U = create_zero_tensor<TestType>("U", 4, 3, 5, 2);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read("T", U);
    }

    for (size_t i = 0; i < T.size(); i++) {
        CHECK(T.data()[i] == U.data()[i]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Multiple tensors in one file
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("TensorFile - multiple tensors", "[TensorIO][Multi]") {
    TempFile const tmp("multi.etn");

    auto A = create_random_tensor<double>("A", 10, 10);
    auto B = create_random_tensor<float>("B", 20);
    auto C = create_random_tensor<double>("C", 3, 3, 3);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
        out.write("B", B);
        out.write("C", C);
        CHECK(out.num_tensors() == 3);
    }

    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        CHECK(in.num_tensors() == 3);
        CHECK(in.contains("A"));
        CHECK(in.contains("B"));
        CHECK(in.contains("C"));
        CHECK_FALSE(in.contains("D"));

        auto names = in.tensor_names();
        CHECK(names.size() == 3);

        auto A2 = create_zero_tensor<double>("A2", 10, 10);
        auto B2 = create_zero_tensor<float>("B2", 20);
        auto C2 = create_zero_tensor<double>("C2", 3, 3, 3);

        in.read("A", A2);
        in.read("B", B2);
        in.read("C", C2);

        for (size_t i = 0; i < A.size(); i++)
            CHECK(A.data()[i] == A2.data()[i]);
        for (size_t i = 0; i < B.size(); i++)
            CHECK(B.data()[i] == B2.data()[i]);
        for (size_t i = 0; i < C.size(); i++)
            CHECK(C.data()[i] == C2.data()[i]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Slice reads
// ═══════════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("TensorFile - read_slice 2D", "[TensorIO][Slice]", testing::AllScalarTypes) {
    TempFile const tmp("slice2d.etn");

    auto A = create_random_tensor<TestType>("A", 20, 16);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    // Read a 5x8 slice starting at (3, 4)
    auto slice = Tensor<TestType, 2>("slice", 5, 8);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read_slice<TestType, 2>("A", slice, {{{3, 8}, {4, 12}}});
    }

    for (size_t i = 0; i < 5; i++)
        for (size_t j = 0; j < 8; j++)
            CHECK(slice(i, j) == A(3 + i, 4 + j));
}

TEST_CASE("TensorFile - a slab is read in as few runs as its shape allows", "[TensorIO][Slice]") {
    // The walk visited one run per element of every axis after the first, so a slab of the last
    // axis, one contiguous range of the file, was read in dims[1] x ... separate calls. A run now
    // takes in every leading axis the slab covers whole and the first axis it does not.
    std::vector<size_t> const dims{4, 3, 5};
    using Ranges = std::vector<std::pair<size_t, size_t>>;
    struct Case {
        Ranges      ranges;
        std::size_t runs;
    };
    std::vector<Case> const cases{
        {.ranges = {{0, 4}, {0, 3}, {0, 5}}, .runs = 1},  // the whole tensor
        {.ranges = {{0, 4}, {0, 3}, {1, 4}}, .runs = 1},  // a block of the last axis
        {.ranges = {{0, 4}, {1, 3}, {0, 5}}, .runs = 5},  // a block of the middle axis
        {.ranges = {{1, 3}, {0, 3}, {0, 5}}, .runs = 15}, // a block of the first axis
        {.ranges = {{0, 4}, {0, 2}, {1, 3}}, .runs = 2},  // first whole, the others partial
        {.ranges = {{2, 3}, {1, 2}, {4, 5}}, .runs = 1},  // one element
    };
    for (auto const &[ranges, runs] : cases) {
        CAPTURE(ranges);
        // File element index for each destination element, from the visits.
        std::vector<std::size_t> read;
        std::size_t              visits = 0;
        tensor_io::detail::walk_slab<double>(0, dims, ranges, [&](uint64_t file_off, size_t dst_off, size_t bytes) {
            ++visits;
            CHECK(dst_off == read.size() * sizeof(double));
            for (std::size_t n = 0; n < bytes / sizeof(double); ++n) {
                read.push_back(file_off / sizeof(double) + n);
            }
        });
        // The slab's elements in column-major order over its own extents.
        std::vector<std::size_t> want;
        for (std::size_t k = ranges[2].first; k < ranges[2].second; ++k) {
            for (std::size_t j = ranges[1].first; j < ranges[1].second; ++j) {
                for (std::size_t i = ranges[0].first; i < ranges[0].second; ++i) {
                    want.push_back(i + (j * dims[0]) + (k * dims[0] * dims[1]));
                }
            }
        }
        CHECK(read == want);
        CHECK(visits == runs);
    }
}

TEMPLATE_LIST_TEST_CASE("TensorFile - read_slice 1D", "[TensorIO][Slice]", testing::AllScalarTypes) {
    TempFile const tmp("slice1d.etn");

    auto V = create_random_tensor<TestType>("V", 100);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("V", V);
    }

    auto slice = Tensor<TestType, 1>("slice", 20);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read_slice<TestType, 1>("V", slice, {{{10, 30}}});
    }

    for (size_t i = 0; i < 20; i++)
        CHECK(slice(i) == V(10 + i));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Error handling
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("TensorFile - read nonexistent tensor throws", "[TensorIO][Error]") {
    TempFile const tmp("empty.etn");

    {
        TensorFile const out(tmp.path, TensorFile::Mode::Write);
        // Don't write anything
    }

    auto       A = Tensor<double, 2>("A", 3, 3);
    TensorFile in(tmp.path, TensorFile::Mode::Read);
    REQUIRE_THROWS(in.read("nonexistent", A));
}

// Every typed copy out of (or into) an entry compares the stored dtype with the tensor's, and a
// compile-time rank with the stored rank, before it touches memory. Without the check a
// complex128 entry read into a float32 tensor wrote four times the destination's size, and
// same-width pairs (float64 and complex64) silently reinterpreted the bits.
TEMPLATE_LIST_TEST_CASE("TensorFile - every read rejects a dtype mismatch", "[TensorIO][Error][DType]", testing::AllScalarTypes) {
    TempFile const tmp("dtype_mismatch.etn");

    auto A = create_random_tensor<TestType>("A", 4, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
        out.write_local("L", A, 0, 1);
    }

    TensorFile        in(tmp.path, TensorFile::Mode::Read);
    std::string const stored(dtype_name(dtype_for<TestType>()));

    for_each_scalar_type([&](auto tag) {
        using U = decltype(tag);
        if constexpr (!std::is_same_v<U, TestType>) {
            std::string const requested(dtype_name(dtype_for<U>()));
            INFO("stored " << stored << ", requested " << requested);

            auto dst = create_zero_tensor<U>("dst", 2, 2);
            REQUIRE_THROWS_AS(in.read("A", dst), std::invalid_argument);
            REQUIRE_THROWS_WITH(in.read("A", dst), Catch::Matchers::ContainsSubstring("TensorFile::read") &&
                                                       Catch::Matchers::ContainsSubstring("'A'") &&
                                                       Catch::Matchers::ContainsSubstring("holds " + stored + " data") &&
                                                       Catch::Matchers::ContainsSubstring("the tensor holds " + requested));
            REQUIRE_THROWS_AS((in.read_slice<U, 2>("A", dst, {{{0, 2}, {0, 2}}})), std::invalid_argument);
            REQUIRE_THROWS_AS(in.read_local("L", dst, 0), std::invalid_argument);

            // The rejection happens before the destination is resized or written.
            REQUIRE(dst.dim(0) == 2);
            REQUIRE(dst.dim(1) == 2);
            for (size_t i = 0; i < dst.size(); ++i) {
                CHECK(dst.data()[i] == U{0});
            }

            GeneralRuntimeTensor<U, std::allocator<U>> rt("rt", std::vector<size_t>{2, 2});
            rt.zero();
            REQUIRE_THROWS_AS(in.read("A", rt), std::invalid_argument);
            REQUIRE_THROWS_AS(in.read_slice("A", rt, {{0, 2}, {0, 2}}), std::invalid_argument);
            REQUIRE(rt.rank() == 2);
            REQUIRE(rt.dim(0) == 2);
            REQUIRE(rt.dim(1) == 2);
        }
    });
}

TEMPLATE_LIST_TEST_CASE("TensorFile - write_slice rejects a dtype mismatch and leaves the entry intact", "[TensorIO][Error][DType]",
                        testing::AllScalarTypes) {
    TempFile const tmp("dtype_mismatch_write.etn");

    auto A = create_random_tensor<TestType>("A", 4, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        for_each_scalar_type([&](auto tag) {
            using U = decltype(tag);
            if constexpr (!std::is_same_v<U, TestType>) {
                INFO("requested " << dtype_name(dtype_for<U>()));
                auto patch = create_random_tensor<U>("patch", 2, 2);
                REQUIRE_THROWS_AS((rw.write_slice<U, 2>("A", patch, {{{0, 2}, {0, 2}}})), std::invalid_argument);

                GeneralRuntimeTensor<U, std::allocator<U>> rt("rt", std::vector<size_t>{2, 2});
                rt.zero();
                REQUIRE_THROWS_AS(rw.write_slice("A", rt, {{0, 2}, {0, 2}}), std::invalid_argument);
            }
        });
    }

    auto back = create_zero_tensor<TestType>("back", 4, 3);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read("A", back);
    }
    for (size_t i = 0; i < A.size(); ++i) {
        CHECK(back.data()[i] == A.data()[i]);
    }
}

TEST_CASE("TensorFile - static-rank reads and writes reject a rank mismatch", "[TensorIO][Error][Rank]") {
    TempFile const tmp("rank_mismatch.etn");

    auto A = create_random_tensor<double>("A", 4, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
        out.write_local("L", A, 0, 1);
    }

    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);

        auto three = create_zero_tensor<double>("three", 2, 2, 2);
        REQUIRE_THROWS_AS(in.read("A", three), std::invalid_argument);
        REQUIRE_THROWS_WITH(in.read("A", three), Catch::Matchers::ContainsSubstring("'A'") &&
                                                     Catch::Matchers::ContainsSubstring("has rank 2") &&
                                                     Catch::Matchers::ContainsSubstring("the tensor has rank 3"));
        REQUIRE_THROWS_AS((in.read_slice<double, 3>("A", three, {{{0, 1}, {0, 1}, {0, 1}}})), std::invalid_argument);
        REQUIRE_THROWS_AS(in.read_local("L", three, 0), std::invalid_argument);
        REQUIRE(three.dim(0) == 2);
        REQUIRE(three.dim(2) == 2);

        auto one = create_zero_tensor<double>("one", 5);
        REQUIRE_THROWS_AS(in.read("A", one), std::invalid_argument);
        REQUIRE_THROWS_AS((in.read_slice<double, 1>("A", one, {{{0, 2}}})), std::invalid_argument);
        REQUIRE_THROWS_AS(in.read_local("L", one, 0), std::invalid_argument);
        REQUIRE(one.dim(0) == 5);

        // Runtime-rank reads take the stored rank, but the ranges must still name every dimension.
        GeneralRuntimeTensor<double, std::allocator<double>> rt("rt", std::vector<size_t>{2, 2});
        REQUIRE_THROWS_AS(in.read_slice("A", rt, {{0, 1}, {0, 1}, {0, 1}}), std::invalid_argument);
    }

    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        auto       patch = create_random_tensor<double>("patch", 2);
        REQUIRE_THROWS_AS((rw.write_slice<double, 1>("A", patch, {{{0, 2}}})), std::invalid_argument);
    }
}

TEST_CASE("TensorFile - slice ranges must lie inside the stored entry", "[TensorIO][Error][Slice]") {
    TempFile const tmp("slab_bounds.etn");

    auto A = create_random_tensor<double>("A", 4, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    {
        TensorFile        in(tmp.path, TensorFile::Mode::Read);
        Tensor<double, 2> slab("slab", 1, 1);
        REQUIRE_THROWS_AS((in.read_slice<double, 2>("A", slab, {{{0, 5}, {0, 3}}})), std::out_of_range);
        REQUIRE_THROWS_AS((in.read_slice<double, 2>("A", slab, {{{0, 4}, {2, 4}}})), std::out_of_range);
        REQUIRE_THROWS_AS((in.read_slice<double, 2>("A", slab, {{{3, 1}, {0, 3}}})), std::invalid_argument);
        REQUIRE(slab.dim(0) == 1);

        GeneralRuntimeTensor<double, std::allocator<double>> rt("rt", std::vector<size_t>{1, 1});
        REQUIRE_THROWS_AS(in.read_slice("A", rt, {{0, 4}, {1, 4}}), std::out_of_range);
        REQUIRE_THROWS_AS(in.read_slice("A", rt, {{2, 1}, {0, 1}}), std::invalid_argument);
    }

    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        auto       patch = create_random_tensor<double>("patch", 2, 2);
        REQUIRE_THROWS_AS((rw.write_slice<double, 2>("A", patch, {{{3, 5}, {0, 2}}})), std::out_of_range);

        GeneralRuntimeTensor<double, std::allocator<double>> rt("rt", std::vector<size_t>{2, 2});
        rt.zero();
        REQUIRE_THROWS_AS(rw.write_slice("A", rt, {{0, 2}, {2, 4}}), std::out_of_range);
    }

    auto back = create_zero_tensor<double>("back", 4, 3);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read("A", back);
    }
    for (size_t i = 0; i < A.size(); ++i) {
        CHECK(back.data()[i] == A.data()[i]);
    }
}

TEST_CASE("TensorFile - a damaged entry record is refused when the file is opened", "[TensorIO][Error]") {
    auto A = create_random_tensor<double>("A", 4, 3);

    // "A" claims twice the bytes its dims hold.
    {
        TempFile const tmp("damaged_size.etn");
        {
            TensorFile out(tmp.path, TensorFile::Mode::Write);
            out.write("A", A);
            out.write("B", A);
        }
        patch_entry_field<uint64_t>(tmp.path, "A", offsetof(TensorEntry, data_size), uint64_t{4 * 3 * sizeof(double) * 2});
        REQUIRE_THROWS_WITH(TensorFile(tmp.path, TensorFile::Mode::Read),
                            Catch::Matchers::ContainsSubstring("damaged") && Catch::Matchers::ContainsSubstring("192"));
    }

    // "B" carries a dtype code outside the enum.
    {
        TempFile const tmp("damaged_dtype.etn");
        {
            TensorFile out(tmp.path, TensorFile::Mode::Write);
            out.write("A", A);
            out.write("B", A);
        }
        patch_entry_field<uint8_t>(tmp.path, "B", offsetof(TensorEntry, dtype), uint8_t{200});
        REQUIRE_THROWS_WITH(TensorFile(tmp.path, TensorFile::Mode::ReadWrite),
                            Catch::Matchers::ContainsSubstring("unknown dtype code 200"));
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Distributed I/O (works with both mock and real MPI)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("DistributedTensorFile - write and read replicated", "[TensorIO][Distributed]") {
    TempFile const tmp("dist_repl.etn", true);

    auto A = create_random_tensor<double>("A", 8, 6);
    // NOLINTNEXTLINE(bugprone-unused-return-value)
    (void)comm::broadcast<double>(std::span<double>(A.data(), A.size()), 0);

    // Write (collective)
    {
        DistributedTensorFile out(tmp.path, DistributedTensorFile::Mode::Write);
        out.write("A", A);
    }

    // Read back (collective)
    auto B = create_zero_tensor<double>("B", 8, 6);
    {
        DistributedTensorFile in(tmp.path, DistributedTensorFile::Mode::Read);
        CHECK(in.contains("A"));
        in.read("A", B);
    }

    for (size_t i = 0; i < A.size(); i++) {
        CHECK(A.data()[i] == B.data()[i]);
    }
}

TEST_CASE("DistributedTensorFile - write_local and read_local", "[TensorIO][Distributed]") {
    TempFile const tmp("dist_local.etn", true);
    int const      rank   = comm::world_rank();
    int const      nprocs = comm::world_size();

    // Each rank has a different-sized local tensor
    size_t const local_rows = 10 + static_cast<size_t>(rank) * 2; // rank 0: 10, rank 1: 12, etc.
    auto         local      = create_random_tensor<double>("local", local_rows, 8);

    // Write (collective)
    {
        DistributedTensorFile out(tmp.path, DistributedTensorFile::Mode::Write);
        out.write_local("data", local);
    }

    // Read back (collective)
    auto restored = create_zero_tensor<double>("restored", local_rows, 8);
    {
        DistributedTensorFile in(tmp.path, DistributedTensorFile::Mode::Read);
        in.read_local("data", restored);
    }

    for (size_t i = 0; i < local.size(); i++) {
        CHECK(local.data()[i] == restored.data()[i]);
    }
}

TEST_CASE("DistributedTensorFile - mixed replicated and local", "[TensorIO][Distributed]") {
    TempFile const tmp("dist_mixed.etn", true);
    int const      rank = comm::world_rank();

    auto global = create_random_tensor<double>("global", 5, 5);
    // NOLINTNEXTLINE(bugprone-unused-return-value)
    (void)comm::broadcast<double>(std::span<double>(global.data(), global.size()), 0);
    auto local = create_random_tensor<double>("local", 3 + static_cast<size_t>(rank), 4);

    {
        DistributedTensorFile out(tmp.path, DistributedTensorFile::Mode::Write);
        out.write("global_tensor", global);
        out.write_local("local_tensor", local);
    }

    auto global2 = create_zero_tensor<double>("global2", 5, 5);
    auto local2  = create_zero_tensor<double>("local2", 3 + static_cast<size_t>(rank), 4);

    {
        DistributedTensorFile in(tmp.path, DistributedTensorFile::Mode::Read);
        CHECK(in.contains("global_tensor"));
        in.read("global_tensor", global2);
        in.read_local("local_tensor", local2);
    }

    for (size_t i = 0; i < global.size(); i++)
        CHECK(global.data()[i] == global2.data()[i]);
    for (size_t i = 0; i < local.size(); i++)
        CHECK(local.data()[i] == local2.data()[i]);
}

TEST_CASE("DistributedTensorFile - reads reject dtype and rank mismatches", "[TensorIO][Distributed][Error]") {
    TempFile const tmp("dist_mismatch.etn", true);

    auto global = create_random_tensor<double>("global", 5, 4);
    auto local  = create_random_tensor<double>("local", 3, 4);
    {
        DistributedTensorFile out(tmp.path, DistributedTensorFile::Mode::Write);
        out.write("G", global);
        out.write_local("L", local);
    }

    DistributedTensorFile in(tmp.path, DistributedTensorFile::Mode::Read);

    auto wrong_type = create_zero_tensor<std::complex<double>>("wrong_type", 2, 2);
    REQUIRE_THROWS_AS(in.read("G", wrong_type), std::invalid_argument);
    REQUIRE_THROWS_WITH(in.read("G", wrong_type), Catch::Matchers::ContainsSubstring("DistributedTensorFile::read") &&
                                                      Catch::Matchers::ContainsSubstring("holds float64 data") &&
                                                      Catch::Matchers::ContainsSubstring("the tensor holds complex128"));
    REQUIRE_THROWS_AS(in.read_local("L", wrong_type), std::invalid_argument);
    REQUIRE(wrong_type.dim(0) == 2);

    auto narrow = create_zero_tensor<float>("narrow", 2, 2);
    REQUIRE_THROWS_AS(in.read("G", narrow), std::invalid_argument);
    REQUIRE_THROWS_AS(in.read_local("L", narrow), std::invalid_argument);

    auto wrong_rank = create_zero_tensor<double>("wrong_rank", 2, 2, 2);
    REQUIRE_THROWS_AS(in.read("G", wrong_rank), std::invalid_argument);
    REQUIRE_THROWS_AS(in.read_local("L", wrong_rank), std::invalid_argument);
    REQUIRE(wrong_rank.dim(2) == 2);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Checkpoint (ComputeGraph integration)
// ═══════════════════════════════════════════════════════════════════════════════

namespace cg = einsums::compute_graph;
using namespace einsums::index;

TEMPLATE_LIST_TEST_CASE("Checkpoint - save and restore graph tensors", "[TensorIO][Checkpoint]", testing::AllScalarTypes) {
    TempFile const tmp("checkpoint.etn");

    auto A = create_random_tensor<TestType>("A", 6, 8);
    auto B = create_random_tensor<TestType>("B", 8, 4);
    auto C = create_zero_tensor<TestType>("C", 6, 4);

    // Build a graph and execute
    cg::Graph graph("ckpt_test");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    graph.execute();

    // Save checkpoint
    checkpoint::save(tmp.path, graph);

    // Corrupt C to verify restore works
    TestType const saved_val = C(0, 0);
    C(0, 0)                  = TestType{-999};
    CHECK(C(0, 0) == TestType{-999});

    // Restore from checkpoint
    checkpoint::restore(tmp.path, graph);
    CHECK(C(0, 0) == saved_val);
}

TEMPLATE_LIST_TEST_CASE("Checkpoint - save subset of tensors", "[TensorIO][Checkpoint]", testing::AllScalarTypes) {
    TempFile const tmp("checkpoint_subset.etn");

    auto A = create_random_tensor<TestType>("A", 5, 5);
    auto B = create_random_tensor<TestType>("B", 5, 5);
    auto C = create_zero_tensor<TestType>("C", 5, 5);

    cg::Graph graph("ckpt_subset");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    graph.execute();

    // Save only C
    checkpoint::save(tmp.path, graph, {"C"});

    // Verify only C is in the file
    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.contains("C"));
    CHECK_FALSE(in.contains("A"));
    CHECK_FALSE(in.contains("B"));
}

TEST_CASE("Checkpoint - restore rejects a checkpoint of another dtype", "[TensorIO][Checkpoint][Error]") {
    TempFile const tmp("checkpoint_dtype.etn");

    auto A = create_random_tensor<double>("A", 3, 4);
    auto B = create_random_tensor<double>("B", 4, 2);
    auto C = create_zero_tensor<double>("C", 3, 2);

    cg::Graph graph("ckpt_double");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    graph.execute();
    checkpoint::save(tmp.path, graph);

    // A graph over the same names in single precision cannot take the double checkpoint.
    auto Af = create_zero_tensor<float>("A", 3, 4);
    auto Bf = create_zero_tensor<float>("B", 4, 2);
    auto Cf = create_zero_tensor<float>("C", 3, 2);

    cg::Graph single("ckpt_float");
    {
        cg::CaptureGuard const guard(single);
        cg::einsum("ik;kj->ij", &Cf, Af, Bf);
    }
    REQUIRE_THROWS_AS(checkpoint::restore(tmp.path, single), std::invalid_argument);
    for (size_t i = 0; i < Cf.size(); ++i) {
        CHECK(Cf.data()[i] == 0.0F);
    }
}

namespace {

/// Fills @p tensor with values distinct across elements and dtypes, so a restore that reads the
/// wrong place or the wrong entry cannot match.
template <typename T>
void fill_distinct(RuntimeTensor<T> &tensor, double offset) {
    for (size_t i = 0; i < tensor.size(); ++i) {
        tensor.data()[i] = static_cast<T>(offset + 0.25 * static_cast<double>(i));
    }
}

} // namespace

// Defends: checkpoint read every handle as a static Tensor<T, Rank>, so a graph over RuntimeTensors
// (every Python graph) or a static TensorView was read as the wrong type and save segfaulted, and a
// tensor of rank above 4 was passed over without a word.
TEMPLATE_LIST_TEST_CASE("Checkpoint - RuntimeTensors, a view and a rank-5 tensor round-trip", "[TensorIO][Checkpoint]",
                        testing::AllScalarTypes) {
    TempFile const tmp("checkpoint_runtime.etn");

    RuntimeTensor<TestType> A("A", std::vector<size_t>{3, 4});
    RuntimeTensor<TestType> B("B", std::vector<size_t>{4, 2});
    RuntimeTensor<TestType> C("C", std::vector<size_t>{3, 2});
    RuntimeTensor<TestType> X("X", std::vector<size_t>{2, 1, 2, 1, 2});
    RuntimeTensor<TestType> Y("Y", std::vector<size_t>{2, 1, 2, 1, 2});
    fill_distinct(A, 1.0);
    fill_distinct(B, 10.0);
    fill_distinct(X, 100.0);
    auto P  = create_random_tensor<TestType>("P", 4, 4);
    auto Q  = create_zero_tensor<TestType>("Q", 2, 2);
    auto Pv = P(Range{1, 3}, Range{0, 2});

    cg::Graph graph("ckpt_runtime");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
        cg::permute("i,j,k,l,m <- i,j,k,l,m", TestType{0}, &Y, TestType{1}, X);
        cg::permute("i,j <- j,i", TestType{0}, &Q, TestType{1}, Pv);
    }
    graph.execute();
    auto const C0 = C;
    auto const Y0 = Y;
    auto const Q0 = Q;

    checkpoint::save(tmp.path, graph);
    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    for (auto const *name : {"A", "B", "C", "X", "Y", "Q"}) {
        CHECK(in.contains(name));
    }

    C.zero();
    Y.zero();
    Q.zero();
    checkpoint::restore(tmp.path, graph);
    for (size_t i = 0; i < C.size(); ++i) {
        CHECK(C.data()[i] == C0.data()[i]);
    }
    for (size_t i = 0; i < Y.size(); ++i) {
        CHECK(Y.data()[i] == Y0.data()[i]);
    }
    for (size_t i = 0; i < Q.size(); ++i) {
        CHECK(Q.data()[i] == Q0.data()[i]);
    }
}

TEST_CASE("Checkpoint - a restore into a tensor of other extents is refused", "[TensorIO][Checkpoint][Error]") {
    TempFile const        tmp("checkpoint_extents.etn");
    RuntimeTensor<double> A("A", std::vector<size_t>{3, 4});
    RuntimeTensor<double> C("C", std::vector<size_t>{3, 4});
    fill_distinct(A, 1.0);
    cg::Graph graph("ckpt_extents");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("i,j <- i,j", 0.0, &C, 1.0, A);
    }
    checkpoint::save(tmp.path, graph);

    RuntimeTensor<double> A2("A", std::vector<size_t>{4, 3});
    RuntimeTensor<double> C2("C", std::vector<size_t>{4, 3});
    cg::Graph             other("ckpt_extents_other");
    {
        cg::CaptureGuard const guard(other);
        cg::permute("i,j <- i,j", 0.0, &C2, 1.0, A2);
    }
    CHECK_THROWS_WITH(checkpoint::restore(tmp.path, other),
                      Catch::Matchers::ContainsSubstring("is 3 long on axis 0 where the tensor is 4"));
}

/// Allocate the tiles of @p tensor at @p coords and give every element a distinct value from @p offset.
template <typename T>
void fill_tiles(TiledRuntimeTensor<T> &tensor, std::vector<std::vector<int>> const &coords, double offset) {
    for (auto const &co : coords) {
        auto &tile = tensor.tile(co);
        tile.materialize();
        for (size_t i = 0; i < tile.size(); ++i) {
            tile.data()[i] = T(offset + static_cast<double>(i) + 0.5 * static_cast<double>(co[0] + 3 * co[1]));
        }
        offset += 100.0;
    }
}

/// The tiles @p tensor stores and their elements, to compare a restore against.
template <typename T>
std::map<std::vector<int>, std::vector<T>> snapshot(TiledRuntimeTensor<T> const &tensor) {
    std::map<std::vector<int>, std::vector<T>> out;
    for (auto const &[co, tile] : tensor.tiles()) {
        out[co] = std::vector<T>(tile.data(), tile.data() + tile.size());
    }
    return out;
}

// A tiled tensor is a tiled entry in a checkpoint: its grid and the tiles it stores, an absent tile
// staying absent. Before, save refused it by name (and before that, segfaulted).
TEMPLATE_LIST_TEST_CASE("Checkpoint - a tiled tensor round-trips with its sparsity", "[TensorIO][Checkpoint]", testing::AllScalarTypes) {
    TempFile const                      tmp("checkpoint_tiled.etn");
    std::vector<std::vector<int>> const grid{{1, 2}, {1, 2}};
    TiledRuntimeTensor<TestType>        T("T", grid);
    TiledRuntimeTensor<TestType>        U("U", grid);
    RuntimeTensor<TestType>             D("D", std::vector<size_t>{3, 3});
    RuntimeTensor<TestType>             E("E", std::vector<size_t>{3, 3});
    fill_tiles(T, {{0, 0}, {1, 1}}, 1.0);
    fill_distinct(D, 5.0);

    cg::Graph graph("ckpt_tiled");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &U, T, T);
        cg::permute("i,j <- j,i", TestType{0}, &E, TestType{1}, D);
    }
    graph.execute();
    auto const T0 = snapshot(T);
    auto const U0 = snapshot(U);
    REQUIRE(U0.size() == 2);

    checkpoint::save(tmp.path, graph);
    {
        TensorFile const in(tmp.path, TensorFile::Mode::Read);
        REQUIRE(in.is_tiled("T"));
        REQUIRE(in.is_tiled("U"));
        CHECK(in.tile_sizes("U") == grid);
        CHECK(in.tiles("U") == std::vector<std::vector<int>>{{0, 0}, {1, 1}});
        CHECK(in.contains("E"));
    }

    // Change every value, and give U a tile the file does not store: a restore zeroes it.
    for (auto &[co, tile] : U.tiles()) {
        tile.zero();
    }
    fill_tiles(U, {{0, 1}}, 7.0);
    E.zero();
    checkpoint::restore(tmp.path, graph);
    CHECK(snapshot(T) == T0);
    auto after = snapshot(U);
    REQUIRE(after.contains(std::vector<int>{0, 1}));
    CHECK(std::ranges::all_of(after.at({0, 1}), [](TestType v) { return v == TestType{0}; }));
    after.erase(std::vector<int>{0, 1});
    CHECK(after == U0);
}

// After expansion a graph names each tile of a tiled tensor as a dense tensor of its own. The
// checkpoint writes those tiles only inside their tiled entry, and a restore fills the tiles in
// place, so the graph's tile nodes still name live tiles and the next replay is right.
TEST_CASE("Checkpoint - an expanded tiled graph saves its tiles once and replays after a restore", "[TensorIO][Checkpoint]") {
    TempFile const                      tmp("checkpoint_tiled_expanded.etn");
    std::vector<std::vector<int>> const grid{{1, 2}, {2, 1}};
    TiledRuntimeTensor<double>          A("A", grid);
    TiledRuntimeTensor<double>          B("B", std::vector<std::vector<int>>{{2, 1}, {1, 2}});
    TiledRuntimeTensor<double>          C("C", std::vector<std::vector<int>>{{1, 2}, {1, 2}});
    fill_tiles(A, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, 1.0);
    fill_tiles(B, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, 2.0);

    cg::Graph graph("ckpt_tiled_expanded");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    cg::PassManager manager;
    manager.add(std::make_shared<cg::passes::TiledExpansion>());
    graph.apply(manager);
    graph.execute();
    auto const C0 = snapshot(C);

    checkpoint::save(tmp.path, graph);
    {
        TensorFile const in(tmp.path, TensorFile::Mode::Read);
        for (auto const &name : in.tensor_names()) {
            INFO(name);
            CHECK(name.find(" - (") == std::string::npos); // no loose copy of a lowered tile
        }
        CHECK(in.tiles("C").size() == C0.size());
    }

    std::map<std::vector<int>, void const *> where;
    for (auto &[co, tile] : C.tiles()) {
        where[co] = &tile;
        tile.zero();
    }
    checkpoint::restore(tmp.path, graph);
    CHECK(snapshot(C) == C0);
    for (auto const &[co, tile] : C.tiles()) {
        CHECK(where.at(co) == static_cast<void const *>(&tile));
    }
    graph.execute();
    CHECK(snapshot(C) == C0);
}

TEST_CASE("Checkpoint - a tiled restore refuses a dense entry and another grid", "[TensorIO][Checkpoint][Error]") {
    TempFile const             tmp("checkpoint_tiled_refused.etn");
    TiledRuntimeTensor<double> T("T", std::vector<std::vector<int>>{{1, 2}, {1, 2}});
    TiledRuntimeTensor<double> U("U", std::vector<std::vector<int>>{{1, 2}, {1, 2}});
    fill_tiles(T, {{1, 1}}, 1.0);
    cg::Graph graph("ckpt_tiled_refused");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &U, T, T);
    }
    graph.execute();

    SECTION("another grid") {
        TiledRuntimeTensor<double> other("U", std::vector<std::vector<int>>{{2, 1}, {1, 2}});
        fill_tiles(other, {{0, 0}}, 3.0);
        {
            TensorFile out(tmp.path, TensorFile::Mode::Write);
            out.write("U", other);
        }
        CHECK_THROWS_WITH(checkpoint::restore(tmp.path, graph), Catch::Matchers::ContainsSubstring("on another grid of tiles"));
    }
    SECTION("a dense entry") {
        RuntimeTensor<double> dense("U", std::vector<size_t>{3, 3});
        fill_distinct(dense, 1.0);
        {
            TensorFile out(tmp.path, TensorFile::Mode::Write);
            out.write("U", dense);
        }
        CHECK_THROWS_WITH(checkpoint::restore(tmp.path, graph), Catch::Matchers::ContainsSubstring("and the file holds it dense"));
    }
}

// A graph frees a scratch tile after its last reader, so after a replay a tiled intermediate holds
// tiles with no storage. Written, they would read back as zeros; the tensor is passed over, as a
// dense tensor with no storage is.
TEST_CASE("Checkpoint - a tiled intermediate with freed tiles is passed over", "[TensorIO][Checkpoint]") {
    TempFile const                      tmp("checkpoint_tiled_freed.etn");
    std::vector<std::vector<int>> const grid{{1, 2}, {1, 2}};
    TiledRuntimeTensor<double>          A("A", grid);
    TiledRuntimeTensor<double>          R("R", grid);
    fill_tiles(A, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, 1.0);

    cg::Graph graph("ckpt_tiled_freed");
    auto     &W = graph.declare_zero_tiled_tensor<double>("W", grid, /*intermediate=*/true);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", 1.0, &W, 1.0, A, A);
        cg::einsum("ik;kj->ij", 0.0, &R, 1.0, W, A);
    }
    cg::PassManager manager;
    manager.add(std::make_shared<cg::passes::TiledExpansion>());
    manager.add(std::make_shared<cg::passes::Materialization>());
    manager.add(std::make_shared<cg::passes::FreeInsertion>(0));
    graph.apply(manager);
    graph.execute();
    REQUIRE(!W.tiles().empty());
    REQUIRE(std::ranges::none_of(W.tiles(), [](auto const &kv) { return kv.second.is_materialized(); }));

    checkpoint::save(tmp.path, graph);
    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    CHECK_FALSE(in.contains("W"));
    CHECK(in.is_tiled("R"));
}

// A distributed file has no tiled entries, so a distributed checkpoint still refuses a tiled tensor
// by name, and the filter leaves it out.
TEST_CASE("Checkpoint - a distributed checkpoint refuses a tiled tensor by name", "[TensorIO][Checkpoint][Error]") {
    TempFile const             tmp("checkpoint_tiled_distributed.etn", true);
    TiledRuntimeTensor<double> T("T", std::vector<std::vector<int>>{{1, 2}, {1, 2}});
    TiledRuntimeTensor<double> U("U", std::vector<std::vector<int>>{{1, 2}, {1, 2}});
    RuntimeTensor<double>      D("D", std::vector<size_t>{3, 3});
    RuntimeTensor<double>      E("E", std::vector<size_t>{3, 3});
    fill_tiles(T, {{1, 1}}, 1.0);
    fill_distinct(D, 5.0);
    cg::Graph graph("ckpt_tiled_distributed");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &U, T, T);
        cg::permute("i,j <- j,i", 0.0, &E, 1.0, D);
    }
    graph.execute();

    CHECK_THROWS_WITH(checkpoint::save_distributed(tmp.path, graph),
                      Catch::Matchers::ContainsSubstring("is a tiled tensor, which a distributed checkpoint cannot hold"));
    checkpoint::save_distributed(tmp.path, graph, {"D", "E"});
}

// Defends: the distributed checkpoint made the same cast as the serial one.
TEST_CASE("Checkpoint - a distributed checkpoint of RuntimeTensors round-trips", "[TensorIO][Checkpoint]") {
    TempFile const        tmp("checkpoint_distributed.etn");
    RuntimeTensor<double> A("A", std::vector<size_t>{3, 4});
    RuntimeTensor<double> C("C", std::vector<size_t>{4, 3});
    fill_distinct(A, 2.0);
    cg::Graph graph("ckpt_distributed");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("j,i <- i,j", 0.0, &C, 1.0, A);
    }
    graph.execute();
    auto const C0 = C;

    checkpoint::save_distributed(tmp.path, graph);
    C.zero();
    checkpoint::restore_distributed(tmp.path, graph);
    for (size_t i = 0; i < C.size(); ++i) {
        CHECK(C.data()[i] == C0.data()[i]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// GraphIO integration (read_etn/write_etn in ComputeGraph capture)
// ═══════════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("GraphIO - read_etn and write_etn in graph", "[TensorIO][GraphIO]", testing::AllScalarTypes) {
    TempFile const tmp_in("graphio_in.etn");
    TempFile const tmp_out("graphio_out.etn");

    // Create input file with tensor A
    auto A = create_random_tensor<TestType>("A", 6, 4);
    {
        TensorFile out(tmp_in.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    // Build a graph: read A from .etn → compute C = A * B → write C to .etn
    auto B = create_random_tensor<TestType>("B", 4, 5);
    auto C = create_zero_tensor<TestType>("C", 6, 5);

    cg::Graph graph("graphio_test");
    {
        cg::CaptureGuard const guard(graph);
        tensor_io::read_etn(tmp_in.path, "A", &A);
        cg::einsum("ik;kj->ij", &C, A, B);
        tensor_io::write_etn(tmp_out.path, "C", &C);
    }

    graph.execute();

    // Verify C was written to the output file
    auto C2 = create_zero_tensor<TestType>("C2", 6, 5);
    {
        TensorFile in(tmp_out.path, TensorFile::Mode::Read);
        CHECK(in.contains("C"));
        in.read("C", C2);
    }

    // C and C2 should match
    for (size_t idx = 0; idx < C.size(); idx++) {
        CHECK(C.data()[idx] == C2.data()[idx]);
    }
}

TEST_CASE("GraphIO - read_etn rejects a dtype mismatch", "[TensorIO][GraphIO][Error]") {
    TempFile const tmp("graphio_dtype.etn");

    auto A = create_random_tensor<std::complex<double>>("A", 2, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    // Eager: the read runs at the call.
    auto Y = create_zero_tensor<float>("Y", 2, 3);
    REQUIRE_THROWS_AS(tensor_io::read_etn(tmp.path, "A", &Y), std::invalid_argument);

    // Captured: the DiskRead node's executor runs the same checked read at replay.
    cg::Graph graph("graphio_dtype");
    {
        cg::CaptureGuard const guard(graph);
        tensor_io::read_etn(tmp.path, "A", &Y);
    }
    REQUIRE_THROWS_AS(graph.execute(), std::invalid_argument);
    for (size_t i = 0; i < Y.size(); ++i) {
        CHECK(Y.data()[i] == 0.0F);
    }
}

TEMPLATE_LIST_TEST_CASE("GraphIO - read_etn outside capture executes immediately", "[TensorIO][GraphIO]", testing::AllScalarTypes) {
    TempFile const tmp("graphio_imm.etn");

    auto A = create_random_tensor<TestType>("A", 3, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    // Zero A, then read back from .etn (outside capture = immediate)
    A.zero();
    CHECK(A(0, 0) == TestType{0});

    // This should work outside capture mode
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        in.read("A", A);
    }

    CHECK(A(0, 0) != TestType{0}); // Restored from file
}

// ═══════════════════════════════════════════════════════════════════════════════
// Additional coverage
// ═══════════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("Checkpoint - save and restore Workspace", "[TensorIO][Checkpoint]", testing::AllScalarTypes) {
    TempFile const tmp("ckpt_ws.etn");

    cg::Workspace ws("test_ws");
    auto         &A = ws.declare_tensor<TestType, 2>(std::string("A"), 4, 4);
    auto         &B = ws.declare_tensor<TestType, 2>(std::string("B"), 3, 5);
    A.materialize();
    B.materialize();
    for (size_t idx = 0; idx < A.size(); idx++)
        A.data()[idx] = static_cast<TestType>(idx);
    for (size_t idx = 0; idx < B.size(); idx++)
        B.data()[idx] = static_cast<TestType>(idx * 10);

    checkpoint::save(tmp.path, ws);

    // Corrupt
    A.zero();
    B.zero();
    CHECK(A(1, 0) == TestType{0});

    checkpoint::restore(tmp.path, ws);
    CHECK(A(0, 0) == TestType{0}); // First element is index 0
    CHECK(A(1, 0) == TestType{1}); // Second element (column-major: data[1])
    CHECK(B(0, 0) == TestType{0});
    CHECK(B(1, 0) == TestType{10}); // Column-major: data[1] = 1 * 10
}

TEMPLATE_LIST_TEST_CASE("TensorFile - ReadWrite mode appends tensors", "[TensorIO][ReadWrite]", testing::AllScalarTypes) {
    TempFile const tmp("readwrite.etn");

    auto A = create_random_tensor<TestType>("A", 5, 5);
    auto B = create_random_tensor<TestType>("B", 3, 3);

    // Write A first
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", A);
    }

    // Append B in ReadWrite mode
    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        CHECK(rw.contains("A"));
        CHECK(rw.num_tensors() == 1);
        rw.write("B", B);
        CHECK(rw.num_tensors() == 2);
    }

    // Verify both are readable
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        CHECK(in.contains("A"));
        CHECK(in.contains("B"));
        CHECK(in.num_tensors() == 2);

        auto A2 = create_zero_tensor<TestType>("A2", 5, 5);
        auto B2 = create_zero_tensor<TestType>("B2", 3, 3);
        in.read("A", A2);
        in.read("B", B2);

        for (size_t idx = 0; idx < A.size(); idx++)
            CHECK(A.data()[idx] == A2.data()[idx]);
        for (size_t idx = 0; idx < B.size(); idx++)
            CHECK(B.data()[idx] == B2.data()[idx]);
    }
}

TEST_CASE("TensorFile - tensor_names lists all tensors", "[TensorIO][Query]") {
    TempFile const tmp("query.etn");

    auto X = create_random_tensor<double>("X", 2, 2);
    auto Y = create_random_tensor<float>("Y", 3);
    auto Z = create_random_tensor<double>("Z", 4, 4, 4);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("X", X);
        out.write("Y", Y);
        out.write("Z", Z);
    }

    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    auto             names = in.tensor_names();
    CHECK(names.size() == 3);

    // Check dims query
    CHECK(in.dims("X") == std::vector<size_t>{2, 2});
    CHECK(in.dims("Y") == std::vector<size_t>{3});
    CHECK(in.dims("Z") == std::vector<size_t>{4, 4, 4});

    CHECK(in.dtype("X") == DType::Float64);
    CHECK(in.dtype("Y") == DType::Float32);
}

// An entry stores ETN_MAX_RANK extents. A rank-9 RuntimeTensor used to be written anyway: its last
// extent landed in the entry's data offset, which then overwrote it, so the file reported the
// last extent as 64 (and rank 12 or more wrote past the entry). Found through Python, where
// einsums.io.write of a rank-9 array round-tripped with the wrong shape.
TEST_CASE("TensorFile - a tensor above the maximum rank is refused and leaves no entry", "[TensorIO][Error]") {
    TempFile const                                       tmp("rank9.etn");
    std::vector<size_t> const                            dims(ETN_MAX_RANK + 1, 1);
    GeneralRuntimeTensor<double, std::allocator<double>> tensor("A", dims);
    tensor.zero();
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        CHECK_THROWS_WITH(out.write("A", tensor), Catch::Matchers::ContainsSubstring("holds at most 8 extents"));
        CHECK_THROWS_WITH(out.reserve<double>("R", dims), Catch::Matchers::ContainsSubstring("holds at most 8 extents"));
    }
    TensorFile in(tmp.path, TensorFile::Mode::Read);
    CHECK_FALSE(in.contains("A"));
    CHECK_FALSE(in.contains("R"));
}

// Writing an entry that already existed used to append a second record of the same name and a
// second data region, leaving the first in place: a program storing its amplitudes each iteration
// grew the file by one copy per iteration, and read_local, which takes the first record it finds,
// went on reading the oldest write.
TEMPLATE_LIST_TEST_CASE("TensorFile - writing an entry again replaces it", "[TensorIO][ReadWrite]", testing::AllScalarTypes) {
    TempFile const tmp("rewrite.etn");
    auto const     first  = create_random_tensor<TestType>("first", 4, 3);
    auto const     second = create_random_tensor<TestType>("second", 4, 3);
    auto const     other  = create_random_tensor<TestType>("other", 2, 5);

    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("T", first);
        out.write("U", first);
    }
    // The same shape and type. The new elements go to a region of their own, as the committed
    // ones must survive a crash until the commit that replaces them; the second rewrite reuses the
    // regions the first gave up, so the file grows no further.
    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        rw.write("T", first);
    }
    auto const size_rewritten = std::filesystem::file_size(tmp.path);
    for (int again = 0; again < 3; ++again) {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        rw.write("T", again == 2 ? second : first);
    }
    CHECK(std::filesystem::file_size(tmp.path) <= size_rewritten);
    {
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        CHECK(in.tensor_names() == std::vector<std::string>{"T", "U"});
        auto back = create_zero_tensor<TestType>("back", 4, 3);
        in.read("T", back);
        for (size_t i = 0; i < back.size(); ++i) {
            CHECK(back.data()[i] == second.data()[i]);
        }
    }

    // Another shape: the record is replaced, still once.
    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        rw.write("T", other);
    }
    TensorFile in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.tensor_names() == std::vector<std::string>{"T", "U"});
    CHECK(in.dims("T") == std::vector<size_t>{2, 5});
    auto back = create_zero_tensor<TestType>("back", 2, 5);
    in.read("T", back);
    for (size_t i = 0; i < back.size(); ++i) {
        CHECK(back.data()[i] == other.data()[i]);
    }
}

TEST_CASE("TensorFile - read_local reads the latest write of an entry", "[TensorIO][ReadWrite]") {
    TempFile const tmp("rewrite_local.etn");
    auto const     first  = create_random_tensor<double>("first", 3, 2);
    auto const     second = create_random_tensor<double>("second", 3, 2);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write_local("L", first, 0, 1);
        out.write_local("L", second, 0, 1);
    }
    TensorFile in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.num_tensors() == 1);
    auto back = create_zero_tensor<double>("back", 3, 2);
    in.read_local("L", back, 0);
    for (size_t i = 0; i < back.size(); ++i) {
        CHECK(back.data()[i] == second.data()[i]);
    }
}

// A file a writer of an earlier release left with two records of one name opens with the later,
// which is the one lookups always found, and loses the other at its next write.
TEST_CASE("TensorFile - a file holding two records of one name keeps the later", "[TensorIO][ReadWrite]") {
    TempFile const tmp("duplicate.etn");
    auto const     older = create_random_tensor<double>("older", 3);
    auto const     newer = create_random_tensor<double>("newer", 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", older);
        out.write("B", newer);
    }
    std::array<char, ETN_MAX_NAME> name{};
    name[0] = 'A';
    patch_entry_field(tmp.path, "B", offsetof(TensorEntry, name), name);

    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        CHECK(rw.tensor_names() == std::vector<std::string>{"A"});
        auto back = create_zero_tensor<double>("back", 3);
        rw.read("A", back);
        for (size_t i = 0; i < back.size(); ++i) {
            CHECK(back.data()[i] == newer.data()[i]);
        }
    }
    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.num_tensors() == 1);
}

// A name longer than an entry holds used to be cut short when written, so the entry could not be
// found again by the name it was written under.
TEST_CASE("TensorFile - a name an entry cannot hold is refused", "[TensorIO][Error]") {
    TempFile const    tmp("long_name.etn");
    auto const        tensor = create_random_tensor<double>("t", 2);
    std::string const longest(ETN_MAX_NAME - 1, 'n');
    std::string const too_long(ETN_MAX_NAME, 'n');
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        CHECK_THROWS_AS(out.write(too_long, tensor), std::invalid_argument);
        CHECK_THROWS_AS(out.reserve<double>(too_long, {2}), std::invalid_argument);
        CHECK_THROWS_AS(out.write("", tensor), std::invalid_argument);
        out.write(longest, tensor);
    }
    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.tensor_names() == std::vector<std::string>{longest});
}

// ── Crashes and other handles ───────────────────────────────────────────────

// A new entry's region used to start where the committed entry table sat, so its first bytes
// overwrote the only table the header named: a process killed while writing it left a file with
// none of its entries. Stopping the write at every call it makes must leave the file as it was or
// as it would be.
TEST_CASE("TensorFile - a write stopped at any call leaves the file as it was or as it would be", "[TensorIO][Crash]") {
    TempFile const tmp("killed_write.etn");
    auto const     a = create_random_tensor<double>("a", 3, 3);
    auto const     b = create_random_tensor<double>("b", 40, 30);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("a", a);
    }
    auto const before       = file_calls::file_bytes(tmp.path);
    auto const before_state = file_calls::file_state(tmp.path);
    auto const write_b      = [&] {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        rw.write("b", b);
    };
    size_t const calls       = file_calls::count_file_calls(write_b);
    auto const   after_state = file_calls::file_state(tmp.path);
    REQUIRE(after_state.size() == 2);

    for (size_t n = 0; n <= calls; ++n) {
        CAPTURE(n, calls);
        file_calls::put_file_bytes(tmp.path, before);
        file_calls::run_killed_at(n, write_b);
        file_calls::FileState state;
        REQUIRE_NOTHROW(state = file_calls::file_state(tmp.path));
        CHECK((state == before_state || state == after_state));
    }
}

// A table naming a region past the end of the file used to open without complaint; reopened for
// writing, the bogus region moved the next table out to an offset no write reaches, the header
// was rewritten to name it, and the failure to write it escaped the destructor and ended the
// process. The file must be refused in every mode, and left as it was.
TEST_CASE("TensorFile - a table naming a region past the end of the file is refused and left alone", "[TensorIO][Crash]") {
    TempFile const tmp("past_the_end.etn");
    auto const     a = create_random_tensor<double>("a", 3, 3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("a", a);
    }
    patch_entry_field<uint64_t>(tmp.path, "a", offsetof(TensorEntry, data_offset), uint64_t{1} << 30U);
    auto const damaged = file_calls::file_bytes(tmp.path);
    for (auto const mode : {TensorFile::Mode::Read, TensorFile::Mode::ReadWrite}) {
        CHECK_THROWS_WITH(TensorFile(tmp.path, mode),
                          Catch::Matchers::ContainsSubstring("damaged") && Catch::Matchers::ContainsSubstring("past the end of the file"));
        // The size first: a writer that trusted the record put its next table a gigabyte out.
        REQUIRE(std::filesystem::file_size(tmp.path) == damaged.size());
        CHECK(file_calls::file_bytes(tmp.path) == damaged);
    }
}

// Every writable handle used to rewrite the header and table when it closed, changed or not; a
// write backing opens one per slab it stores.
TEST_CASE("TensorFile - a writable handle that changed no entry writes nothing when it closes", "[TensorIO][Crash]") {
    TempFile const tmp("clean_close.etn");
    auto const     a = create_random_tensor<double>("a", 4, 2);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("a", a);
    }
    size_t const opened = file_calls::count_file_calls([&] { TensorFile const rw(tmp.path, TensorFile::Mode::ReadWrite); });
    CHECK(opened == 0);

    // A slab written into an existing entry changes its elements, not the table.
    std::vector<double> const slab{1.0, 2.0};
    size_t                    writes = 0;
    {
        file_calls::FileCallHook const hook([&](tensor_io::detail::FileCall const &call) {
            writes += call.kind == tensor_io::detail::FileCall::Kind::Write ? 1 : 0;
            return true;
        });
        TensorFile                     rw(tmp.path, TensorFile::Mode::ReadWrite);
        rw.write_slab("a", slab.data(), {{0, 2}, {1, 2}});
    }
    CHECK(writes == 1);
}

// A commit that failed in the destructor used to throw out of it, which ends the process.
TEST_CASE("TensorFile - a commit that fails when the handle closes does not end the process", "[TensorIO][Crash]") {
    TempFile const tmp("failed_close.etn");
    auto const     a = create_random_tensor<double>("a", 2, 2);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("a", a);
    }
    auto const                              before = file_calls::file_state(tmp.path);
    std::optional<file_calls::FileCallHook> full_disk;
    {
        TensorFile rw(tmp.path, TensorFile::Mode::ReadWrite);
        rw.reserve<double>("b", {3});
        // Installed last so that it is still in place when the handle closes.
        full_disk.emplace([](tensor_io::detail::FileCall const &call) -> bool {
            if (call.kind == tensor_io::detail::FileCall::Kind::Write) {
                throw std::runtime_error("no space left on device");
            }
            return true;
        });
    }
    full_disk.reset();
    CHECK(file_calls::file_state(tmp.path) == before);
}

// Two writable handles on one file each wrote the table they held when they closed, so the second
// to close silently dropped what the first had committed. Only one handle at a time may now have
// uncommitted changes, so the second is refused before it places anything.
TEST_CASE("TensorFile - a handle is refused a change while another holds an uncommitted one", "[TensorIO][Crash]") {
    TempFile const tmp("stale_handle.etn");
    auto const     a = create_random_tensor<double>("a", 2, 2);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("a", a);
    }
    {
        TensorFile first(tmp.path, TensorFile::Mode::ReadWrite);
        first.reserve<double>("x", {2});
        {
            TensorFile second(tmp.path, TensorFile::Mode::ReadWrite);
            CHECK_THROWS_WITH(second.reserve<double>("y", {2}), Catch::Matchers::ContainsSubstring("uncommitted changes"));
        }
        first.close();
    }
    TensorFile const in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.contains("x"));
    CHECK_FALSE(in.contains("y"));
}

// ── Stored order ─────────────────────────────────────────────────────────────

TEST_CASE("TensorFile - an entry stored in another axis order reads and writes in its declared order", "[TensorIO][Order]") {
    // An entry declared [Q,a,b] and stored [a,b,Q]. Every read and write takes the declared order,
    // so a program never states the stored one; only which boxes are long runs of the file changes.
    TempFile const            tmp("stored_order.etn");
    std::vector<size_t> const dims{4, 3, 5};
    std::vector<size_t> const stored{1, 2, 0};

    RuntimeTensor<double> source("Bvv", dims);
    for (size_t n = 0; n < source.size(); ++n) {
        source.data()[n] = static_cast<double>(n) + 0.5;
    }
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.reserve<double>("Bvv", dims, stored);
        // Written in two boxes, a block of Q each, through the runtime slice path.
        for (auto const &[lo, hi] : std::vector<std::pair<size_t, size_t>>{{0, 3}, {3, 4}}) {
            RuntimeTensor<double> block("block", std::vector<size_t>{hi - lo, dims[1], dims[2]});
            for (size_t q = lo; q < hi; ++q) {
                for (size_t a = 0; a < dims[1]; ++a) {
                    for (size_t b = 0; b < dims[2]; ++b) {
                        block(q - lo, a, b) = source(q, a, b);
                    }
                }
            }
            out.write_slice("Bvv", block, {{lo, hi}, {0, dims[1]}, {0, dims[2]}});
        }
    }

    TensorFile in(tmp.path, TensorFile::Mode::Read);
    SECTION("the whole entry") {
        RuntimeTensor<double> whole("whole", std::vector<size_t>{1});
        in.read("Bvv", whole);
        REQUIRE(whole.rank() == 3);
        for (size_t n = 0; n < source.size(); ++n) {
            CHECK(whole.data()[n] == source.data()[n]);
        }
    }
    SECTION("a box on every axis, through the raw slab path") {
        std::vector<std::pair<size_t, size_t>> const ranges{{1, 3}, {0, 2}, {2, 5}};
        std::vector<double>                          slab(2 * 2 * 3);
        in.read_slab("Bvv", slab.data(), ranges);
        size_t n = 0;
        for (size_t b = 2; b < 5; ++b) {
            for (size_t a = 0; a < 2; ++a) {
                for (size_t q = 1; q < 3; ++q) {
                    CHECK(slab[n++] == source(q, a, b));
                }
            }
        }
    }
}

TEST_CASE("TensorFile - a block of the axis stored last is one run", "[TensorIO][Order]") {
    // Stored [a,b,Q], a block of Q covers the two leading stored axes whole, so the walk is one run.
    // Stored as declared, the same block is one run per (a,b) pair.
    TensorEntry entry;
    entry.init();
    entry.rank    = 3;
    entry.dims[0] = 4;
    entry.dims[1] = 3;
    entry.dims[2] = 5;
    std::vector<std::pair<size_t, size_t>> const q_block{{1, 3}, {0, 3}, {0, 5}};
    auto const                                   runs = [&](TensorEntry const &e) {
        auto const  box   = tensor_io::detail::stored_box(e, q_block, tensor_io::detail::dense_layout({2, 3, 5}, sizeof(double)));
        std::size_t count = 0;
        tensor_io::detail::walk_slab<double>(0, box.dims, box.ranges, [&](uint64_t, size_t, size_t) { ++count; });
        return count;
    };
    CHECK(runs(entry) == 15);
    entry.set_stored_order({1, 2, 0});
    CHECK(runs(entry) == 1);
}

TEST_CASE("TensorFile - the stored order is part of the format", "[TensorIO][Order]") {
    TensorEntry entry;
    entry.init();
    entry.rank = 3;

    // The declared order is recorded as nothing at all, which is what every older entry holds.
    entry.set_stored_order({0, 1, 2});
    CHECK_FALSE(entry.permuted());
    CHECK(entry.stored_order() == std::vector<size_t>{0, 1, 2});
    entry.set_stored_order({2, 0, 1});
    CHECK(entry.permuted());
    CHECK(entry.stored_order() == std::vector<size_t>{2, 0, 1});
    CHECK_THROWS(entry.set_stored_order({0, 0, 1}));
    CHECK_THROWS(entry.set_stored_order({0, 1}));

    // A file of dense tensors is written as the newest version without tiles, which carries the
    // checksums and stays readable by a library that predates tiled tensors.
    TempFile const tmp("stored_order_version.etn");
    auto const     version = [&]() {
        FileHeader    header{};
        std::ifstream f(tmp.path, std::ios::binary);
        f.read(reinterpret_cast<char *>(&header), sizeof(header));
        return header.version;
    };
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.reserve<double>("plain", {2, 3});
    }
    CHECK(version() == ETN_VERSION_DENSE);
    {
        TensorFile out(tmp.path, TensorFile::Mode::ReadWrite);
        out.reserve<double>("permuted", {2, 3}, {1, 0});
    }
    CHECK(version() == ETN_VERSION_DENSE);

    FileHeader header;
    header.init();
    CHECK(header.is_valid());
    header.version = ETN_VERSION;
    CHECK(header.is_valid());
    header.version = ETN_VERSION + 1;
    CHECK_FALSE(header.is_valid());
}
