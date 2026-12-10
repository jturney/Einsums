//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file TensorFileTiled.cpp
/// @brief Tiled tensors in an .etn file: a grid entry plus one dense entry per stored tile.

#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorIO/Format.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>

#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "FileCalls.hpp"

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::tensor_io;

namespace {

struct TempFile {
    std::string path;
    explicit TempFile(std::string const &name) : path((std::filesystem::temp_directory_path() / ("einsums_tiled_" + name)).string()) {
        std::remove(path.c_str());
    }
    ~TempFile() { std::remove(path.c_str()); }
    TempFile(TempFile const &)            = delete;
    TempFile &operator=(TempFile const &) = delete;
    TempFile(TempFile &&)                 = delete;
    TempFile &operator=(TempFile &&)      = delete;
};

using Grid   = std::vector<std::vector<int>>;
using Coords = std::vector<int>;

/// A value distinct for every element of every tile, so a tile read into the wrong place cannot match.
template <typename T>
T value_at(Coords const &coords, size_t i, double base) {
    double tag = base;
    for (int const c : coords) {
        tag = tag * 10.0 + c;
    }
    if constexpr (IsComplexV<T>) {
        return T{static_cast<typename T::value_type>(tag + 0.5 * static_cast<double>(i)), static_cast<typename T::value_type>(-tag)};
    } else {
        return static_cast<T>(tag + 0.5 * static_cast<double>(i));
    }
}

/// A tiled tensor storing the tiles @p stored, each filled with @ref value_at.
template <typename T>
TiledRuntimeTensor<T> filled(std::string const &name, Grid const &grid, std::vector<Coords> const &stored, double base = 1.0) {
    TiledRuntimeTensor<T> t(name, grid);
    for (auto const &coords : stored) {
        auto &tile = t.tile(coords);
        tile.materialize();
        for (size_t i = 0; i < tile.size(); ++i) {
            tile.data()[i] = value_at<T>(coords, i, base);
        }
    }
    return t;
}

/// The coordinates a tiled tensor stores, in ascending order.
template <typename T>
std::vector<Coords> stored_coords(TiledRuntimeTensor<T> const &t) {
    std::vector<Coords> out;
    for (auto const &[coords, tile] : t.tiles()) {
        out.push_back(coords);
    }
    std::ranges::sort(out);
    return out;
}

/// Whether two tiled tensors hold the same grid, the same tiles, and the same elements, exactly.
template <typename T>
void require_same(TiledRuntimeTensor<T> const &got, TiledRuntimeTensor<T> const &want) {
    REQUIRE(got.tile_sizes() == want.tile_sizes());
    REQUIRE(stored_coords(got) == stored_coords(want));
    for (auto const &[coords, tile] : want.tiles()) {
        auto const &read = got.tile(coords);
        REQUIRE(read.size() == tile.size());
        for (size_t i = 0; i < tile.size(); ++i) {
            CHECK(read.data()[i] == (tile.is_materialized() ? tile.data()[i] : T{0}));
        }
    }
}

/// The header of the file at @p path.
FileHeader header_of(std::string const &path) {
    FileHeader    header{};
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(&header), sizeof(header));
    return header;
}

// Rank 3, uneven tiles, one tile of zero extent on the last axis: the shapes a symmetry-blocked
// coupled-cluster amplitude has.
Grid const                grid3{{2, 3}, {1, 2, 2}, {3, 0}};
std::vector<Coords> const sparse3{{0, 0, 0}, {1, 2, 0}, {0, 1, 1}, {1, 0, 0}};

} // namespace

TEMPLATE_LIST_TEST_CASE("A tiled tensor round-trips: its grid, exactly its tiles, and their elements", "[TensorIO][Tiled]",
                        testing::AllScalarTypes) {
    TempFile const tmp("roundtrip.etn");
    auto const     T2 = filled<TestType>("T2", grid3, sparse3);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("T2", T2);
    }

    TensorFile in(tmp.path, TensorFile::Mode::Read);
    CHECK(in.is_tiled("T2"));
    CHECK(in.tile_sizes("T2") == grid3);
    CHECK(in.dims("T2") == std::vector<size_t>{5, 5, 3});
    CHECK(in.tiles("T2") == std::vector<Coords>{{0, 0, 0}, {0, 1, 1}, {1, 0, 0}, {1, 2, 0}});
    CHECK(in.tensor_names() == std::vector<std::string>{"T2"});
    CHECK(in.num_tensors() == 1);

    SECTION("into a tensor of another grid, which takes the file's") {
        TiledRuntimeTensor<TestType> got("got", Grid{{5}, {5}, {3}});
        in.read("T2", got);
        require_same(got, T2);
        CHECK(got.name() == "got");
    }
    SECTION("into a tensor of the same grid holding other tiles, which are dropped") {
        auto got = filled<TestType>("got", grid3, {{1, 1, 0}, {0, 0, 0}}, 9.0);
        in.read("T2", got);
        require_same(got, T2);
        CHECK_FALSE(got.has_tile({1, 1, 0}));
    }
    SECTION("one tile at a time, without the rest") {
        RuntimeTensor<TestType> tile;
        in.read_tile("T2", {1, 2, 0}, tile);
        REQUIRE(tile.dims() == std::vector<size_t>{3, 2, 3});
        for (size_t i = 0; i < tile.size(); ++i) {
            CHECK(tile.data()[i] == value_at<TestType>({1, 2, 0}, i, 1.0));
        }
        CHECK_THROWS_WITH(in.read_tile("T2", {1, 1, 0}, tile),
                          Catch::Matchers::ContainsSubstring("stores no tile at [1,1,0], which is zero"));
        CHECK_THROWS_WITH(in.read_tile("T2", {2, 0, 0}, tile), Catch::Matchers::ContainsSubstring("has 2 tiles on axis 0"));
        CHECK_THROWS_WITH(in.read_tile("T2", {0, 0}, tile), Catch::Matchers::ContainsSubstring("has rank 3"));
    }
    SECTION("and each tile is an ordinary dense entry under its tile's name") {
        RuntimeTensor<TestType> tile;
        in.read("T2[0,1,1]", tile);
        REQUIRE(tile.dims() == std::vector<size_t>{2, 2, 0});
        RuntimeTensor<TestType> whole;
        in.read("T2[1,0,0]", whole);
        RuntimeTensor<TestType> slab("slab", std::vector<size_t>{3, 1, 1});
        in.read_slab("T2[1,0,0]", slab.data(), {{0, 3}, {0, 1}, {2, 3}});
        for (size_t i = 0; i < 3; ++i) {
            CHECK(slab.data()[i] == whole(i, 0, 2));
        }
    }
    SECTION("but its grid is not") {
        RuntimeTensor<TestType> dense;
        CHECK_THROWS_WITH(in.read("T2", dense), Catch::Matchers::ContainsSubstring("'T2'"));
        CHECK_THROWS_WITH(in.read("T2", dense), Catch::Matchers::ContainsSubstring("is a tiled tensor"));
    }
}

TEST_CASE("A tile that is not allocated is stored as zeros", "[TensorIO][Tiled]") {
    TempFile const             tmp("deferred.etn");
    TiledRuntimeTensor<double> t("t", Grid{{2, 2}, {3}});
    t.add_tile({1, 0});
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("t", t);
    }
    TensorFile            in(tmp.path, TensorFile::Mode::Read);
    RuntimeTensor<double> tile;
    in.read_tile("t", {1, 0}, tile);
    REQUIRE(tile.size() == 6);
    for (size_t i = 0; i < tile.size(); ++i) {
        CHECK(tile.data()[i] == 0.0);
    }
}

TEST_CASE("A tiled tensor is written one tile at a time", "[TensorIO][Tiled]") {
    TempFile const tmp("by_tile.etn");
    auto const     want = filled<double>("V", Grid{{2, 1}, {3, 2}}, {{0, 0}, {1, 1}});
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write_grid<double>("V", want.tile_sizes());
        CHECK(out.tiles("V").empty());
        for (auto const &[coords, tile] : want.tiles()) {
            out.write_tile("V", coords, tile);
        }

        RuntimeTensor<double> wrong("wrong", std::vector<size_t>{3, 3});
        CHECK_THROWS_WITH(out.write_tile("V", {0, 1}, wrong), Catch::Matchers::ContainsSubstring("is [2,2], and the tensor is [3,3]"));
        RuntimeTensor<float> other_type("other", std::vector<size_t>{2, 2});
        CHECK_THROWS_WITH(out.write_tile("V", {0, 1}, other_type), Catch::Matchers::ContainsSubstring("holds float64 data"));
        CHECK(out.tiles("V") == std::vector<Coords>{{0, 0}, {1, 1}});
    }
    TensorFile                 in(tmp.path, TensorFile::Mode::Read);
    TiledRuntimeTensor<double> got("got", Grid{{3}, {5}});
    in.read("V", got);
    require_same(got, want);
}

// The per-tile update backing writes a tile's next value to a scratch entry and publishes it by
// replacing the tile, so whatever takes a tile's name must become that tile.
TEST_CASE("An entry that takes a tile's name is that tile", "[TensorIO][Tiled]") {
    TempFile const tmp("by_name.etn");
    auto const     t = filled<double>("A", Grid{{2, 2}, {2}}, {{0, 0}});
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", t);
    }
    RuntimeTensor<double> next("next", std::vector<size_t>{2, 2});
    for (size_t i = 0; i < next.size(); ++i) {
        next.data()[i] = 100.0 + static_cast<double>(i);
    }

    SECTION("published over an existing tile") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.write("A[0,0].next", next);
            CHECK(f.tiles("A") == std::vector<Coords>{{0, 0}});
            f.replace("A[0,0].next", "A[0,0]");
        }
        TensorFile            in(tmp.path, TensorFile::Mode::Read);
        RuntimeTensor<double> tile;
        in.read_tile("A", {0, 0}, tile);
        CHECK(tile.data()[3] == 103.0);
        CHECK(in.tiles("A") == std::vector<Coords>{{0, 0}});
        CHECK(in.num_tensors() == 1);
    }
    SECTION("written as a new tile") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.write("A[1,0]", next);
        }
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        CHECK(in.tiles("A") == std::vector<Coords>{{0, 0}, {1, 0}});
    }
    SECTION("refused when it has another shape or type") {
        TensorFile            f(tmp.path, TensorFile::Mode::ReadWrite);
        RuntimeTensor<double> wide("wide", std::vector<size_t>{2, 3});
        CHECK_THROWS_WITH(f.write("A[1,0]", wide), Catch::Matchers::ContainsSubstring("has the name of a tile of tiled tensor 'A'"));
        RuntimeTensor<float> single("single", std::vector<size_t>{2, 2});
        CHECK_THROWS_WITH(f.write("A[5,0]", next), Catch::Matchers::ContainsSubstring("whose grid has no tile there"));
        CHECK_THROWS_WITH(f.write("A[1,0]", single), Catch::Matchers::ContainsSubstring("has the name of a tile of tiled tensor 'A'"));
        CHECK(f.tiles("A") == std::vector<Coords>{{0, 0}});
        CHECK_FALSE(f.contains("A[1,0]"));
    }
}

TEST_CASE("Entry operations move a tiled tensor with its tiles", "[TensorIO][Tiled]") {
    TempFile const tmp("operations.etn");
    auto const     a = filled<double>("A", Grid{{1, 2}, {2}}, {{0, 0}, {1, 0}}, 1.0);
    auto const     b = filled<double>("B", Grid{{3}, {1, 1}}, {{0, 1}}, 2.0);
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("A", a);
        out.write("B", b);
        RuntimeTensor<double> dense("dense", std::vector<size_t>{2});
        dense.zero();
        out.write("D", dense);
    }
    auto const read_back = [&](std::string const &name) {
        TensorFile                 in(tmp.path, TensorFile::Mode::Read);
        TiledRuntimeTensor<double> got(name, Grid{{1}});
        in.read(name, got);
        return got;
    };

    SECTION("rename") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.rename("A", "C");
            CHECK_FALSE(f.contains("A[0,0]"));
        }
        require_same(read_back("C"), a);
    }
    SECTION("swap, with each other and with a dense tensor") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.swap("A", "B");
        }
        require_same(read_back("A"), b);
        require_same(read_back("B"), a);
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.swap("A", "D");
            CHECK_FALSE(f.is_tiled("A"));
            CHECK(f.tiles("D") == std::vector<Coords>{{0, 1}});
        }
    }
    SECTION("replace drops the target's tiles and moves the source's") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.replace("B", "A");
            CHECK_FALSE(f.contains("B"));
            CHECK_FALSE(f.contains("A[1,0]"));
        }
        require_same(read_back("A"), b);
    }
    SECTION("remove") {
        TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
        f.remove("A");
        CHECK_FALSE(f.contains("A[0,0]"));
        CHECK_FALSE(f.contains("A[1,0]"));
        CHECK(f.tensor_names() == std::vector<std::string>{"B", "D"});
    }
    SECTION("remove one tile, which is then zero") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.remove("A[1,0]");
        }
        CHECK(stored_coords(read_back("A")) == std::vector<Coords>{{0, 0}});
    }
    SECTION("copy, within the file and to another, and over a tiled tensor of the same grid") {
        TempFile const other("operations_other.etn");
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.copy(f, "A", "A2");
            TensorFile g(other.path, TensorFile::Mode::Write);
            g.copy(f, "A", "A");
        }
        require_same(read_back("A2"), a);
        {
            TensorFile                 in(other.path, TensorFile::Mode::Read);
            TiledRuntimeTensor<double> got("got", Grid{{1}});
            in.read("A", got);
            require_same(got, a);
        }
        auto const fewer = filled<double>("A3", a.tile_sizes(), {{1, 0}}, 7.0);
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.write("A3", fewer);
            f.copy(f, "A3", "A2");
            CHECK_THROWS_WITH(f.copy(f, "B", "A2"), Catch::Matchers::ContainsSubstring("a copy never changes an entry's shape or type"));
            CHECK_THROWS_WITH(f.copy(f, "D", "A2"), Catch::Matchers::ContainsSubstring("a copy never changes an entry's shape or type"));
        }
        require_same(read_back("A2"), fewer);
    }
    SECTION("compact") {
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.remove("B");
            f.compact();
        }
        require_same(read_back("A"), a);
    }
    SECTION("a dense write over a tiled tensor replaces it, tiles and all") {
        {
            TensorFile            f(tmp.path, TensorFile::Mode::ReadWrite);
            RuntimeTensor<double> dense("dense", std::vector<size_t>{3, 2});
            dense.zero();
            f.write("A", dense);
            CHECK_FALSE(f.is_tiled("A"));
            CHECK_FALSE(f.contains("A[0,0]"));
            CHECK_FALSE(f.contains("A[1,0]"));
        }
        TensorFile in(tmp.path, TensorFile::Mode::Read);
        CHECK(in.tensor_names() == std::vector<std::string>{"A", "B", "D"});
    }
    SECTION("a tiled write over a tiled tensor leaves exactly the new tiles") {
        auto const other = filled<double>("A", Grid{{1, 2}, {2}}, {{1, 0}}, 5.0);
        {
            TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
            f.write("A", other);
        }
        require_same(read_back("A"), other);
    }
}

// Every name of the form name[...] belongs to the tiled tensor name, so an entry already holding
// one would be read as a tile it was never written as.
TEST_CASE("An entry outside a tiled tensor with one of its tile names is refused", "[TensorIO][Tiled][Error]") {
    TempFile const        tmp("stray.etn");
    RuntimeTensor<double> loose("loose", std::vector<size_t>{7});
    loose.zero();
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("S[3,3]", loose);
        out.write("U", filled<double>("U", Grid{{2}, {2}}, {{0, 0}}));
    }
    TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
    CHECK_THROWS_WITH(f.write("S", filled<double>("S", Grid{{2}, {2}}, {{0, 0}})),
                      Catch::Matchers::ContainsSubstring("already holds an entry named 'S[3,3]'"));
    CHECK_FALSE(f.contains("S"));
    CHECK_THROWS_WITH(f.rename("U", "S"), Catch::Matchers::ContainsSubstring("already holds an entry named 'S[3,3]'"));
    CHECK(f.tiles("U") == std::vector<Coords>{{0, 0}});
}

TEST_CASE("A file is version 4 only while it holds a tiled tensor", "[TensorIO][Tiled]") {
    TempFile const        tmp("version.etn");
    RuntimeTensor<double> dense("dense", std::vector<size_t>{2});
    dense.zero();
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("D", dense);
    }
    CHECK(header_of(tmp.path).version == ETN_VERSION_DENSE);
    {
        TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
        f.write("T", filled<double>("T", Grid{{1}}, {{0}}));
    }
    // A library that predates tiles reads at most ETN_VERSION_DENSE, so it refuses this file rather
    // than reading the grid as elements.
    CHECK(header_of(tmp.path).version == ETN_VERSION_TILED);
    CHECK(ETN_VERSION_TILED > ETN_VERSION_DENSE);
    {
        TensorFile f(tmp.path, TensorFile::Mode::ReadWrite);
        f.remove("T");
    }
    CHECK(header_of(tmp.path).version == ETN_VERSION_DENSE);
}

TEST_CASE("A damaged grid or a kind byte in an older file is reported when the file is opened", "[TensorIO][Tiled][Error]") {
    TempFile const tmp("damaged.etn");
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        out.write("T", filled<double>("T", Grid{{2, 3}, {4}}, {{1, 0}}));
    }
    auto        bytes  = file_calls::file_bytes(tmp.path);
    auto const  header = header_of(tmp.path);
    TensorEntry grid{};
    for (uint32_t i = 0; i < header.num_tensors; ++i) {
        TensorEntry entry{};
        std::memcpy(&entry, bytes.data() + header.entry_table_offset + i * sizeof(TensorEntry), sizeof(entry));
        if (entry.is_grid()) {
            grid = entry;
        }
    }
    REQUIRE(grid.is_grid());

    SECTION("tile sizes that do not add to the extent") {
        // The grid's words are the tile counts (2, 1), then the sizes 2, 3 and 4; make the 3 a 5.
        int64_t const five = 5;
        std::memcpy(bytes.data() + grid.data_offset + 3 * sizeof(int64_t), &five, sizeof(five));
        file_calls::put_file_bytes(tmp.path, bytes);
        CHECK_THROWS_WITH(TensorFile(tmp.path, TensorFile::Mode::Read),
                          Catch::Matchers::ContainsSubstring("its tiles on axis 0 add to 7, not its extent 5"));
    }
    SECTION("a version 3 header over a tiled table") {
        FileHeader older = header;
        older.version    = ETN_VERSION_DENSE;
        older.header_crc = tensor_io::detail::header_checksum(older);
        std::memcpy(bytes.data(), &older, sizeof(older));
        file_calls::put_file_bytes(tmp.path, bytes);
        CHECK_THROWS_WITH(TensorFile(tmp.path, TensorFile::Mode::Read), Catch::Matchers::ContainsSubstring("in a version 3 file"));
    }
}

TEST_CASE("Tile names", "[TensorIO][Tiled]") {
    CHECK(tensor_io::detail::tile_entry_name("T2", {1, 0, 12}) == "T2[1,0,12]");
    auto const parsed = tensor_io::detail::parse_tile_name("T2[1,0,12]");
    REQUIRE(parsed.has_value());
    CHECK(parsed->first == "T2");
    CHECK(parsed->second == Coords{1, 0, 12});
    CHECK(tensor_io::detail::parse_tile_name("a[b][3]")->first == "a[b]");
    for (auto const *not_a_tile : {"T2", "T2[", "T2[]x", "[1]", "T2[1,]", "T2[,1]", "T2[-1]", "T2[1 ]", "T2[1].next"}) {
        CAPTURE(not_a_tile);
        CHECK_FALSE(tensor_io::detail::parse_tile_name(not_a_tile).has_value());
    }
}
