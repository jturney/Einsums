//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file SlabStreaming.cpp
/// @brief A backed tensor read a slab at a time, and never loaded whole.
///
/// The backing here serves slabs out of a tensor held in memory and records every range it is
/// asked for, so a case can assert what was READ, not only what came out: a stream that quietly
/// fell back to the whole load would produce the right numbers and fail here. Expected values come
/// from reference_einsum over the same tensor.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
// Not reached through the umbrella header, which does not carry these passes.
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/ComputeGraph/Passes/AxisTiling.hpp>
#include <Einsums/ComputeGraph/Passes/Materialization.hpp>
#include <Einsums/ComputeGraph/Passes/Reorder.hpp>
#include <Einsums/ComputeGraph/Passes/SlabStreaming.hpp>
#include <Einsums/ComputeGraph/TensorBacking.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorBase/Options.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

RuntimeTensor<double> filled(std::string name, std::vector<std::size_t> dims, unsigned seed) {
    RuntimeTensor<double> out(std::move(name), std::move(dims));
    for (std::size_t i = 0; i < out.size(); ++i) {
        seed          = (seed * 1103515245U) + 12345U;
        out.data()[i] = (static_cast<double>((seed >> 8U) % 2048U) / 1024.0) - 1.0;
    }
    return out;
}

using Ranges = std::vector<std::pair<std::size_t, std::size_t>>;

/// A backing over a tensor in memory that keeps a log of every slab it served.
struct MemoryStore {
    RuntimeTensor<double> source;
    std::vector<Ranges>   reads;

    explicit MemoryStore(RuntimeTensor<double> tensor) : source(std::move(tensor)) {}

    cg::TensorBacking backing() {
        cg::TensorBacking out;
        out.kind      = "slab_test.memory";
        out.location  = {{"name", source.name()}};
        out.dims      = source.dims();
        out.dtype     = packed_gemm::ScalarType::Float64;
        out.read_slab = [this](void *destination, Ranges const &ranges) {
            reads.push_back(ranges);
            auto                    *dst  = static_cast<double *>(destination);
            std::size_t const        rank = ranges.size();
            std::vector<std::size_t> index(rank);
            for (std::size_t d = 0; d < rank; ++d) {
                index[d] = ranges[d].first;
            }
            std::size_t count = 1;
            for (auto const &[lo, hi] : ranges) {
                count *= hi - lo;
            }
            // Column-major over the slab, which is the order a backing promises.
            for (std::size_t n = 0; n < count; ++n) {
                // By the source's own strides, which follow whatever layout it was built in.
                std::size_t offset = 0;
                for (std::size_t d = 0; d < rank; ++d) {
                    offset += index[d] * source.stride(static_cast<int>(d));
                }
                dst[n] = source.data()[offset];
                for (std::size_t d = 0; d < rank; ++d) {
                    if (++index[d] < ranges[d].second) {
                        break;
                    }
                    index[d] = ranges[d].first;
                }
            }
        };
        return out;
    }

    /// Whether some read asked for the whole tensor at once.
    [[nodiscard]] bool read_whole() const {
        return std::ranges::any_of(reads, [&](Ranges const &ranges) {
            for (std::size_t d = 0; d < ranges.size(); ++d) {
                if (ranges[d].first != 0 || ranges[d].second != source.dim(static_cast<int>(d))) {
                    return false;
                }
            }
            return true;
        });
    }
};

/// A write backing over column-major storage in memory that logs every slab it reads and writes.
/// The storage takes its shape from the tensor the backing is annotated on, as a file entry does.
struct WriteStore {
    std::string              name;
    std::vector<std::size_t> dims;
    std::vector<double>      storage;
    std::vector<Ranges>      reads;
    std::vector<Ranges>      writes;

    explicit WriteStore(std::string tensor) : name(std::move(tensor)) {}

    /// Visit every element of @p ranges in column-major order with its offset in the storage.
    template <typename F>
    void walk(Ranges const &ranges, F &&visit) const {
        std::size_t const        rank = ranges.size();
        std::vector<std::size_t> index(rank);
        std::size_t              count = 1;
        for (std::size_t d = 0; d < rank; ++d) {
            index[d] = ranges[d].first;
            count *= ranges[d].second - ranges[d].first;
        }
        for (std::size_t n = 0; n < count; ++n) {
            std::size_t offset = 0;
            std::size_t stride = 1;
            for (std::size_t d = 0; d < rank; ++d) {
                offset += index[d] * stride;
                stride *= dims[d];
            }
            visit(n, offset);
            for (std::size_t d = 0; d < rank; ++d) {
                if (++index[d] < ranges[d].second) {
                    break;
                }
                index[d] = ranges[d].first;
            }
        }
    }

    cg::TensorBacking backing() {
        cg::TensorBacking out;
        out.kind     = "slab_test.memory";
        out.location = {{"name", name}};
        out.write    = true;
        out.prepare  = [this](std::vector<std::size_t> const &shape, packed_gemm::ScalarType dtype) {
            REQUIRE(dtype == packed_gemm::ScalarType::Float64);
            dims              = shape;
            std::size_t count = 1;
            for (std::size_t const extent : shape) {
                count *= extent;
            }
            // NaN until written, so an element the graph never stores cannot pass for a result.
            storage.assign(count, std::numeric_limits<double>::quiet_NaN());
            cg::TensorBacking ready;
            ready.kind      = "slab_test.memory";
            ready.location  = {{"name", name}};
            ready.dims      = shape;
            ready.dtype     = dtype;
            ready.write     = true;
            ready.read_slab = [this](void *destination, Ranges const &ranges) {
                reads.push_back(ranges);
                auto *dst = static_cast<double *>(destination);
                walk(ranges, [&](std::size_t n, std::size_t offset) { dst[n] = storage[offset]; });
            };
            ready.write_slab = [this](void const *source, Ranges const &ranges) {
                writes.push_back(ranges);
                auto const *src = static_cast<double const *>(source);
                walk(ranges, [&](std::size_t n, std::size_t offset) { storage[offset] = src[n]; });
            };
            return ready;
        };
        return out;
    }

    /// The stored tensor, as a column-major tensor of the same shape.
    [[nodiscard]] RuntimeTensor<double> stored() const {
        RuntimeTensor<double> out(name, dims);
        Ranges                whole;
        for (std::size_t const extent : dims) {
            whole.emplace_back(0, extent);
        }
        walk(whole, [&](std::size_t, std::size_t offset) {
            std::vector<std::size_t> index(dims.size());
            std::size_t              rest = offset;
            for (std::size_t d = 0; d < dims.size(); ++d) {
                index[d] = rest % dims[d];
                rest /= dims[d];
            }
            std::size_t at = 0;
            for (std::size_t d = 0; d < dims.size(); ++d) {
                at += index[d] * out.stride(static_cast<int>(d));
            }
            out.data()[at] = storage[offset];
        });
        return out;
    }
};

/// The pass alone, at a slab budget of @p bytes, then Materialization so the graph runs.
std::shared_ptr<cg::passes::SlabStreaming> stream(cg::Graph &graph, std::int64_t bytes) {
    auto pass = std::make_shared<cg::passes::SlabStreaming>();
    pass->set_slab_budget(bytes);
    cg::PassManager manager;
    manager.add(pass);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);
    return pass;
}

/// Storage runs cost nothing while this lives, so AxisTiling chooses its loop on memory traffic
/// alone. For the cases that test how a box is moved rather than which loop is chosen: with a run
/// costed, a loop over tensors this small re-reads them whole, which is right for them and moves
/// no box.
struct FreeRuns {
    std::int64_t previous{config::get(option::GraphStorageRunBytes)};
    FreeRuns() { config::set(option::GraphStorageRunBytes, std::int64_t{0}); }
    ~FreeRuns() { config::set(option::GraphStorageRunBytes, previous); }
    FreeRuns(FreeRuns const &)            = delete;
    FreeRuns &operator=(FreeRuns const &) = delete;
};

/// Sets --einsums:max-memory for one case, so both passes derive their caps from it.
struct MemoryBudget {
    std::string previous{config::get(option::MaxMemory)};
    explicit MemoryBudget(std::size_t bytes) { config::set(option::MaxMemory, std::to_string(bytes) + "b"); }
    ~MemoryBudget() { config::set(option::MaxMemory, previous); }
    MemoryBudget(MemoryBudget const &)            = delete;
    MemoryBudget &operator=(MemoryBudget const &) = delete;
};

bool declined_because(cg::passes::SlabStreaming const &pass, std::string_view fragment) {
    for (auto const &[reason, count] : pass.skip_reasons()) {
        if (reason.find(fragment) != std::string::npos) {
            return count > 0;
        }
    }
    return false;
}

std::vector<std::byte> bytes_of(RuntimeTensor<double> const &tensor) {
    std::vector<std::byte> out(tensor.size() * sizeof(double));
    std::memcpy(out.data(), tensor.data(), out.size());
    return out;
}

void check_close(RuntimeTensor<double> const &got, testing::ReferenceResult<double> const &want) {
    einsums::testing::require_tensors_close(got, want);
}

void check_close(RuntimeTensor<double> const &got, RuntimeTensor<double> const &want, double terms) {
    double scale = 0.0;
    for (std::size_t n = 0; n < want.size(); ++n) {
        scale = std::max(scale, std::abs(want.data()[n]));
    }
    for (std::size_t n = 0; n < want.size(); ++n) {
        INFO("element " << n);
        CHECK(std::abs(got.data()[n] - want.data()[n]) <= 256.0 * std::numeric_limits<double>::epsilon() * terms * scale);
    }
}

/// Rebuild every storage transfer a pass placed, in the graph and every body, from its descriptor
/// alone, as an edit to the node would. Returns how many were rebuilt.
std::size_t rebuild_transfers(cg::Graph &graph) {
    std::size_t rebuilt = 0;
    auto const  one     = [&rebuilt](cg::Graph &g) {
        for (std::size_t i = 0; i < g.num_nodes(); ++i) {
            cg::Node const &node = g.nodes()[i];
            auto const     *io   = node.op_data.get_if<cg::DiskIODescriptor>();
            if ((node.kind != cg::OpKind::DiskRead && node.kind != cg::OpKind::DiskWrite) || io == nullptr ||
                io->mode == cg::DiskIOMode::Caller) {
                continue;
            }
            // An edit that changes nothing still gives the node its executor from its fields.
            g.edit(i, [](cg::NodeEdit &) {});
            ++rebuilt;
        }
    };
    one(graph);
    graph.for_each_descendant(std::function<void(cg::Graph &)>{one});
    return rebuilt;
}

} // namespace

TEST_CASE("SlabStreaming reads a backed operand whose last letter the output keeps, a slab per block",
          "[ComputeGraph][Pass][SlabStreaming]") {
    // C[i,j] = A[i,k] B[k,j]: B's last axis is j, which C keeps, so each block writes its own
    // columns of C and the contraction is the captured one, column block by column block.
    constexpr std::size_t ni = 5;
    constexpr std::size_t nk = 4;
    constexpr std::size_t nj = 7;
    MemoryStore           store(filled("B", {nk, nj}, 11U));
    auto const            a  = filled("A", {ni, nk}, 3U);
    auto                  c  = filled("C", {ni, nj}, 5U);
    auto const            c0 = c;

    cg::Graph graph("free");
    auto     &b = graph.declare_runtime_tensor<double>("B", {nk, nj});
    graph.annotate_backing(b, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", 0.5, &c, 2.0, a, b);
    }

    // Two columns of B fit: blocks of two, and a remainder of one.
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * nk * sizeof(double)));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->blocks() == std::vector<std::int64_t>{2});

    // The same run again from executors rebuilt off the transfers' descriptors alone.
    if (GENERATE(false, true)) {
        REQUIRE(rebuild_transfers(graph) > 0);
    }
    graph.execute();
    CHECK_FALSE(b.is_materialized());
    CHECK_FALSE(store.read_whole());
    std::vector<std::pair<std::size_t, std::size_t>> columns;
    for (auto const &ranges : store.reads) {
        CHECK(ranges[0] == std::pair<std::size_t, std::size_t>{0, nk});
        columns.push_back(ranges[1]);
    }
    CHECK(columns == std::vector<std::pair<std::size_t, std::size_t>>{{0, 2}, {2, 4}, {4, 6}, {6, 7}});

    auto const expected = testing::reference_einsum("i,j <- i,k ; k,j", 0.5, c0, 2.0, a, store.source);
    check_close(c, expected);

    // A block of one index is still a block. The walk once made it a point, which drops the axis,
    // so the loop's views had no end bound and kept the axis whole ("index 'j' spans 1 elements in
    // operand B but 7 in operand C"); the fuzzer found it at a budget of one index.
    SECTION("and a block of one index is a block, not a point") {
        cg::Graph single("single");
        auto     &again = single.declare_runtime_tensor<double>("B", {nk, nj});
        single.annotate_backing(again, store.backing());
        auto d = c0;
        {
            cg::CaptureGuard const guard(single);
            cg::einsum("i,j <- i,k ; k,j", 0.5, &d, 2.0, a, again);
        }
        store.reads.clear();
        auto const one = stream(single, static_cast<std::int64_t>(nk * sizeof(double)));
        REQUIRE(one->blocks() == std::vector<std::int64_t>{1});
        single.execute();
        CHECK(store.reads.size() == nj);
        check_close(d, expected);
    }
    SECTION("and a replay reads the same blocks again, from the start") {
        store.reads.clear();
        c = c0;
        graph.execute();
        CHECK(store.reads.size() == 4);
        check_close(c, expected);
    }
}

TEST_CASE("SlabStreaming reads a box over the budget in blocks of its last axis", "[ComputeGraph][Pass][SlabStreaming]") {
    // R[k,l,p,j] = F[k,l,p,I] f[j,I], F read through the box of its cabs rows, all of its ri
    // columns. The result is small, so no loop chose a box of F, and the box was read whole as the
    // box its view names: 16 MB under an 8 MB budget in the F12 energy step. A box over the budget
    // is read in blocks of its last axis, here the summed I, whose blocks add.
    constexpr std::size_t o    = 2;
    constexpr std::size_t nobs = 3;
    constexpr std::size_t nri  = 7;
    constexpr std::size_t ncab = nri - nobs;
    constexpr std::size_t nj   = 2;
    MemoryStore           store(filled("F", {o, o, nri, nri}, 11U));
    auto const            f  = filled("f", {nj, nri}, 3U);
    auto                  r  = filled("R", {o, o, ncab, nj}, 5U);
    auto const            r0 = r;

    cg::Graph graph("box over the budget");
    auto     &big = graph.declare_runtime_tensor<double>("F", {o, o, nri, nri});
    graph.annotate_backing(big, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        auto const             whole = cg::ViewAxis::full();
        auto                  &cabs  = cg::view_runtime(big, {whole, whole, cg::ViewAxis::range(nobs, nri), whole});
        cg::einsum("k,l,p,j <- k,l,p,I ; j,I", 0.5, &r, 2.0, cabs, f);
    }

    // Two columns of the box fit.
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * o * o * ncab * sizeof(double)));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->blocks() == std::vector<std::int64_t>{2});
    graph.execute();
    CHECK_FALSE(big.is_materialized());
    for (auto const &ranges : store.reads) {
        CHECK(ranges[2] == std::pair<std::size_t, std::size_t>{nobs, nri});
        CHECK(ranges[3].second - ranges[3].first <= 2);
    }
    CHECK(store.reads.size() == 4);

    RuntimeTensor<double> box("box", std::vector<std::size_t>{o, o, ncab, nri});
    for (std::size_t q = 0; q < nri; ++q) {
        for (std::size_t p = 0; p < ncab; ++p) {
            for (std::size_t l = 0; l < o; ++l) {
                for (std::size_t k = 0; k < o; ++k) {
                    box.data()[k + (l * o) + (p * o * o) + (q * o * o * ncab)] =
                        store.source.data()[k + (l * o) + ((p + nobs) * o * o) + (q * o * o * nri)];
                }
            }
        }
    }
    check_close(r, testing::reference_einsum("k,l,p,j <- k,l,p,I ; j,I", 0.5, r0, 2.0, box, f));
}

TEST_CASE("SlabStreaming reads a box it cannot read in blocks as the box and not the whole tensor", "[ComputeGraph][Pass][SlabStreaming]") {
    // C[k,l,b,p] = F[k,l,b,r] f[r,p], F read through its (vir, obs) box and f through the rows of
    // its obs block: the other operand already slices r, the letter the blocks would walk, so the
    // box cannot be read in blocks. That decline loaded all of F, where reading the box as the box
    // holds the box.
    constexpr std::size_t o  = 2;
    constexpr std::size_t n  = 6;
    constexpr std::size_t lo = 1;
    constexpr std::size_t hi = 4;
    MemoryStore           store(filled("F", {o, o, n, n}, 11U));
    auto const            f = filled("f", {n, n}, 3U);
    RuntimeTensor<double> c("C", std::vector<std::size_t>{o, o, hi - lo, n});
    c.zero();

    cg::Graph graph("box, not blocks");
    auto     &big = graph.declare_runtime_tensor<double>("F", {o, o, n, n});
    graph.annotate_backing(big, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        auto const             whole = cg::ViewAxis::full();
        auto                  &box   = cg::view_runtime(big, {whole, whole, cg::ViewAxis::range(lo, hi), cg::ViewAxis::range(0, hi - lo)});
        auto                  &rows  = cg::view_runtime(f, {cg::ViewAxis::range(0, hi - lo), whole});
        cg::einsum("k,l,b,p <- k,l,b,r ; r,p", 0.0, &c, 1.0, box, rows);
    }
    // Under one column of the box, so the box is over the budget.
    auto const        pass = stream(graph, static_cast<std::int64_t>(o * o * (hi - lo) * sizeof(double)));
    std::string const said = fmt::format("{}", fmt::join(pass->explain(), " | "));
    INFO(said);
    CHECK(said.find("a box at a time") != std::string::npos);
    graph.execute();
    CHECK_FALSE(big.is_materialized());
    CHECK_FALSE(store.read_whole());

    RuntimeTensor<double> fbox("fbox", std::vector<std::size_t>{o, o, hi - lo, hi - lo});
    RuntimeTensor<double> frows("frows", std::vector<std::size_t>{hi - lo, n});
    for (std::size_t r = 0; r < hi - lo; ++r) {
        for (std::size_t b = 0; b < hi - lo; ++b) {
            for (std::size_t l = 0; l < o; ++l) {
                for (std::size_t k = 0; k < o; ++k) {
                    fbox.data()[k + (l * o) + (b * o * o) + (r * o * o * (hi - lo))] =
                        store.source.data()[k + (l * o) + ((b + lo) * o * o) + (r * o * o * n)];
                }
            }
        }
        for (std::size_t p = 0; p < n; ++p) {
            frows.data()[r + (p * (hi - lo))] = f.data()[r + (p * n)];
        }
    }
    check_close(c, testing::reference_einsum("k,l,b,p <- k,l,b,r ; r,p", fbox, frows));
}

TEST_CASE("SlabStreaming adds the blocks of a summed last letter, the destination scaled once", "[ComputeGraph][Pass][SlabStreaming]") {
    // C[i,j] = 0.5 C + A[i,k] B[j,k]: B's last axis is k, which is summed. The first block applies
    // the 0.5 and the rest add, so a destination scaled once per block would show.
    constexpr std::size_t ni = 3;
    constexpr std::size_t nj = 4;
    constexpr std::size_t nk = 9;
    MemoryStore           store(filled("B", {nj, nk}, 13U));
    auto const            a  = filled("A", {ni, nk}, 7U);
    auto                  c  = filled("C", {ni, nj}, 17U);
    auto const            c0 = c;

    cg::Graph graph("summed");
    auto     &b = graph.declare_runtime_tensor<double>("B", {nj, nk});
    graph.annotate_backing(b, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; j,k", 0.5, &c, 1.0, a, b);
    }

    auto const pass = stream(graph, static_cast<std::int64_t>(2 * nj * sizeof(double)));
    REQUIRE(pass->num_streamed() == 1);

    graph.execute();
    CHECK_FALSE(store.read_whole());
    CHECK(store.reads.size() == 5); // [0,2) [2,4) [4,6) [6,8) [8,9)

    auto const expected = testing::reference_einsum("i,j <- i,k ; j,k", 0.5, c0, 1.0, a, store.source);
    check_close(c, expected);

    SECTION("an overwriting contraction stays an overwrite") {
        cg::Graph overwrite("overwrite");
        auto     &again = overwrite.declare_runtime_tensor<double>("B", {nj, nk});
        overwrite.annotate_backing(again, store.backing());
        auto d      = filled("D", {ni, nj}, 23U);
        d.data()[0] = std::numeric_limits<double>::quiet_NaN();
        {
            cg::CaptureGuard const guard(overwrite);
            cg::einsum("i,j <- i,k ; j,k", 0.0, &d, 1.0, a, again);
        }
        stream(overwrite, static_cast<std::int64_t>(2 * nj * sizeof(double)));
        overwrite.execute();
        auto const want = testing::reference_einsum("i,j <- i,k ; j,k", a, store.source);
        check_close(d, want);
    }
}

// A backing writes column-major and a slab buffer the library declares follows the row-major
// option Python turns on, so the slab read scatters into the buffer's own layout.
TEST_CASE("SlabStreaming reads slabs into row-major buffers in their own layout", "[ComputeGraph][Pass][SlabStreaming]") {
    bool const previous = config::get(option::RowMajor);
    config::set(option::RowMajor, true);
    struct Restore {
        bool previous;
        ~Restore() { config::set(option::RowMajor, previous); }
    } const restore{previous};

    constexpr std::size_t ni = 3;
    constexpr std::size_t nk = 4;
    constexpr std::size_t nj = 5;
    MemoryStore           store(filled("B", {nk, nj}, 11U));
    auto const            a = filled("A", {ni, nk}, 3U);
    auto                  c = RuntimeTensor<double>("C", std::vector<std::size_t>{ni, nj});
    c.zero();

    cg::Graph graph("row_major");
    auto     &b = graph.declare_runtime_tensor<double>("B", {nk, nj});
    graph.annotate_backing(b, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &c, a, b);
    }
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * nk * sizeof(double)));
    REQUIRE(pass->num_streamed() == 1);
    graph.execute();
    CHECK_FALSE(store.read_whole());

    auto const expected = testing::reference_einsum("i,j <- i,k ; k,j", a, store.source);
    CHECK_THAT(c, einsums::testing::close_to(expected));
}

// A contraction of two backed operands, both over their share, loaded both whole. On the CCSD
// example that held the 6 MB ovvv block beside T2 for the two r1 terms once their fold was declined;
// streaming the larger holds only the smaller.
TEST_CASE("SlabStreaming streams the larger of two backed operands over their share and holds the smaller",
          "[ComputeGraph][Pass][SlabStreaming]") {
    constexpr std::size_t ni = 5;
    constexpr std::size_t nk = 4;
    constexpr std::size_t nj = 7;
    MemoryStore           store_a(filled("A", {ni, nk}, 3U));  // 160 bytes
    MemoryStore           store_b(filled("B", {nk, nj}, 11U)); // 224 bytes: the larger
    auto                  c = RuntimeTensor<double>("C", std::vector<std::size_t>{ni, nj});
    c.zero();

    cg::Graph graph("larger");
    auto     &a = graph.declare_runtime_tensor<double>("A", {ni, nk});
    auto     &b = graph.declare_runtime_tensor<double>("B", {nk, nj});
    graph.annotate_backing(a, store_a.backing());
    graph.annotate_backing(b, store_b.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &c, a, b);
    }

    // Two columns of B fit, and neither tensor does.
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * nk * sizeof(double)));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->streamed() == std::vector<std::string>{"B"});
    CHECK_FALSE(declined_because(*pass, "both operands of the contraction are backed"));

    graph.execute();
    CHECK(store_a.read_whole());
    CHECK(store_a.reads.size() == 1);
    CHECK_FALSE(store_b.read_whole());
    CHECK(store_b.reads.size() == 4);

    auto const expected = testing::reference_einsum("i,j <- i,k ; k,j", store_a.source, store_b.source);
    check_close(c, expected);
}

TEST_CASE("SlabStreaming reads two backed operands in matching blocks of their shared last letter", "[ComputeGraph][Pass][SlabStreaming]") {
    // The pair dot of explicitly correlated MP2, S[k,l] = G[k,l,p,q] F[l,k,p,q]: both operands are
    // over the budget and end in the summed letter q, so both are read a block of q at a time and
    // neither is held whole beside the other.
    constexpr std::size_t no = 2;
    constexpr std::size_t nn = 6;
    MemoryStore           store_g(filled("G", {no, no, nn, nn}, 5U));
    MemoryStore           store_f(filled("F", {no, no, nn, nn}, 17U));
    auto                  s  = filled("S", {no, no}, 23U);
    auto const            s0 = testing::reference_of(s);

    cg::Graph graph("pair_dot");
    auto     &g = graph.declare_runtime_tensor<double>("G", {no, no, nn, nn});
    auto     &f = graph.declare_runtime_tensor<double>("F", {no, no, nn, nn});
    graph.annotate_backing(g, store_g.backing());
    graph.annotate_backing(f, store_f.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("k,l <- k,l,p,q ; l,k,p,q", 0.5, &s, 2.0, g, f);
    }

    // Two columns of q of both tensors fit, and neither tensor does.
    std::size_t const column = no * no * nn * sizeof(double);
    auto const        pass   = stream(graph, static_cast<std::int64_t>(2 * 2 * column));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->streamed() == std::vector<std::string>{"G", "F"});
    CHECK_FALSE(declined_because(*pass, "held whole beside"));

    graph.execute();
    CHECK_FALSE(store_g.read_whole());
    CHECK_FALSE(store_f.read_whole());
    CHECK(store_g.reads.size() == 3);
    CHECK(store_f.reads.size() == 3);

    auto const expected = testing::reference_einsum("k,l <- k,l,p,q ; l,k,p,q", 0.5, s0, 2.0, store_g.source, store_f.source);
    check_close(s, expected);
}

TEST_CASE("SlabStreaming reads one block for both slots when both operands are one backed tensor", "[ComputeGraph][Pass][SlabStreaming]") {
    constexpr std::size_t no   = 2;
    constexpr std::size_t nn   = 6;
    auto const            spec = GENERATE(std::string("k,l <- k,l,p,q ; l,k,p,q"), std::string("k,l <- k,l,p,q ; k,l,p,q"));
    CAPTURE(spec);
    MemoryStore store_f(filled("F", {no, no, nn, nn}, 17U));
    auto        s = RuntimeTensor<double>("S", std::vector<std::size_t>{no, no});
    s.zero();

    cg::Graph graph("pair_norm");
    auto     &f = graph.declare_runtime_tensor<double>("F", {no, no, nn, nn});
    graph.annotate_backing(f, store_f.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum(cg::EinsumFormatString(spec), &s, f, f);
    }

    // Four columns of q fit: one tensor, so the whole budget goes to its block.
    std::size_t const column = no * no * nn * sizeof(double);
    auto const        pass   = stream(graph, static_cast<std::int64_t>(4 * column));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->streamed() == std::vector<std::string>{"F"});
    CHECK_FALSE(declined_because(*pass, "both operands of the contraction are backed"));

    graph.execute();
    CHECK_FALSE(store_f.read_whole());
    CHECK(store_f.reads.size() == 2);

    auto const expected = testing::reference_einsum(spec, store_f.source, store_f.source);
    check_close(s, expected);
}

TEST_CASE("SlabStreaming reads two fixed boxes in matching blocks of their shared last letter", "[ComputeGraph][Pass][SlabStreaming]") {
    // The CABS term of the explicitly correlated V and X, S[k,l] = G[k,l,p,q] F[l,k,p,q] over the
    // occupied-by-CABS blocks: both operands are constant views of their tensors. G and F differ in
    // shape and the boxes start at different places along the last axis, so each read has to be
    // shifted by its own box's offset.
    constexpr std::size_t no = 2;
    constexpr std::size_t np = 3; // the occupied block of p
    constexpr std::size_t nq = 7; // the CABS block of q
    MemoryStore           store_g(filled("G", {no, no, np + 1, nq + 2}, 5U));
    MemoryStore           store_f(filled("F", {no, no, np + 2, nq + 4}, 17U));
    auto                  s  = filled("S", {no, no}, 23U);
    auto const            s0 = testing::reference_of(s);

    cg::Graph graph("box_pair_dot");
    auto     &g = graph.declare_runtime_tensor<double>("G", {no, no, np + 1, nq + 2});
    auto     &f = graph.declare_runtime_tensor<double>("F", {no, no, np + 2, nq + 4});
    graph.annotate_backing(g, store_g.backing());
    graph.annotate_backing(f, store_f.backing());
    {
        cg::CaptureGuard const guard(graph);
        auto const             whole = cg::ViewAxis::full();
        auto const            &g_oc  = cg::view_runtime(g, {whole, whole, cg::ViewAxis::range(1, 1 + np), cg::ViewAxis::range(2, 2 + nq)});
        auto const            &f_oc  = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(2, 2 + np), cg::ViewAxis::range(4, 4 + nq)});
        cg::einsum("k,l <- k,l,p,q ; l,k,p,q", 0.5, &s, 2.0, g_oc, f_oc);
    }

    // Two positions of q of both boxes fit, and neither box does.
    std::size_t const column = no * no * np * sizeof(double);
    auto const        pass   = stream(graph, static_cast<std::int64_t>(2 * 2 * column));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->streamed() == std::vector<std::string>{"G", "F"});
    CHECK(pass->num_boxes() == 0);

    graph.execute();
    // Every read stays inside its box, and four blocks of two cover the seven positions.
    auto const inside = [](Ranges const &ranges, std::size_t p0, std::size_t q0) {
        return ranges[2].first == p0 && ranges[2].second == p0 + np && ranges[3].first >= q0 && ranges[3].second <= q0 + nq;
    };
    REQUIRE(store_g.reads.size() == 4);
    REQUIRE(store_f.reads.size() == 4);
    for (std::size_t r = 0; r < 4; ++r) {
        CHECK(inside(store_g.reads[r], 1, 2));
        CHECK(inside(store_f.reads[r], 2, 4));
    }

    auto const g_box    = testing::reference_of(store_g.source).block({0, 0, 1, 2}, {no, no, np, nq});
    auto const f_box    = testing::reference_of(store_f.source).block({0, 0, 2, 4}, {no, no, np, nq});
    auto const expected = testing::reference_einsum("k,l <- k,l,p,q ; l,k,p,q", 0.5, s0, 2.0, g_box, f_box);
    check_close(s, expected);
}

TEST_CASE("SlabStreaming reads one fixed box once a block when both operands name it", "[ComputeGraph][Pass][SlabStreaming]") {
    constexpr std::size_t no = 2;
    constexpr std::size_t np = 3;
    constexpr std::size_t nq = 6;
    MemoryStore           store_f(filled("F", {no, no, np + 2, nq + 4}, 17U));
    auto                  s = RuntimeTensor<double>("S", std::vector<std::size_t>{no, no});
    s.zero();

    cg::Graph graph("box_pair_norm");
    auto     &f = graph.declare_runtime_tensor<double>("F", {no, no, np + 2, nq + 4});
    graph.annotate_backing(f, store_f.backing());
    {
        cg::CaptureGuard const guard(graph);
        auto const             whole = cg::ViewAxis::full();
        // Two views of one box, as two calls to cg.view with the same space names make.
        auto const &left  = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(2, 2 + np), cg::ViewAxis::range(4, 4 + nq)});
        auto const &right = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(2, 2 + np), cg::ViewAxis::range(4, 4 + nq)});
        cg::einsum("k,l <- k,l,p,q ; l,k,p,q", &s, left, right);
    }

    std::size_t const column = no * no * np * sizeof(double);
    auto const        pass   = stream(graph, static_cast<std::int64_t>(4 * column));
    REQUIRE(pass->num_streamed() == 1);
    CHECK(pass->streamed() == std::vector<std::string>{"F"});

    graph.execute();
    CHECK(store_f.reads.size() == 2);
    auto const f_box    = testing::reference_of(store_f.source).block({0, 0, 2, 4}, {no, no, np, nq});
    auto const expected = testing::reference_einsum("k,l <- k,l,p,q ; l,k,p,q", f_box, f_box);
    check_close(s, expected);
}

TEST_CASE("SlabStreaming leaves a backed tensor that fits its share to the whole load", "[ComputeGraph][Pass][SlabStreaming]") {
    MemoryStore store(filled("B", {4, 3}, 11U));
    auto const  a = filled("A", {5, 4}, 3U);
    auto        c = RuntimeTensor<double>("C", std::vector<std::size_t>{5, 3});
    c.zero();

    cg::Graph graph("fits");
    auto     &b = graph.declare_runtime_tensor<double>("B", {4, 3});
    graph.annotate_backing(b, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &c, a, b);
    }

    SECTION("under a budget it fits") {
        auto const pass = stream(graph, static_cast<std::int64_t>(4 * 3 * sizeof(double)));
        CHECK(pass->num_streamed() == 0);
        CHECK(declined_because(*pass, "fits its share of the budget"));
    }
    SECTION("and with the pass off") {
        auto const pass = stream(graph, 0);
        CHECK(pass->num_streamed() == 0);
        CHECK(declined_because(*pass, "no slab budget"));
    }
    graph.execute();
    CHECK(store.read_whole());
    CHECK(store.reads.size() == 1);
}

TEST_CASE("SlabStreaming declines what a block of the last axis cannot express, and says why", "[ComputeGraph][Pass][SlabStreaming]") {
    MemoryStore store(filled("B", {4, 4}, 11U));
    MemoryStore other(filled("X", {4, 4}, 29U));
    auto const  a = filled("A", {4, 4}, 3U);
    auto        c = RuntimeTensor<double>("C", std::vector<std::size_t>{4, 4});
    c.zero();
    std::int64_t const small = static_cast<std::int64_t>(4 * sizeof(double));

    SECTION("one backed tensor on both sides") {
        cg::Graph graph("both");
        auto     &b = graph.declare_runtime_tensor<double>("B", {4, 4});
        graph.annotate_backing(b, store.backing());
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("i,j <- i,k ; k,j", &c, b, b);
        }
        auto const pass = stream(graph, small);
        CHECK(pass->num_streamed() == 0);
        CHECK(declined_because(*pass, "both operands of the contraction are backed"));
    }
    SECTION("the last letter repeated") {
        cg::Graph graph("repeat");
        auto     &b = graph.declare_runtime_tensor<double>("B", {4, 4});
        graph.annotate_backing(b, store.backing());
        auto d = RuntimeTensor<double>("D", std::vector<std::size_t>{4});
        d.zero();
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("i <- i,k ; k,k", &d, a, b);
        }
        auto const pass = stream(graph, small);
        CHECK(pass->num_streamed() == 0);
        CHECK(declined_because(*pass, "repeats"));
    }
}

// An empty destination was once rewritten anyway, and the loop's range view of it kept the full
// extent of the streamed letter, so capture refused the shapes ("index 'j' spans 1 elements in
// operand B but 2 in operand C"). The fuzzer drew it as i = 0 in "i,j <- i,k ; k,j".
TEST_CASE("SlabStreaming leaves a contraction with an empty operand as captured", "[ComputeGraph][Pass][SlabStreaming]") {
    MemoryStore store(filled("B", {1, 2}, 11U));
    auto const  a = RuntimeTensor<double>("A", std::vector<std::size_t>{0, 1});
    auto        c = RuntimeTensor<double>("C", std::vector<std::size_t>{0, 2});

    cg::Graph graph("empty");
    auto     &b = graph.declare_runtime_tensor<double>("B", {1, 2});
    graph.annotate_backing(b, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &c, a, b);
    }
    auto const pass = stream(graph, static_cast<std::int64_t>(sizeof(double)));
    CHECK(pass->num_streamed() == 0);
    CHECK(declined_because(*pass, "has no elements"));
    graph.execute();
}

TEST_CASE("SlabStreaming streams the shared integrals inside AxisTiling's block loop", "[ComputeGraph][Pass][SlabStreaming]") {
    // The density-fitted particle ladder, written over every index:
    //   H[Q,a,f,i,j]  = sum_e Bvv[Q,a,e] Tau[i,j,e,f]
    //   r2[i,j,a,b]  += sum_Qf H[Q,a,f,i,j] Bvv[Q,b,f]
    // AxisTiling streams H in blocks of an occupied index, and every block reads ALL of Bvv, the
    // panel the blocking reuses. With Bvv backed and over its share, each block's two
    // contractions read it a slab at a time, so it is never held whole.
    constexpr std::size_t o    = 4;
    constexpr std::size_t v    = 5;
    constexpr std::size_t naux = 6;
    MemoryStore           store(filled("Bvv", {naux, v, v}, 11U));
    auto const            tau = filled("Tau", {o, o, v, v}, 13U);
    auto                  r2  = filled("r2", {o, o, v, v}, 17U);
    auto const            r20 = r2;

    cg::Graph graph("ladder");
    {
        auto &bvv = graph.declare_runtime_tensor<double>("Bvv", {naux, v, v});
        graph.annotate_backing(bvv, store.backing());
        auto                  &half = graph.scratch_runtime<double>("H", std::vector<std::size_t>{naux, v, v, o, o});
        cg::CaptureGuard const guard(graph);
        cg::einsum("Q,a,f,i,j <- Q,a,e ; i,j,e,f", &half, bvv, tau);
        cg::einsum("i,j,a,b <- Q,a,f,i,j ; Q,b,f", 1.0, &r2, 1.0, half, bvv);
    }

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(2 * naux * v * v * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(naux * v * 2 * sizeof(double)));
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    REQUIRE(tiling->num_tiled() == 1);
    // Both contractions of every block loop AxisTiling emitted.
    CHECK(slabs->num_streamed() >= 2);
    CHECK(std::ranges::all_of(slabs->streamed(), [](std::string const &name) { return name == "Bvv"; }));
    CHECK(materialize->num_loaded() == 0);

    graph.execute();
    CHECK_FALSE(store.read_whole());
    CHECK_FALSE(store.reads.empty());

    auto const half     = testing::reference_einsum("Q,a,f,i,j <- Q,a,e ; i,j,e,f", store.source, tau);
    auto const expected = testing::reference_einsum("i,j,a,b <- Q,a,f,i,j ; Q,b,f", 1.0, r20, 1.0, half, store.source);
    check_close(r2, expected);
}

TEST_CASE("SlabStreaming reads the box AxisTiling's view names, at every iteration of its loop", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    //   H[Q,a,f] = sum_e Bvv[Q,a,e] X[e,f]
    //   out[a]   = sum_Qf H[Q,a,f] Y[Q,f]
    // AxisTiling loops over an axis of H, and every iteration views the box of Bvv that block
    // needs: Bvv[:, a-block, :] over a, or Bvv[Q-block, :, :] over Q, which the second contraction
    // sums into out. That view used to have Bvv loaded whole before the loop; the loop has already
    // chosen the box, so each iteration now reads exactly that box, whichever axis it is on.
    constexpr std::size_t naux = 6;
    constexpr std::size_t v    = 5;
    constexpr std::size_t w    = 3;
    MemoryStore           store(filled("Bvv", {naux, v, v}, 11U));
    auto const            x   = filled("X", {v, w}, 13U);
    auto const            y   = filled("Y", {naux, w}, 7U);
    auto                  out = filled("out", {v}, 17U);

    cg::Graph graph("box");
    {
        auto &bvv = graph.declare_runtime_tensor<double>("Bvv", {naux, v, v});
        graph.annotate_backing(bvv, store.backing());
        auto &half = graph.declare_runtime_tensor<double>("H", std::vector<std::size_t>{naux, v, w}, /*intermediate=*/true);
        cg::CaptureGuard const guard(graph);
        cg::einsum("Q,a,f <- Q,a,e ; e,f", &half, bvv, x);
        cg::einsum("a <- Q,a,f ; Q,f", &out, half, y);
    }

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(2 * naux * w * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(naux * v * 2 * sizeof(double)));
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    REQUIRE(tiling->num_tiled() == 1);
    CHECK(slabs->num_boxes() >= 1);
    CHECK(materialize->num_loaded() == 0);

    // The same run again from executors rebuilt off the transfers' descriptors alone.
    if (GENERATE(false, true)) {
        REQUIRE(rebuild_transfers(graph) > 0);
    }
    graph.execute();
    CHECK_FALSE(store.read_whole());
    // Every read is a box, and together they cover every element exactly once.
    std::vector<int> covered(naux * v * v, 0);
    for (auto const &ranges : store.reads) {
        REQUIRE(ranges.size() == 3);
        for (std::size_t q = ranges[0].first; q < ranges[0].second; ++q) {
            for (std::size_t a = ranges[1].first; a < ranges[1].second; ++a) {
                for (std::size_t e = ranges[2].first; e < ranges[2].second; ++e) {
                    ++covered[q + (a * naux) + (e * naux * v)];
                }
            }
        }
    }
    CHECK(std::ranges::all_of(covered, [](int count) { return count == 1; }));

    auto const half     = testing::reference_einsum("Q,a,f <- Q,a,e ; e,f", store.source, x);
    auto const expected = testing::reference_einsum("a <- Q,a,f ; Q,f", half, y);
    check_close(out, expected);
}

TEST_CASE("SlabStreaming writes the box AxisTiling's view names, at every iteration of its loop", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    //   H[Q,a,n] = sum_m P[Q,m,n] C[m,a]
    //   W[Q,a,b] = sum_n H[Q,a,n] C[n,b]
    // H is an intermediate over the cap, so AxisTiling loops over one of its axes and the second
    // contraction, H's reader, joins the loop and writes W through a view that slices it. That view
    // used to leave W computed whole in memory and stored after the loop; now each iteration writes
    // the box it computed, and W is never held whole.
    constexpr std::size_t naux = 6;
    constexpr std::size_t nbf  = 4;
    constexpr std::size_t v    = 5;
    WriteStore            store("W");
    auto const            p = filled("P", {naux, nbf, nbf}, 3U);
    auto const            c = filled("C", {nbf, v}, 7U);

    cg::Graph graph("box write");
    {
        auto &w = graph.declare_runtime_tensor<double>("W", {naux, v, v});
        graph.annotate_backing(w, store.backing());
        auto &half = graph.declare_runtime_tensor<double>("H", std::vector<std::size_t>{naux, v, nbf}, /*intermediate=*/true);
        cg::CaptureGuard const guard(graph);
        cg::einsum("Q,a,n <- Q,m,n ; m,a", &half, p, c);
        cg::einsum("Q,a,b <- Q,a,n ; n,b", &w, half, c);
    }

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(2 * naux * nbf * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(naux * v * 2 * sizeof(double)));
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    std::string said;
    for (auto const &[reason, count] : slabs->skip_reasons()) {
        said += fmt::format("{} x {}; ", count, reason);
    }
    INFO(fmt::format("tiling: {}; slabs: {}", fmt::join(tiling->explain(), " | "), said));
    REQUIRE(tiling->num_tiled() == 1);
    CHECK(slabs->num_boxes() >= 1);
    CHECK(graph.verify().empty());

    // The same run again from executors rebuilt off the transfers' descriptors alone.
    if (GENERATE(false, true)) {
        REQUIRE(rebuild_transfers(graph) > 0);
    }
    graph.execute();
    // No write covers the whole tensor, and together the writes cover every element exactly once.
    std::vector<int> covered(naux * v * v, 0);
    for (auto const &ranges : store.writes) {
        REQUIRE(ranges.size() == 3);
        CHECK_FALSE((ranges[0] == std::pair<std::size_t, std::size_t>{0, naux} && ranges[1] == std::pair<std::size_t, std::size_t>{0, v} &&
                     ranges[2] == std::pair<std::size_t, std::size_t>{0, v}));
        for (std::size_t q = ranges[0].first; q < ranges[0].second; ++q) {
            for (std::size_t a = ranges[1].first; a < ranges[1].second; ++a) {
                for (std::size_t b = ranges[2].first; b < ranges[2].second; ++b) {
                    ++covered[q + (a * naux) + (b * naux * v)];
                }
            }
        }
    }
    CHECK(std::ranges::all_of(covered, [](int count) { return count == 1; }));

    auto const half = testing::reference_einsum("Q,a,n <- Q,m,n ; m,a", p, c);
    auto const want = testing::reference_einsum("Q,a,b <- Q,a,n ; n,b", half, c);
    check_close(store.stored(), want);
}

TEST_CASE("SlabStreaming reads both backed operands of a contraction a box at a time", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    //   T[Q,a,b] = sum_e Bvv[Q,a,e] Bvv[Q,b,e]
    //   out[a,b,c] = sum_Q T[Q,a,b] y[Q,c]
    // The (ae|bf)-like product reads one backed tensor twice. T is over the cap and a and b are
    // too short for slicing them to bring it under, so AxisTiling loops over Q and both views of
    // Bvv are Q-boxes. A contraction with two backed operands used to have Bvv loaded whole; each
    // box is now read on its own, so the whole tensor is never read.
    constexpr std::size_t naux = 12;
    constexpr std::size_t v    = 2;
    constexpr std::size_t e    = 3;
    MemoryStore           store(filled("Bvv", {naux, v, e}, 11U));
    auto const            y   = filled("y", {naux, 2}, 5U);
    auto                  out = filled("out", {v, v, 2}, 17U);

    cg::Graph graph("two boxes");
    {
        auto &bvv = graph.declare_runtime_tensor<double>("Bvv", {naux, v, e});
        graph.annotate_backing(bvv, store.backing());
        auto                  &t = graph.declare_runtime_tensor<double>("T", std::vector<std::size_t>{naux, v, v}, /*intermediate=*/true);
        cg::CaptureGuard const guard(graph);
        cg::einsum("Q,a,b <- Q,a,e ; Q,b,e", &t, bvv, bvv);
        cg::einsum("a,b,c <- Q,a,b ; Q,c", &out, t, y);
    }

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(2 * v * v * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(naux * sizeof(double)));
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    REQUIRE(tiling->num_tiled() == 1);
    CHECK(slabs->num_boxes() >= 2);
    CHECK_FALSE(declined_because(*slabs, "both operands"));
    CHECK(materialize->num_loaded() == 0);

    graph.execute();
    CHECK_FALSE(store.read_whole());

    auto const t        = testing::reference_einsum("Q,a,b <- Q,a,e ; Q,b,e", store.source, store.source);
    auto const expected = testing::reference_einsum("a,b,c <- Q,a,b ; Q,c", t, y);
    check_close(out, expected);
}

TEST_CASE("AxisTiling slices a write-backed tensor's box through the constant view that names it", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    // The explicitly correlated integral stage writes each block of F[act, act, ri, ri] through a
    // constant view of it: F[a,c,b,d] (obs, cabs) = sum_s T[a,b,c,s] C[s,d]. AxisTiling used to
    // decline any statement that names a view, so the box was computed whole in memory; now it
    // slices the box, each slice a view of F itself, and SlabStreaming writes every block of the
    // box into F's storage. The rest of F's storage is never written.
    constexpr std::size_t o    = 2;
    constexpr std::size_t nobs = 3;
    constexpr std::size_t nri  = 8;
    constexpr std::size_t ncab = nri - nobs;
    constexpr std::size_t ns   = 4;
    // Where the box starts along the axis the loop slices: at 0, and past it, where every slice's
    // bounds are the walk's shifted by the box's start.
    std::size_t const lo = GENERATE(std::size_t{0}, std::size_t{4});
    WriteStore        store("F");
    auto const        t = filled("T", {o, nobs, o, ns}, 3U);
    auto const        c = filled("C", {ns, ncab}, 7U);

    cg::Graph graph("box through a view");
    {
        auto &f = graph.declare_runtime_tensor<double>("F", {o, o, nri, nri});
        graph.annotate_backing(f, store.backing());
        auto const             whole = cg::ViewAxis::full();
        cg::CaptureGuard const guard(graph);
        auto &box = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(lo, lo + nobs), cg::ViewAxis::range(nobs, nri)});
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 0.0, &box, 1.0, t, c);
    }
    CHECK(graph.verify().empty());

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(o * o * nobs * 2 * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(o * o * nobs * 2 * sizeof(double)));
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);
    INFO(fmt::format("tiling: {}", fmt::join(tiling->explain(), " | ")));
    REQUIRE(tiling->num_tiled() == 1);
    CHECK(slabs->num_boxes() >= 1);
    CHECK(graph.verify().empty());

    graph.execute();
    // Every write lands inside the box, none covers all of it, and together they cover it once.
    std::vector<int> covered(o * o * nri * nri, 0);
    for (auto const &ranges : store.writes) {
        REQUIRE(ranges.size() == 4);
        CHECK(ranges[2].first >= lo);
        CHECK(ranges[2].second <= lo + nobs);
        CHECK(ranges[3].first >= nobs);
        CHECK(ranges[3].second <= nri);
        CHECK_FALSE((ranges[2] == std::pair<std::size_t, std::size_t>{lo, lo + nobs} &&
                     ranges[3] == std::pair<std::size_t, std::size_t>{nobs, nri}));
        for (std::size_t a = ranges[0].first; a < ranges[0].second; ++a) {
            for (std::size_t b = ranges[1].first; b < ranges[1].second; ++b) {
                for (std::size_t p = ranges[2].first; p < ranges[2].second; ++p) {
                    for (std::size_t q = ranges[3].first; q < ranges[3].second; ++q) {
                        ++covered[a + (b * o) + (p * o * o) + (q * o * o * nri)];
                    }
                }
            }
        }
    }
    for (std::size_t a = 0; a < o; ++a) {
        for (std::size_t b = 0; b < o; ++b) {
            for (std::size_t p = 0; p < nri; ++p) {
                for (std::size_t q = 0; q < nri; ++q) {
                    bool const inside = p >= lo && p < lo + nobs && q >= nobs;
                    CHECK(covered[a + (b * o) + (p * o * o) + (q * o * o * nri)] == (inside ? 1 : 0));
                }
            }
        }
    }
    // The box of what was stored, against the contraction it holds.
    auto const            stored = store.stored();
    RuntimeTensor<double> got("got", {o, o, nobs, ncab});
    for (std::size_t a = 0; a < o; ++a) {
        for (std::size_t b = 0; b < o; ++b) {
            for (std::size_t p = 0; p < nobs; ++p) {
                for (std::size_t q = 0; q < ncab; ++q) {
                    got.data()[a + (b * o) + (p * o * o) + (q * o * o * nobs)] =
                        stored.data()[a + (b * o) + ((lo + p) * o * o) + ((nobs + q) * o * o * nri)];
                }
            }
        }
    }
    check_close(got, testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", t, c));
}

TEST_CASE("SlabStreaming streams two boxes of one write-backed tensor, each from its own loop", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    // The integral stage writes several blocks of F, each through a view of its own. A box is its
    // own region: the statement writing the other box does not touch it, so each statement is
    // sliced in a loop of its own. Each loop's slices stay inside its box, so the two loops'
    // writes cannot meet, and SlabStreaming streams both. Deciding one alone used to see the other
    // loop write F in memory and compute F whole, since storing one box while the other stays in
    // memory would let the store of F after its last writer overwrite it.
    constexpr std::size_t o    = 2;
    constexpr std::size_t nobs = 3;
    constexpr std::size_t nri  = 7;
    constexpr std::size_t ncab = nri - nobs;
    constexpr std::size_t ns   = 4;
    WriteStore            store("F");
    auto const            t = filled("T", {o, nobs, o, ns}, 3U);
    auto const            c = filled("C", {ns, ncab}, 7U);
    auto const            u = filled("U", {o, ncab, o, ns}, 5U);
    auto const            d = filled("D", {ns, nobs}, 9U);

    cg::Graph graph("two boxes");
    {
        auto &f = graph.declare_runtime_tensor<double>("F", {o, o, nri, nri});
        graph.annotate_backing(f, store.backing());
        auto const             whole = cg::ViewAxis::full();
        cg::CaptureGuard const guard(graph);
        auto                  &oc = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(0, nobs), cg::ViewAxis::range(nobs, nri)});
        auto                  &co = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(nobs, nri), cg::ViewAxis::range(0, nobs)});
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 0.0, &oc, 1.0, t, c);
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 0.0, &co, 1.0, u, d);
    }
    REQUIRE(graph.verify().empty());

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(o * o * nobs * 2 * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(o * o * nobs * 2 * sizeof(double)));
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);
    INFO(fmt::format("tiling: {}", fmt::join(tiling->explain(), " | ")));
    CHECK(tiling->num_tiled() == 2);
    CHECK(graph.verify().empty());
    CHECK(slabs->num_boxes() >= 2);

    graph.execute();
    // No write covers F whole, and together the writes cover both boxes once and nothing else.
    std::vector<int> covered(o * o * nri * nri, 0);
    for (auto const &ranges : store.writes) {
        REQUIRE(ranges.size() == 4);
        CHECK_FALSE((ranges[2] == std::pair<std::size_t, std::size_t>{0, nri} && ranges[3] == std::pair<std::size_t, std::size_t>{0, nri}));
        store.walk(ranges, [&](std::size_t, std::size_t offset) { ++covered[offset]; });
    }
    auto const stored = store.stored();
    auto const at     = [&](std::size_t a, std::size_t b, std::size_t p, std::size_t q) {
        return stored.data()[a + (b * o) + (p * o * o) + (q * o * o * nri)];
    };
    RuntimeTensor<double> got_oc("oc", {o, o, nobs, ncab});
    RuntimeTensor<double> got_co("co", {o, o, ncab, nobs});
    for (std::size_t a = 0; a < o; ++a) {
        for (std::size_t b = 0; b < o; ++b) {
            for (std::size_t p = 0; p < nri; ++p) {
                for (std::size_t q = 0; q < nri; ++q) {
                    bool const in_oc = p < nobs && q >= nobs;
                    bool const in_co = p >= nobs && q < nobs;
                    CHECK(covered[a + (b * o) + (p * o * o) + (q * o * o * nri)] == ((in_oc || in_co) ? 1 : 0));
                    if (in_oc) {
                        got_oc.data()[a + (b * o) + (p * o * o) + ((q - nobs) * o * o * nobs)] = at(a, b, p, q);
                    } else if (in_co) {
                        got_co.data()[a + (b * o) + ((p - nobs) * o * o) + (q * o * o * ncab)] = at(a, b, p, q);
                    } else {
                        CHECK(std::isnan(at(a, b, p, q)));
                    }
                }
            }
        }
    }
    check_close(got_oc, testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", t, c));
    check_close(got_co, testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", u, d));
}

TEST_CASE("SlabStreaming streams a box several statements fill in turn beside another box of the tensor",
          "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    // The robust density fit writes each block of F with three statements into one view: the fit
    // overwrites it, and two corrections add into it. Their box is one box, filled in turn; counted
    // as three boxes that meet, it held F whole. A block AxisTiling cuts into a loop and a remainder
    // is walked by two loops, whose slices declare the part each walks rather than the whole box;
    // declaring the box, the two loops looked like two writers of one box and held F whole too.
    constexpr std::size_t o    = 2;
    constexpr std::size_t nobs = 1;
    constexpr std::size_t nri  = 8;
    constexpr std::size_t ncab = nri - nobs;
    constexpr std::size_t ns   = 3;
    WriteStore            store("F");
    auto const            t  = filled("T", {o, nobs, o, ns}, 3U);
    auto const            c1 = filled("C1", {ns, ncab}, 7U);
    auto const            c2 = filled("C2", {ns, ncab}, 9U);
    auto const            c3 = filled("C3", {ns, ncab}, 11U);
    auto const            u  = filled("U", {o, ncab, o, ns}, 5U);
    auto const            d  = filled("D", {ns, nobs}, 13U);

    cg::Graph graph("filled in turn");
    {
        auto &f = graph.declare_runtime_tensor<double>("F", {o, o, nri, nri});
        graph.annotate_backing(f, store.backing());
        auto const             whole = cg::ViewAxis::full();
        cg::CaptureGuard const guard(graph);
        auto                  &oc = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(0, nobs), cg::ViewAxis::range(nobs, nri)});
        auto                  &co = cg::view_runtime(f, {whole, whole, cg::ViewAxis::range(nobs, nri), cg::ViewAxis::range(0, nobs)});
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 0.0, &oc, 1.0, t, c1);
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 1.0, &oc, 1.0, t, c2);
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 1.0, &oc, -1.0, t, c3);
        cg::einsum("a,c,b,d <- a,b,c,s ; s,d", 0.0, &co, 1.0, u, d);
    }
    REQUIRE(graph.verify().empty());

    // Two of the seven cabs columns at a time: a loop of three blocks and a remainder of one.
    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(o * o * nobs * 2 * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(o * o * nobs * 2 * sizeof(double)));
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);
    std::string const said = fmt::format("{}", fmt::join(slabs->explain(), " | "));
    INFO(fmt::format("tiling: {} || slabs: {}", fmt::join(tiling->explain(), " | "), said));
    CHECK(tiling->num_tiled() == 2);
    CHECK(said.find("boxes that cannot meet") != std::string::npos);
    CHECK(graph.verify().empty());

    graph.execute();
    // No write covers F whole, and together the writes cover both boxes once and nothing else.
    std::vector<int> covered(o * o * nri * nri, 0);
    for (auto const &ranges : store.writes) {
        REQUIRE(ranges.size() == 4);
        CHECK_FALSE((ranges[2] == std::pair<std::size_t, std::size_t>{0, nri} && ranges[3] == std::pair<std::size_t, std::size_t>{0, nri}));
        store.walk(ranges, [&](std::size_t, std::size_t offset) { ++covered[offset]; });
    }
    auto const stored = store.stored();
    auto const at     = [&](std::size_t a, std::size_t b, std::size_t p, std::size_t q) {
        return stored.data()[a + (b * o) + (p * o * o) + (q * o * o * nri)];
    };
    RuntimeTensor<double> got_oc("oc", {o, o, nobs, ncab});
    RuntimeTensor<double> got_co("co", {o, o, ncab, nobs});
    for (std::size_t a = 0; a < o; ++a) {
        for (std::size_t b = 0; b < o; ++b) {
            for (std::size_t p = 0; p < nri; ++p) {
                for (std::size_t q = 0; q < nri; ++q) {
                    bool const in_oc = p < nobs && q >= nobs;
                    bool const in_co = p >= nobs && q < nobs;
                    CHECK(covered[a + (b * o) + (p * o * o) + (q * o * o * nri)] == ((in_oc || in_co) ? 1 : 0));
                    if (in_oc) {
                        got_oc.data()[a + (b * o) + (p * o * o) + ((q - nobs) * o * o * nobs)] = at(a, b, p, q);
                    } else if (in_co) {
                        got_co.data()[a + (b * o) + ((p - nobs) * o * o) + (q * o * o * ncab)] = at(a, b, p, q);
                    } else {
                        CHECK(std::isnan(at(a, b, p, q)));
                    }
                }
            }
        }
    }
    auto const fit = testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", t, c1);
    auto const add = testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", 1.0, fit, 1.0, t, c2);
    check_close(got_oc, testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", 1.0, add, -1.0, t, c3));
    check_close(got_co, testing::reference_einsum("a,c,b,d <- a,b,c,s ; s,d", u, d));
}

TEST_CASE("A reader outside the loop that writes a box reads the tensor back from its storage", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    // F[i,j] (a box of it) = A[i,k] B[k,j], then r[i] = sum_j F[i,j] W[i,j] reads F whole. AxisTiling
    // slices the box's writer into a loop the reader is not part of, since the reader names F and
    // not the box. SlabStreaming walks the top-level graph before the loop's body, so the reader is
    // left reading F in memory; the body's box writes then go to the storage, and nothing writes F
    // in memory any more. The program-order check rejected the pass for the reader that lost its
    // writer, which a fill of F from the storage, ordered after every write, stands in for.
    constexpr std::size_t ni = 3;
    constexpr std::size_t nj = 4;
    constexpr std::size_t nk = 2;
    WriteStore            store("F");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 7U);
    auto const            w = filled("W", {ni, nj}, 9U);
    auto                  r = filled("r", {ni}, 5U);

    cg::Graph graph("read after box writes");
    {
        auto &f = graph.declare_runtime_tensor<double>("F", {ni, nj});
        graph.annotate_backing(f, store.backing());
        cg::CaptureGuard const guard(graph);
        auto                  &box = cg::view_runtime(f, {cg::ViewAxis::range(0, ni), cg::ViewAxis::range(0, nj)});
        cg::einsum("i,j <- i,k ; k,j", 0.0, &box, 1.0, a, b);
        cg::einsum("i <- i,j ; i,j", 0.0, &r, 1.0, f, w);
    }
    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(ni * 2 * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(ni * 2 * sizeof(double)));
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);
    INFO(fmt::format("tiling: {}", fmt::join(tiling->explain(), " | ")));
    REQUIRE(tiling->num_tiled() == 1);
    CHECK(graph.verify().empty());

    graph.execute();
    auto const want_f = testing::reference_einsum("i,j <- i,k ; k,j", a, b);
    check_close(store.stored(), want_f);
    check_close(r, testing::reference_einsum("i <- i,j ; i,j", want_f, w));
}

TEST_CASE("AxisTiling declines a statement that names a view of a view", "[ComputeGraph][Pass][AxisTiling]") {
    // A view of a view has no box in the tensor beneath it that a slice could name directly.
    constexpr std::size_t n  = 6;
    auto const            a  = filled("A", {n, n}, 3U);
    auto const            b  = filled("B", {n, n}, 7U);
    auto                  f  = filled("F", {n + 2, n + 2}, 5U);
    auto const            f0 = f;

    cg::Graph graph("view of a view");
    {
        cg::CaptureGuard const guard(graph);
        auto                  &outer = cg::view_runtime(f, {cg::ViewAxis::range(1, n + 2), cg::ViewAxis::range(1, n + 2)});
        auto                  &inner = cg::view_runtime(outer, {cg::ViewAxis::range(0, n), cg::ViewAxis::range(0, n)});
        cg::einsum("i,j <- i,k ; k,j", 0.0, &inner, 1.0, a, b);
    }
    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(n * sizeof(double)));
    cg::PassManager manager;
    manager.add(tiling);
    graph.apply(manager);
    CHECK(tiling->num_tiled() == 0);
    CHECK(std::ranges::any_of(tiling->skip_reasons(),
                              [](auto const &entry) { return entry.first.find("box is not fixed") != std::string::npos; }));

    graph.execute();
    RuntimeTensor<double> got("got", {n, n});
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            got.data()[i + (j * n)] = f.data()[(i + 1) + ((j + 1) * (n + 2))];
        }
    }
    check_close(got, testing::reference_einsum("i,j <- i,k ; k,j", a, b));
    CHECK(f.data()[0] == f0.data()[0]);
}

TEST_CASE("SlabStreaming writes a box a contraction computes from a box it reads", "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    //   H[Q,a,f] = sum_e P[Q,a,e] X[e,f]
    //   W[Q,a,b] = sum_f H[Q,a,f] Bvv[Q,b,f]      W write-backed
    // AxisTiling loops over Q, and the second contraction reads a box of Bvv and writes a box of
    // W, with no earlier reader of Bvv's box to have read it first. A contraction that produced a write-backed tensor while reading a
    // backed one used to have W computed whole in memory and stored after the loop; the box it writes and the box it reads are independent,
    // so each iteration now does both.
    constexpr std::size_t naux = 12;
    constexpr std::size_t v    = 2;
    constexpr std::size_t e    = 3;
    MemoryStore           source(filled("Bvv", {naux, v, e}, 11U));
    WriteStore            store("W");
    auto const            x = filled("X", {e, e}, 13U);
    auto const            p = filled("P", {naux, v, e}, 19U);

    cg::Graph graph("read and write boxes");
    {
        auto &bvv = graph.declare_runtime_tensor<double>("Bvv", {naux, v, e});
        graph.annotate_backing(bvv, source.backing());
        auto &w = graph.declare_runtime_tensor<double>("W", {naux, v, v});
        graph.annotate_backing(w, store.backing());
        auto &half = graph.declare_runtime_tensor<double>("H", std::vector<std::size_t>{naux, v, e}, /*intermediate=*/true);
        cg::CaptureGuard const guard(graph);
        cg::einsum("Q,a,f <- Q,a,e ; e,f", &half, p, x);
        cg::einsum("Q,a,b <- Q,a,f ; Q,b,f", &w, half, bvv);
    }

    auto tiling = std::make_shared<cg::passes::AxisTiling>();
    tiling->set_memory_cap(static_cast<std::int64_t>(2 * v * e * sizeof(double)));
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(naux * sizeof(double)));
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    REQUIRE(tiling->num_tiled() == 1);
    CHECK_FALSE(declined_because(*slabs, "also reads a backed tensor"));
    CHECK(graph.verify().empty());

    graph.execute();
    CHECK_FALSE(source.read_whole());
    REQUIRE_FALSE(store.writes.empty());
    std::vector<int> covered(naux * v * v, 0);
    for (auto const &ranges : store.writes) {
        REQUIRE(ranges.size() == 3);
        CHECK(ranges[0].second - ranges[0].first < naux);
        for (std::size_t q = ranges[0].first; q < ranges[0].second; ++q) {
            for (std::size_t a = ranges[1].first; a < ranges[1].second; ++a) {
                for (std::size_t b = ranges[2].first; b < ranges[2].second; ++b) {
                    ++covered[q + (a * naux) + (b * naux * v)];
                }
            }
        }
    }
    CHECK(std::ranges::all_of(covered, [](int count) { return count == 1; }));

    auto const half = testing::reference_einsum("Q,a,f <- Q,a,e ; e,f", p, x);
    auto const want = testing::reference_einsum("Q,a,b <- Q,a,f ; Q,b,f", half, source.source);
    check_close(store.stored(), want);
}

TEST_CASE("SlabStreaming writes a box several statements write in turn, once after the last of them",
          "[ComputeGraph][Pass][SlabStreaming]") {
    FreeRuns const free_runs;
    //   W[i,b]  = A[i,k] B[k,b]
    //   W[i,b] += C[i,k] D[k,b]
    //   W[i,b] += F[i,b] g[b]                   W write-backed, over its share of the budget
    // Every statement writing W used to keep it whole: the first because the others write it in
    // memory, the rest because they add into it. AxisTiling now loops over W's own axes with all
    // three inside, and each box is written once, after the third, so W is never held whole.
    constexpr std::size_t ni = 4;
    constexpr std::size_t nk = 1;
    constexpr std::size_t nb = 12;
    WriteStore            store("W");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nb}, 5U);
    auto const            c = filled("C", {ni, nk}, 7U);
    auto const            d = filled("D", {nk, nb}, 11U);
    auto const            f = filled("F", {ni, nb}, 13U);
    auto const            g = filled("g", {nb}, 17U);

    // W is 384 bytes and its share 320; everything else fits beside a slice of it.
    MemoryBudget const budget(2000);
    cg::Graph          graph("three writers");
    {
        auto &w = graph.declare_runtime_tensor<double>("W", {ni, nb});
        graph.annotate_backing(w, store.backing());
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,b <- i,k ; k,b", &w, a, b);
        cg::einsum("i,b <- i,k ; k,b", 1.0, &w, 1.0, c, d);
        cg::einsum("i,b <- i,b ; b", 1.0, &w, 1.0, f, g);
    }
    auto            tiling      = std::make_shared<cg::passes::AxisTiling>();
    auto            slabs       = std::make_shared<cg::passes::SlabStreaming>();
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    REQUIRE(tiling->num_tiled() == 1);
    CHECK_FALSE(declined_because(*slabs, "adds into the write-backed tensor"));
    CHECK_FALSE(declined_because(*slabs, "another operation writes the write-backed tensor"));
    CHECK(graph.verify().empty());

    std::string said;
    for (auto const &[reason, count] : slabs->skip_reasons()) {
        said += fmt::format("{} x {}; ", count, reason);
    }
    INFO(fmt::format("tiling: {}; slabs: {}", fmt::join(tiling->explain(), " | "), said));
    graph.execute();
    // Every element stored exactly once, in boxes smaller than W.
    REQUIRE(store.writes.size() > 1);
    std::vector<int> covered(ni * nb, 0);
    for (auto const &ranges : store.writes) {
        REQUIRE(ranges.size() == 2);
        for (std::size_t i = ranges[0].first; i < ranges[0].second; ++i) {
            for (std::size_t k = ranges[1].first; k < ranges[1].second; ++k) {
                ++covered[i + (k * ni)];
            }
        }
    }
    CHECK(std::ranges::all_of(covered, [](int count) { return count == 1; }));

    auto const ab   = testing::reference_einsum("i,b <- i,k ; k,b", a, b);
    auto const abcd = testing::reference_einsum("i,b <- i,k ; k,b", 1.0, ab, 1.0, c, d);
    auto const want = testing::reference_einsum("i,b <- i,b ; b", 1.0, abcd, 1.0, f, g);
    check_close(store.stored(), want);
}

TEST_CASE("SlabStreaming keeps a box whole in memory when its first writer adds into it", "[ComputeGraph][Pass][SlabStreaming]") {
    // The first statement adds into W, so the box would start from W's value before any of them
    // wrote it. Memory holds that value; the storage, only ever written, does not. So the writes
    // stay in memory and W is stored after its last writer.
    constexpr std::size_t ni = 4;
    constexpr std::size_t nk = 1;
    constexpr std::size_t nb = 12;
    WriteStore            store("W");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nb}, 5U);

    MemoryBudget const budget(2000);
    cg::Graph          graph("adds first");
    {
        auto &w = graph.declare_runtime_tensor<double>("W", {ni, nb});
        graph.annotate_backing(w, store.backing());
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,b <- i,k ; k,b", 1.0, &w, 1.0, a, b);
        cg::einsum("i,b <- i,k ; k,b", 1.0, &w, 1.0, a, b);
    }
    auto            tiling      = std::make_shared<cg::passes::AxisTiling>();
    auto            slabs       = std::make_shared<cg::passes::SlabStreaming>();
    auto            materialize = std::make_shared<cg::passes::Materialization>();
    cg::PassManager manager;
    manager.add(tiling);
    manager.add(slabs);
    manager.add(materialize);
    graph.apply(manager);

    CHECK(declined_because(*slabs, "the first statement that writes the box adds into it"));
}

TEST_CASE("SlabStreaming produces a write-backed tensor a slab per block, straight into its storage",
          "[ComputeGraph][Pass][SlabStreaming]") {
    // T[i,j] = A[i,k] B[k,j] overwrites T, and nothing else writes it: each block computes its
    // columns of T into a slab and writes the slab, so T is never held whole. The reader after it,
    // D[i,l] = T[i,j] E[j,l], then reads T back from the storage a block of j at a time.
    constexpr std::size_t ni = 5;
    constexpr std::size_t nk = 3;
    constexpr std::size_t nj = 7;
    constexpr std::size_t nl = 2;
    WriteStore            store("T");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 7U);
    auto const            e = filled("E", {nj, nl}, 9U);
    auto                  d = filled("D", {ni, nl}, 5U);

    cg::Graph graph("produce");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", 0.0, &t, 2.0, a, b);
        cg::einsum("i,l <- i,j ; j,l", &d, t, e);
    }
    CHECK(graph.verify().empty());

    // Two columns of T fit: blocks of two, and a remainder of one.
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * ni * sizeof(double)));
    REQUIRE(pass->num_streamed() == 2);
    CHECK(pass->num_written() == 1);
    CHECK(pass->streamed() == std::vector<std::string>{"T", "T"});
    CHECK(graph.verify().empty());

    // The same run again from executors rebuilt off the transfers' descriptors alone.
    if (GENERATE(false, true)) {
        REQUIRE(rebuild_transfers(graph) > 0);
    }
    graph.execute();
    CHECK_FALSE(t.is_materialized());
    std::vector<std::pair<std::size_t, std::size_t>> written;
    for (auto const &ranges : store.writes) {
        CHECK(ranges[0] == std::pair<std::size_t, std::size_t>{0, ni});
        written.push_back(ranges[1]);
    }
    CHECK(written == std::vector<std::pair<std::size_t, std::size_t>>{{0, 2}, {2, 4}, {4, 6}, {6, 7}});
    CHECK(store.reads.size() == 4);

    auto const want_t = testing::reference_einsum("i,j <- i,k ; k,j", 2.0, a, b);
    check_close(store.stored(), want_t);

    auto const want_d = testing::reference_einsum("i,l <- i,j ; j,l", want_t, e);
    check_close(d, want_d);

    SECTION("and a replay writes every block again") {
        store.writes.clear();
        store.reads.clear();
        std::ranges::fill(store.storage, std::numeric_limits<double>::quiet_NaN());
        graph.execute();
        CHECK(store.writes.size() == 4);
        check_close(store.stored(), want_t);
    }
}

TEST_CASE("SlabStreaming builds its loops over the graph's operands, not the caller's", "[ComputeGraph][Pass][SlabStreaming]") {
    // Capture adopts each operand's storage so the caller may drop its own tensor before the graph
    // runs. The pass used to view the caller's tensor in the loops it built, and a program that
    // captured in a function and returned only the graph read freed memory in apply(). Here every
    // operand but the result is replaced, at the same address, by a tensor of another shape, which
    // a loop built over the caller's tensor would read, and both the slabs written and the result
    // read back from them are still the captured ones.
    constexpr std::size_t                ni = 5;
    constexpr std::size_t                nk = 3;
    constexpr std::size_t                nj = 7;
    constexpr std::size_t                nl = 2;
    WriteStore                           store("T");
    std::optional<RuntimeTensor<double>> a{filled("A", {ni, nk}, 3U)};
    std::optional<RuntimeTensor<double>> b{filled("B", {nk, nj}, 7U)};
    std::optional<RuntimeTensor<double>> e{filled("E", {nj, nl}, 9U)};
    auto                                 d  = filled("D", {ni, nl}, 5U);
    auto const                           d0 = d;

    auto const want_t = testing::reference_einsum("i,j <- i,k ; k,j", 2.0, *a, *b);
    auto const want_d = testing::reference_einsum("i,l <- i,j ; j,l", want_t, *e);

    cg::Graph graph("dropped operands");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", 0.0, &t, 2.0, *a, *b);
        cg::einsum("i,l <- i,j ; j,l", &d, t, *e);
    }
    for (auto *operand : {&a, &b, &e}) {
        operand->reset();
        operand->emplace(filled("other", {2, 2}, 13U));
    }

    auto const pass = stream(graph, static_cast<std::int64_t>(2 * ni * sizeof(double)));
    REQUIRE(pass->num_streamed() == 2);
    REQUIRE(pass->num_written() == 1);
    CHECK(graph.verify().empty());

    graph.execute();
    CHECK(store.writes.size() == 4);
    CHECK(store.reads.size() == 4);
    check_close(store.stored(), want_t);
    check_close(d, want_d);
}

TEST_CASE("SlabStreaming produces a write-backed tensor its setup body computes", "[ComputeGraph][Pass][SlabStreaming]") {
    // A setup node lists what its body writes as outputs of its own, so the check for a writer
    // OUTSIDE the body counted the setup node, which is the body itself, and declined. The tensor
    // was computed whole in memory and stored after.
    constexpr std::size_t ni = 5;
    constexpr std::size_t nk = 3;
    constexpr std::size_t nj = 7;
    WriteStore            store("T");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 7U);

    cg::Graph graph("setup");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        auto                  &setup = graph.add_setup("produce");
        cg::CaptureGuard const guard(setup);
        cg::einsum("i,j <- i,k ; k,j", 0.0, &t, 2.0, a, b);
    }
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * ni * sizeof(double)));
    REQUIRE(pass->num_written() == 1);
    CHECK(graph.verify().empty());

    graph.execute();
    CHECK_FALSE(t.is_materialized());
    auto const want = testing::reference_einsum("i,j <- i,k ; k,j", 2.0, a, b);
    check_close(store.stored(), want);
}

TEST_CASE("SlabStreaming loads a streamed-out tensor whole for a reader it cannot stream, after the writes",
          "[ComputeGraph][Pass][SlabStreaming]") {
    // D[j,l] = T[i,j] T[i,l] reads T twice, ending in two different letters, which this pass declines,
    // so T is filled whole from its storage. The fill carries the storage's key, so it runs after the block loops that wrote it.
    constexpr std::size_t ni = 4;
    constexpr std::size_t nk = 3;
    constexpr std::size_t nj = 5;
    WriteStore            store("T");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 7U);
    auto                  d = RuntimeTensor<double>("D", std::vector<std::size_t>{nj, nj});
    d.zero();

    cg::Graph graph("whole_reader");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &t, a, b);
        cg::einsum("j,l <- i,j ; i,l", &d, t, t);
    }
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * ni * sizeof(double)));
    REQUIRE(pass->num_written() == 1);
    CHECK(pass->num_streamed() == 1);
    CHECK(declined_because(*pass, "both operands of the contraction are backed"));

    // Ordered by the storage's key, not by where the nodes happen to sit: the fill reads T's
    // storage and each block loop writes it, so a scheduler that runs independent nodes together
    // must still put the fill after every loop. Sequential replay alone would not show a missing
    // edge, since the fill is placed after the loops anyway.
    graph.topological_sort();
    std::vector<std::size_t> level_of(graph.nodes().size(), 0);
    for (std::size_t l = 0; l < graph.dependencies().levels.size(); ++l) {
        for (std::size_t const n : graph.dependencies().levels[l]) {
            level_of[n] = l;
        }
    }
    std::optional<std::size_t> fill;
    std::vector<std::size_t>   loops;
    for (std::size_t n = 0; n < graph.nodes().size(); ++n) {
        if (graph.nodes()[n].kind == cg::OpKind::Initialize) {
            fill = n;
        } else if (graph.nodes()[n].kind == cg::OpKind::Loop) {
            loops.push_back(n);
        }
    }
    REQUIRE(fill.has_value());
    REQUIRE(loops.size() == 2);
    for (std::size_t const loop : loops) {
        CHECK(level_of[*fill] > level_of[loop]);
    }

    graph.execute();
    REQUIRE(store.reads.size() == 1);
    CHECK(store.reads[0] == Ranges{{0, ni}, {0, nj}});

    auto const want_t = testing::reference_einsum("i,j <- i,k ; k,j", a, b);
    auto const want_d = testing::reference_einsum("j,l <- i,j ; i,l", want_t, want_t);
    check_close(d, want_d);
}

TEST_CASE("SlabStreaming reads a streamed-out tensor on both sides in shared blocks, after the writes",
          "[ComputeGraph][Pass][SlabStreaming]") {
    // D[i,l] = T[i,j] T[l,j] reads T on both sides, ending in j both times, so the loops that read
    // it take one slab of j for both slots. The reads go to the storage the write loops filled, so
    // they must come after every write.
    constexpr std::size_t ni = 4;
    constexpr std::size_t nk = 3;
    constexpr std::size_t nj = 5;
    WriteStore            store("T");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 7U);
    auto                  d = RuntimeTensor<double>("D", std::vector<std::size_t>{ni, ni});
    d.zero();

    cg::Graph graph("paired_reader");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &t, a, b);
        cg::einsum("i,l <- i,j ; l,j", &d, t, t);
    }
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * ni * sizeof(double)));
    // The write loops count as one stream and the paired read as another.
    REQUIRE(pass->num_written() == 1);
    CHECK(pass->num_streamed() == 2);
    CHECK_FALSE(declined_because(*pass, "both operands of the contraction are backed"));
    CHECK(graph.verify().empty());

    graph.execute();
    CHECK(store.reads.size() == 3);
    auto const want_t = testing::reference_einsum("i,j <- i,k ; k,j", a, b);
    auto const want_d = testing::reference_einsum("i,l <- i,j ; l,j", want_t, want_t);
    check_close(d, want_d);
}

TEST_CASE("Reorder keeps a reader of a streamed-out tensor after the loops that write its storage", "[ComputeGraph][Pass][SlabStreaming]") {
    // The case above with Reorder between this pass and Materialization, the order the default
    // pipeline runs them in. Until Materialization adds the fill, the reader of T reads a tensor
    // no node writes in memory: only the block loops write T, and they write its storage. Reorder
    // used to see no edge between them and could run the reader first, so the fill that
    // Materialization then put before it read storage nothing had written yet.
    constexpr std::size_t ni = 4;
    constexpr std::size_t nk = 3;
    constexpr std::size_t nj = 5;
    WriteStore            store("T");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 7U);
    auto                  d = RuntimeTensor<double>("D", std::vector<std::size_t>{nj, nj});
    d.zero();

    cg::Graph graph("reordered_whole_reader");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &t, a, b);
        cg::einsum("j,l <- i,j ; i,l", &d, t, t);
    }
    auto slabs = std::make_shared<cg::passes::SlabStreaming>();
    slabs->set_slab_budget(static_cast<std::int64_t>(2 * ni * sizeof(double)));
    cg::PassManager manager;
    manager.add(slabs);
    manager.add(std::make_shared<cg::passes::Reorder>());
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);
    REQUIRE(slabs->num_written() == 1);

    // In the order the graph replays: every block loop, then the fill, then the reader.
    std::optional<std::size_t> fill;
    std::optional<std::size_t> reader;
    std::vector<std::size_t>   loops;
    for (std::size_t n = 0; n < graph.nodes().size(); ++n) {
        auto const &node = graph.nodes()[n];
        if (node.kind == cg::OpKind::Initialize) {
            fill = n;
        } else if (node.kind == cg::OpKind::Loop) {
            loops.push_back(n);
        } else if (node.kind == cg::OpKind::Einsum) {
            reader = n;
        }
    }
    REQUIRE(fill.has_value());
    REQUIRE(reader.has_value());
    REQUIRE(loops.size() == 2);
    for (std::size_t const loop : loops) {
        CHECK(loop < *fill);
    }
    CHECK(*fill < *reader);

    graph.execute();
    auto const want_t = testing::reference_einsum("i,j <- i,k ; k,j", a, b);
    auto const want_d = testing::reference_einsum("j,l <- i,j ; i,l", want_t, want_t);
    check_close(d, want_d);
}

TEST_CASE("A write-backed tensor computed in memory is stored after its last writer", "[ComputeGraph][Pass][SlabStreaming]") {
    // T = A B, then T += A B2: the second contraction adds, so the pass cannot produce T in
    // blocks. T is computed in memory, read from there, and stored once, after the last writer.
    // F = T E is a reader the pass would stream from a stored tensor; here it reads memory.
    constexpr std::size_t ni = 3;
    constexpr std::size_t nk = 2;
    constexpr std::size_t nj = 4;
    auto const            a  = filled("A", {ni, nk}, 3U);
    auto const            b  = filled("B", {nk, nj}, 7U);
    auto const            b2 = filled("B2", {nk, nj}, 13U);
    auto const            e  = filled("E", {nj, 2}, 9U);

    auto const want = testing::reference_einsum("i,j <- i,k ; k,j", 1.0, testing::reference_einsum("i,j <- i,k ; k,j", a, b), 1.0, a, b2);

    auto const capture = [&](cg::Graph &graph, WriteStore &store, RuntimeTensor<double> &d, RuntimeTensor<double> &f) {
        auto &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
        graph.annotate_backing(t, store.backing());
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &t, a, b);
        cg::einsum("i,j <- i,k ; k,j", 1.0, &t, 1.0, a, b2);
        cg::einsum("i,l <- i,j ; l,j", &d, t, t);
        cg::einsum("i,m <- i,j ; j,m", &f, t, e);
    };
    auto const want_d = testing::reference_einsum("i,l <- i,j ; l,j", want, want);
    auto const want_f = testing::reference_einsum("i,m <- i,j ; j,m", want, e);

    SECTION("under a budget the producers do not fit") {
        WriteStore store("T");
        auto       d = RuntimeTensor<double>("D", std::vector<std::size_t>{ni, ni});
        d.zero();
        auto f = RuntimeTensor<double>("F", std::vector<std::size_t>{ni, 2});
        f.zero();
        cg::Graph graph("accumulate");
        capture(graph, store, d, f);
        auto const pass = stream(graph, static_cast<std::int64_t>(ni * sizeof(double)));
        CHECK(pass->num_streamed() == 0);
        CHECK(declined_because(*pass, "adds into the write-backed tensor"));
        CHECK(declined_because(*pass, "another operation writes the write-backed tensor in memory"));
        CHECK(declined_because(*pass, "the tensor is produced in memory, so its readers read it there"));
        graph.execute();
        CHECK(store.reads.empty());
        CHECK(store.writes == std::vector<Ranges>{Ranges{{0, ni}, {0, nj}}});
        check_close(store.stored(), want);
        check_close(d, want_d);
        check_close(f, want_f);
    }
    SECTION("with the pass off") {
        WriteStore store("T");
        auto       d = RuntimeTensor<double>("D", std::vector<std::size_t>{ni, ni});
        d.zero();
        auto f = RuntimeTensor<double>("F", std::vector<std::size_t>{ni, 2});
        f.zero();
        cg::Graph graph("pass_off");
        capture(graph, store, d, f);
        auto const pass = stream(graph, 0);
        CHECK(pass->num_streamed() == 0);
        // The same run again from executors rebuilt off the transfers' descriptors alone.
        if (GENERATE(false, true)) {
            REQUIRE(rebuild_transfers(graph) > 0);
        }
        graph.execute();
        CHECK(store.writes.size() == 1);
        check_close(store.stored(), want);
        check_close(d, want_d);
        check_close(f, want_f);
    }
}

TEST_CASE("SlabStreaming writes slabs out of row-major buffers in the storage's own order", "[ComputeGraph][Pass][SlabStreaming]") {
    bool const previous = config::get(option::RowMajor);
    config::set(option::RowMajor, true);
    struct Restore {
        bool previous;
        ~Restore() { config::set(option::RowMajor, previous); }
    } const restore{previous};

    constexpr std::size_t ni = 3;
    constexpr std::size_t nk = 4;
    constexpr std::size_t nj = 5;
    WriteStore            store("T");
    auto const            a = filled("A", {ni, nk}, 3U);
    auto const            b = filled("B", {nk, nj}, 11U);

    cg::Graph graph("row_major_write");
    auto     &t = graph.declare_runtime_tensor<double>("T", {ni, nj});
    graph.annotate_backing(t, store.backing());
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &t, a, b);
    }
    auto const pass = stream(graph, static_cast<std::int64_t>(2 * ni * sizeof(double)));
    REQUIRE(pass->num_written() == 1);
    graph.execute();

    auto const want = testing::reference_einsum("i,j <- i,k ; k,j", a, b);
    // The storage is column-major whatever the tensors are: element (i, j) at i + j * ni.
    einsums::detail::TensorImpl<double> const stored(store.storage.data(), std::vector<std::size_t>{ni, nj}, false);
    einsums::testing::require_tensors_close(stored, want);
}

TEST_CASE("verify refuses a write backing nothing writes", "[ComputeGraph][Pass][SlabStreaming]") {
    WriteStore store("T");
    cg::Graph  graph("unwritten");
    auto      &t = graph.declare_runtime_tensor<double>("T", {2, 3});
    graph.annotate_backing(t, store.backing());
    auto const problems = graph.verify();
    REQUIRE(problems.size() == 1);
    CHECK_THAT(problems[0],
               Catch::Matchers::ContainsSubstring("has a write backing") && Catch::Matchers::ContainsSubstring("no node writes it"));

    // Written, through either route, the declaration holds.
    auto const a = filled("A", {2, 2}, 3U);
    auto const b = filled("B", {2, 3}, 7U);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,k ; k,j", &t, a, b);
    }
    CHECK(graph.verify().empty());
    stream(graph, static_cast<std::int64_t>(2 * sizeof(double)));
    CHECK(graph.verify().empty());
}
