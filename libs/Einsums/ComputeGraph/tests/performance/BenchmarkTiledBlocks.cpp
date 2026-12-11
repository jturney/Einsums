//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file BenchmarkTiledBlocks.cpp
/// @brief How a symmetry-tiled contraction is best lowered: one node per tile pair, one GEMM per
///        block of tile pairs, or densified.
///
/// The tensors are a D2h CCSD problem the size of benzene in cc-pVDZ: 21 occupied and 93 virtual
/// orbitals split over the eight irreps, every symmetry-allowed tile stored, so a rank-4 tensor
/// has 512 tiles and each contraction 4096 tile pairs in eight blocks. Each case lowers the same
/// program each way and replays the lowerings in turn, rep by rep, so a fanless machine's
/// throttling falls on all of them alike; it reports each lowering's median and its paired ratio to
/// the per-tile replay of the same rep, beside the cost model's estimates, which is what the
/// estimates are checked against.
///
/// The thread count is the environment's: run once with ``OMP_NUM_THREADS=1
/// VECLIB_MAXIMUM_THREADS=1`` and once with them at the performance-core count.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/Performance.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include <Einsums/Testing.hpp>

#if defined(_OPENMP)
#    include <omp.h>
#endif

using namespace einsums;
using namespace einsums::performance;
namespace cg = einsums::compute_graph;

namespace {

std::vector<int> occupied() {
    return {3, 2, 2, 3, 2, 3, 3, 3};
}

std::vector<int> virtuals() {
    return {16, 10, 10, 13, 9, 12, 12, 11};
}

int threads() {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/// A rank-4 tensor over @p spaces ('o' or 'v') holding every tile allowed in D2h, whose irreps
/// multiply as the XOR of their labels, filled with small values so repeated replays stay finite.
TiledRuntimeTensor<double> symmetric4(std::string const &name, std::string_view spaces, double salt) {
    std::vector<std::vector<int>> grid;
    for (char const s : spaces) {
        grid.push_back(s == 'o' ? occupied() : virtuals());
    }
    unsigned const             n = 8;
    TiledRuntimeTensor<double> t(name, grid);
    for (unsigned a = 0; a < n; ++a) {
        for (unsigned b = 0; b < n; ++b) {
            for (unsigned c = 0; c < n; ++c) {
                auto &tile = t.tile({static_cast<int>(a), static_cast<int>(b), static_cast<int>(c), static_cast<int>(a ^ b ^ c)});
                tile.materialize();
                for (size_t i = 0; i < tile.size(); ++i) {
                    tile.data()[i] = 0.01 * std::sin(salt + 0.3 * a + 0.2 * b + 0.1 * c + 0.001 * static_cast<double>(i));
                }
            }
        }
    }
    return t;
}

struct Lowering {
    char const         *name;
    cg::passes::Densify densify;
};

constexpr std::array<Lowering, 4> kLowerings{
    Lowering{.name = "per tile", .densify = cg::passes::Densify::Never}, Lowering{.name = "blocks", .densify = cg::passes::Densify::Blocks},
    Lowering{.name = "densified", .densify = cg::passes::Densify::Always}, Lowering{.name = "auto", .densify = cg::passes::Densify::Auto}};

/// The default pipeline with its TiledExpansion lowering as @p densify says, and no node budget.
std::shared_ptr<cg::passes::TiledExpansion> apply_lowering(cg::Graph &graph, cg::passes::Densify densify) {
    auto const                                  defaults = cg::PassManager::create_default();
    cg::PassManager                             manager;
    std::shared_ptr<cg::passes::TiledExpansion> expansion;
    for (auto const &pass : defaults.passes()) {
        if (pass->name() == "TiledExpansion") {
            expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, densify, cg::passes::FuseTiles::Auto);
            manager.add(expansion);
        } else {
            manager.add(pass);
        }
    }
    graph.apply(manager);
    return expansion;
}

/// The cost model's three estimates for every contraction the pass expanded, summed, and how many
/// blocks it grouped and contractions it densified.
void print_estimates(char const *bench, char const *label, cg::passes::TiledExpansion const &expansion) {
    double      tiles = 0.0, blocks = 0.0, dense = 0.0;
    std::size_t grouped = 0, all = 0;
    for (auto const &r : expansion.block_reports()) {
        tiles += r.tiles_us;
        blocks += r.blocks_us;
        dense += r.dense_us;
        grouped += r.grouped;
        all += r.blocks;
    }
    fmt::println("  [{} {}] estimates: {:.0f} us per tile, {:.0f} us as blocks, {:.0f} us densified; {} of {} blocks grouped, {} "
                 "densified",
                 bench, label, tiles, blocks, dense, grouped, all, expansion.num_densified());
}

double median(std::vector<double> v) {
    std::ranges::sort(v);
    std::size_t const n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// One program lowered each way: capture it into a fresh graph with @p capture, which builds the
/// graph's own output tensors, lower it, warm it up, then replay the lowerings in turn @p reps
/// times and report.
template <typename Capture>
void run_interleaved(char const *bench, Capture &&capture, int reps) {
    struct Lowered {
        std::unique_ptr<cg::Graph> graph;
        std::shared_ptr<void>      outputs; // the tensors the graph writes, kept alive with it
        std::vector<double>        times;
    };
    std::vector<Lowered> lowered;
    for (auto const &l : kLowerings) {
        Lowered entry;
        entry.graph          = std::make_unique<cg::Graph>(fmt::format("{} {}", bench, l.name));
        entry.outputs        = capture(*entry.graph);
        auto const expansion = apply_lowering(*entry.graph, l.densify);
        print_estimates(bench, l.name, *expansion);
        if (l.densify == cg::passes::Densify::Auto) {
            for (auto const &line : expansion->explain()) {
                if (line.find("densif") != std::string::npos) {
                    fmt::println("    {}", line);
                }
            }
        }
        entry.graph->execute(); // warm-up: first-replay validation and allocation
        lowered.push_back(std::move(entry));
    }
    for (int rep = 0; rep < reps; ++rep) {
        for (auto &entry : lowered) {
            auto const t0 = std::chrono::steady_clock::now();
            entry.graph->execute();
            auto const t1 = std::chrono::steady_clock::now();
            entry.times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    auto const &base = lowered.front().times;
    for (std::size_t i = 0; i < lowered.size(); ++i) {
        auto const         &times = lowered[i].times;
        std::vector<double> ratio;
        std::size_t         faster = 0;
        for (std::size_t r = 0; r < times.size(); ++r) {
            ratio.push_back(base[r] / times[r]);
            faster += times[r] < base[r] ? 1 : 0;
        }
        double const mean = std::accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(times.size());
        double       sq   = 0.0;
        for (double const t : times) {
            sq += (t - mean) * (t - mean);
        }
        TimingStats const stats{.avg    = mean,
                                .min    = *std::ranges::min_element(times),
                                .max    = *std::ranges::max_element(times),
                                .stddev = std::sqrt(sq / static_cast<double>(times.size() - 1)),
                                .warmup = 0.0,
                                .reps   = static_cast<int>(times.size())};
        fmt::println(
            "  [{}] {:>9}: median {:10.1f} us, min {:10.1f}, max {:10.1f}; per tile / this, paired median {:6.2f}x, faster in {}/{} "
            "reps; {} nodes, {} threads",
            bench, kLowerings[i].name, median(times), stats.min, stats.max, median(ratio), faster, times.size(),
            lowered[i].graph->num_nodes(), threads());
        publish_benchmark_result(fmt::format("TiledBlocks {} {} t{}", bench, kLowerings[i].name, threads()).c_str(), "t_replay",
                                 static_cast<int>(lowered[i].graph->num_nodes()), stats);
    }
}

} // namespace

// The particle-particle ladder, R += 0.5 T2 V_vvvv: 4096 tile pairs in eight blocks of up to
// 9.9 MB, 1.03 GFLOP blocked and 66 GFLOP densified.
EINSUMS_TEST_CASE("Bench TiledBlocks: D2h ladder", "[ComputeGraph][Tiled][benchmark]") {
    auto const T2 = symmetric4("T2", "oovv", 1.0);
    auto const V  = symmetric4("V", "vvvv", 2.0);
    run_interleaved(
        "ladder",
        [&](cg::Graph &graph) {
            auto                   R = std::make_shared<TiledRuntimeTensor<double>>(symmetric4("R", "oovv", 3.0));
            cg::CaptureGuard const guard(graph);
            cg::einsum("ijab <- ijef ; abef", 1.0, R.get(), 0.5, T2, V);
            return std::shared_ptr<void>(R);
        },
        7);
}

// One CC-like iteration, every term over the symmetry-blocked tensors held in memory: the W
// intermediate, the ladder, W contracted with T2, the ring, and the amplitude update.
EINSUMS_TEST_CASE("Bench TiledBlocks: D2h CC-like iteration", "[ComputeGraph][Tiled][benchmark]") {
    auto const Voooo = symmetric4("V_oooo", "oooo", 1.0);
    auto const Voovv = symmetric4("V_oovv", "oovv", 2.0);
    auto const Vovov = symmetric4("V_ovov", "ovov", 3.0);
    auto const Vvvvv = symmetric4("V_vvvv", "vvvv", 4.0);
    run_interleaved(
        "iteration",
        [&](cg::Graph &graph) {
            struct Outputs {
                TiledRuntimeTensor<double> T2 = symmetric4("T2", "oovv", 5.0);
                TiledRuntimeTensor<double> W  = symmetric4("W", "oooo", 0.0);
                TiledRuntimeTensor<double> R  = symmetric4("R", "oovv", 0.0);
            };
            auto                   out = std::make_shared<Outputs>();
            cg::CaptureGuard const guard(graph);
            cg::permute("klij <- klij", 0.0, &out->W, 1.0, Voooo);
            cg::einsum("klij <- klef ; ijef", 1.0, &out->W, 0.5, Voovv, out->T2);
            cg::permute("ijab <- ijab", 0.0, &out->R, 1.0, Voovv);
            cg::einsum("ijab <- ijef ; abef", 1.0, &out->R, 0.5, out->T2, Vvvvv);
            cg::einsum("ijab <- klij ; klab", 1.0, &out->R, 0.5, out->W, out->T2);
            cg::einsum("ijab <- ikac ; kbjc", 1.0, &out->R, -1.0, out->T2, Vovov);
            cg::permute("ijab <- ijab", 1.0, &out->T2, 0.1, out->R);
            return std::shared_ptr<void>(out);
        },
        7);
}

// What one tile pair costs as a graph node when its GEMM is nothing: 4096 pairs of 1 x 1 x 1
// tiles, run one node each. The replay time per pair is the figure the cost model's per-call
// price stands for.
EINSUMS_TEST_CASE("Bench TiledBlocks: cost of a tile pair node", "[ComputeGraph][Tiled][benchmark]") {
    std::vector<int> const              ones(16, 1);
    std::vector<std::vector<int>> const grid{ones, ones};
    auto const                          make = [&](std::string const &name, double salt) {
        TiledRuntimeTensor<double> t(name, grid);
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                auto &tile = t.tile({r, c});
                tile.materialize();
                tile.data()[0] = 0.01 * std::sin(salt + r + 0.1 * c);
            }
        }
        return t;
    };
    auto const A = make("A", 1.0);
    auto const B = make("B", 2.0);
    auto       C = make("C", 3.0);
    cg::Graph  graph("pair_nodes");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 1.0, &C, 1.0, A, B);
    }
    // Only the expansion: the default pipeline batches the pairs' GEMMs into a few nodes, which is
    // a different question.
    auto expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Never, cg::passes::FuseTiles::Never);
    cg::PassManager manager;
    manager.add(expansion);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);
    fmt::println("  [pair node] passes: {}", fmt::join(expansion->explain(), " | "));
    auto const t     = time_us("pairs", [&] { graph.execute(); }, 50);
    auto const model = cg::CostModel::detect_default();
    fmt::println("  [pair node] {} nodes: {:.1f} us avg, min {:.1f} -> {:.3f} us per pair (min {:.3f}); the cost model charges {:.3f} us a "
                 "call, {} threads",
                 graph.num_nodes(), t.avg, t.min, t.avg / 4096.0, t.min / 4096.0, model.cpu.kernel_launch_overhead_us, threads());
    publish_benchmark_result(fmt::format("TiledBlocks pair node t{}", threads()).c_str(), "t_replay", 4096, t);
}
