//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file BackingTiled.cpp
/// @brief A tiled tensor whose tiles live in an .etn file: read and update backings, each tile
///        filled from or written to its own entry.

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Operations.hpp>
#include <Einsums/ComputeGraph/Optimizer.hpp>
#include <Einsums/ComputeGraph/Passes/FreeInsertion.hpp>
#include <Einsums/ComputeGraph/Passes/Materialization.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorIO/Backing.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
using tensor_io::TensorFile;

namespace {

struct TempFile {
    std::string path;
    explicit TempFile(std::string const &name)
        : path((std::filesystem::temp_directory_path() / ("einsums_backing_tiled_" + name)).string()) {
        std::remove(path.c_str());
    }
    ~TempFile() { std::remove(path.c_str()); }
    TempFile(TempFile const &)            = delete;
    TempFile &operator=(TempFile const &) = delete;
    TempFile(TempFile &&)                 = delete;
    TempFile &operator=(TempFile &&)      = delete;
};

using Grid   = std::vector<std::vector<int>>;
using Coords = std::vector<std::vector<int>>;

// Two irreps on each axis, of two and one functions: the block structure a symmetry-adapted
// basis gives a matrix.
Grid const grid{{2, 1}, {2, 1}};

/// A tiled tensor storing @p stored, each tile filled with values that depend on the tile and on
/// @p salt, so tiles read into the wrong place or from the wrong replay do not match.
TiledRuntimeTensor<double> filled(std::string const &name, Coords const &stored, double salt) {
    TiledRuntimeTensor<double> t(name, grid);
    for (auto const &coords : stored) {
        auto &tile = t.tile(coords);
        tile.materialize();
        double const seed = salt + 3.0 * coords[0] + coords[1];
        for (size_t i = 0; i < tile.size(); ++i) {
            tile.data()[i] = std::sin(seed + 0.25 * static_cast<double>(i));
        }
    }
    return t;
}

/// The dense 3 x 3 picture of a tiled tensor, absent tiles zero.
Tensor<double, 2> dense(TiledRuntimeTensor<double> const &t) {
    auto        out = create_zero_tensor<double>("dense", 3, 3);
    auto const &off = t.tile_offsets();
    for (auto const &[coords, tile] : t.tiles()) {
        if (!tile.is_materialized()) {
            continue;
        }
        for (size_t r = 0; r < tile.dim(0); ++r) {
            for (size_t c = 0; c < tile.dim(1); ++c) {
                out(off[0][coords[0]] + r, off[1][coords[1]] + c) = tile(std::vector<size_t>{r, c});
            }
        }
    }
    return out;
}

/// The tiled tensor @p name as the file at @p path holds it.
TiledRuntimeTensor<double> stored(std::string const &path, std::string const &name) {
    TensorFile                 file(path, TensorFile::Mode::Read);
    TiledRuntimeTensor<double> out(name, Grid{{1}});
    file.read(name, out);
    return out;
}

Coords sorted(Coords coords) {
    std::ranges::sort(coords);
    return coords;
}

Coords tiles_held(TiledRuntimeTensor<double> const &t) {
    Coords out;
    for (auto const &[coords, tile] : t.tiles()) {
        out.push_back(coords);
    }
    return sorted(std::move(out));
}

bool any_tile_allocated(TiledRuntimeTensor<double> const &t) {
    return std::ranges::any_of(t.tiles(), [](auto const &kv) { return kv.second.is_materialized(); });
}

std::size_t nodes_of_kind(cg::Graph const &g, cg::OpKind kind) {
    return static_cast<std::size_t>(std::ranges::count_if(g.nodes(), [kind](cg::Node const &n) { return n.kind == kind; }));
}

} // namespace

TEST_CASE("A read-backed tiled tensor reads each tile from its entry at every replay", "[TensorIO][Backing][Tiled]") {
    TempFile const tmp("read.etn");
    Coords const   a_tiles{{0, 0}, {1, 0}, {1, 1}};
    Coords const   b_tiles{{0, 0}, {0, 1}, {1, 1}};
    auto const     a0 = filled("A", a_tiles, 1.0);
    auto const     b0 = filled("B", b_tiles, 2.0);
    {
        TensorFile file(tmp.path, TensorFile::Mode::Write);
        file.write("A", a0);
        file.write("B", b0);
    }

    cg::Graph                  graph("read_backed_tiled");
    TiledRuntimeTensor<double> A("A", grid);
    TiledRuntimeTensor<double> B("B", grid);
    TiledRuntimeTensor<double> C("C", grid);
    // A tile the file does not store is zero, so one the tensor declared is dropped.
    A.add_tile({0, 1});
    graph.annotate_backing(A, tensor_io::etn_backing(tmp.path, "A"));
    graph.annotate_backing(B, tensor_io::etn_backing(tmp.path, "B"));
    CHECK(tiles_held(A) == sorted(a_tiles));
    CHECK_FALSE(any_tile_allocated(A));
    CHECK(graph.tensor_backing(A)->tile_sizes == grid);

    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    auto manager = cg::PassManager::create_default();
    graph.apply(manager);
    // These tiles are small enough that the default pipeline densifies an unbacked contraction;
    // a backed one stays one node per tile pair, so a tile is read only by the nodes that need it.
    CHECK(nodes_of_kind(graph, cg::OpKind::TileGather) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) > 1);

    // Each tile is allocated and filled just before its first reader. These tiles are far under
    // FreeInsertion's size floor, so they stay held after their last reader, as any small tensor.
    CHECK(nodes_of_kind(graph, cg::OpKind::Initialize) == 6);
    graph.execute();
    testing::require_tensors_close(dense(C), testing::reference_einsum("ij <- ik ; kj", dense(a0), dense(b0)));

    // A file rewritten between replays is read afresh.
    auto const a1 = filled("A", a_tiles, 5.0);
    {
        TensorFile file(tmp.path, TensorFile::Mode::ReadWrite);
        file.write("A", a1);
    }
    graph.execute();
    testing::require_tensors_close(dense(C), testing::reference_einsum("ij <- ik ; kj", dense(a1), dense(b0)));
}

TEST_CASE("An update-backed tiled tensor starts each replay from its tiles and leaves its next value there", "[TensorIO][Backing][Tiled]") {
    TempFile const tmp("update.etn");
    // A reaches T's absent tile [1,0], so the first replay makes it.
    auto const A  = filled("A", {{0, 0}, {1, 0}, {1, 1}}, 1.0);
    auto const t0 = filled("T", {{0, 0}, {1, 1}}, 2.0);
    {
        TensorFile file(tmp.path, TensorFile::Mode::Write);
        file.write("T", t0);
    }

    cg::Graph                  graph("update_backed_tiled");
    TiledRuntimeTensor<double> T("T", grid);
    TiledRuntimeTensor<double> R("R", grid);
    graph.annotate_backing(T, tensor_io::etn_backing(tmp.path, "T", false, {}, true));
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &R, A, T);    // reads the value the replay started from
        cg::permute("ij <- ij", 0.0, &T, 0.5, R); // writes the next one
    }
    auto manager = cg::PassManager::create_default();
    graph.apply(manager);

    auto expected = testing::reference_of(dense(t0));
    for (int replay = 0; replay < 3; ++replay) {
        graph.execute();
        auto const product = testing::reference_einsum("ij <- ik ; kj", dense(A), expected);
        expected           = testing::reference_permute("ij <- ij", 0.0, product, 0.5, product);

        auto const now = stored(tmp.path, "T");
        CHECK(tiles_held(now) == Coords{{0, 0}, {1, 0}, {1, 1}});
        testing::require_tensors_close(dense(now), expected);
        // Every scratch entry became its tile: nothing is left beside the tensor.
        TensorFile const file(tmp.path, TensorFile::Mode::Read);
        CHECK(file.tensor_names() == std::vector<std::string>{"T"});
        for (auto const &coords : tiles_held(now)) {
            CHECK_FALSE(file.contains(fmt::format("T[{}].next", fmt::join(coords, ","))));
        }
    }
}

TEST_CASE("A node that uses a backed tiled tensor whole is refused at execute", "[TensorIO][Backing][Tiled]") {
    TempFile const tmp("whole.etn");
    {
        TensorFile file(tmp.path, TensorFile::Mode::Write);
        file.write("A", filled("A", {{0, 0}}, 1.0));
    }
    cg::Graph                  graph("whole");
    TiledRuntimeTensor<double> A("A", grid);
    TiledRuntimeTensor<double> C("C", grid);
    auto const                 B = filled("B", {{0, 0}}, 2.0);
    graph.annotate_backing(A, tensor_io::etn_backing(tmp.path, "A"));
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    SECTION("with no passes run") {
        CHECK_THROWS_WITH(graph.execute(), Catch::Matchers::ContainsSubstring("uses tiled tensor 'A' whole"));
    }
    SECTION("when tiled expansion declined it") {
        // A tiled element transform has no tile form, so it stays whole over C, and the einsum
        // writing C cannot expand either without leaving that reader with no writer.
        {
            cg::CaptureGuard const guard(graph);
            cg::element_transform(&C, [](double x) { return x * x; });
        }
        auto            expansion = std::make_shared<cg::passes::TiledExpansion>();
        cg::PassManager manager;
        manager.add(expansion);
        graph.apply(manager);
        CHECK(expansion->num_expanded() == 0);
        CHECK_THROWS_WITH(graph.execute(), Catch::Matchers::ContainsSubstring("tiled expansion declined this node"));
    }
}

// Large coupled-cluster runs must not fail, so the node budget, which leaves an over-large tiled
// node whole, cannot apply to a backed tiled tensor, whose nodes cannot run whole. Nor to any node
// linked to one: R = A B followed by E = R D declined for its size would strand R and leave the
// node reading A whole.
TEST_CASE("The node budget does not apply to nodes linked to a backed tiled tensor", "[TensorIO][Backing][Tiled]") {
    TempFile const tmp("budget.etn");
    Coords const   all{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    auto const     a = filled("A", all, 1.0);
    {
        TensorFile file(tmp.path, TensorFile::Mode::Write);
        file.write("A", a);
    }
    auto const B = filled("B", all, 2.0);
    auto const D = filled("D", all, 3.0);

    auto const run = [&](bool backed) {
        cg::Graph                  graph("budget");
        TiledRuntimeTensor<double> A = backed ? TiledRuntimeTensor<double>("A", grid) : filled("A", all, 1.0);
        TiledRuntimeTensor<double> R("R", grid);
        TiledRuntimeTensor<double> E("E", grid);
        if (backed) {
            graph.annotate_backing(A, tensor_io::etn_backing(tmp.path, "A"));
        }
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", &R, A, B);
            cg::einsum("ij <- ik ; kj", &E, R, D);
        }
        // Each contraction has eight tile pairs, far over a budget of one.
        auto expansion =
            std::make_shared<cg::passes::TiledExpansion>(/*max_nodes=*/1, -1.0, cg::passes::Densify::Never, cg::passes::FuseTiles::Never);
        cg::PassManager manager;
        manager.add(expansion);
        manager.add(std::make_shared<cg::passes::Materialization>());
        graph.apply(manager);
        if (backed) {
            CHECK(expansion->num_expanded() == 2);
            CHECK(expansion->num_declined() == 0);
        } else {
            CHECK(expansion->num_expanded() == 0);
        }
        graph.execute();
        auto const product = testing::reference_einsum("ij <- ik ; kj", dense(a), dense(B));
        testing::require_tensors_close(dense(E), testing::reference_einsum("ij <- ik ; kj", product, dense(D)));
    };
    SECTION("backed, both contractions expand") {
        run(true);
    }
    SECTION("held in memory, both stay whole") {
        run(false);
    }
}

TEST_CASE("annotate_backing refuses a tiled tensor or storage it could not pair", "[TensorIO][Backing][Tiled]") {
    TempFile const tmp("refusals.etn");
    {
        TensorFile file(tmp.path, TensorFile::Mode::Write);
        file.write("T", filled("T", {{0, 0}}, 1.0));
        RuntimeTensor<double> d("D", std::vector<size_t>{3, 3});
        d.zero();
        file.write("D", d);
    }
    cg::Graph  graph("refusals");
    auto const refused = [&](auto &tensor, cg::TensorBacking backing, std::string const &why) {
        CHECK_THROWS_WITH(graph.annotate_backing(tensor, std::move(backing)), Catch::Matchers::ContainsSubstring(why));
    };

    SECTION("a dense tensor and tiled storage") {
        refused(graph.declare_runtime_tensor<double>("T", {3, 3}), tensor_io::etn_backing(tmp.path, "T"),
                "the storage holds a tiled tensor, and this tensor is dense");
    }
    SECTION("a tiled tensor and dense storage") {
        TiledRuntimeTensor<double> t("D", grid);
        refused(t, tensor_io::etn_backing(tmp.path, "D"), "the storage holds a dense tensor, and this tensor is tiled");
    }
    SECTION("another tile grid") {
        TiledRuntimeTensor<double> t("T", Grid{{1, 2}, {2, 1}});
        refused(t, tensor_io::etn_backing(tmp.path, "T"), "the tensor's tiles are [1,2] x [2,1] and the storage's are [2,1] x [2,1]");
    }
    SECTION("a tile the caller already holds") {
        auto t = filled("T", {{1, 1}}, 3.0);
        refused(t, tensor_io::etn_backing(tmp.path, "T"), "its tile [1,1] is already allocated");
        CHECK(t.has_tile({1, 1}));
    }
    SECTION("a write backing") {
        TiledRuntimeTensor<double> t("T", grid);
        refused(t, tensor_io::etn_backing(tmp.path, "T", true), "a tiled tensor takes a read or an update backing");
    }
    SECTION("a dense write backing of a tiled entry") {
        refused(graph.declare_runtime_tensor<double>("T", {3, 3}), tensor_io::etn_backing(tmp.path, "T", true),
                "already holds a tiled tensor");
    }
}

namespace {

/// One symmetry group's shape: how many occupied and virtual functions each irrep has. The irreps
/// of D2h and its subgroups multiply as the XOR of their labels, so a tile of a totally symmetric
/// tensor is nonzero only when its coordinates XOR to zero.
struct Irreps {
    std::vector<int> occ;
    std::vector<int> vir;
};

/// A rank-4 tensor over @p spaces ('o' or 'v'), declaring every symmetry-allowed tile, filled when
/// @p fill says so.
TiledRuntimeTensor<double> symmetric(Irreps const &irreps, std::string const &name, std::string_view spaces, double salt, bool fill) {
    Grid g;
    for (char s : spaces) {
        g.push_back(s == 'o' ? irreps.occ : irreps.vir);
    }
    int const                  n = static_cast<int>(irreps.occ.size());
    TiledRuntimeTensor<double> t(name, g);
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            for (int c = 0; c < n; ++c) {
                auto &tile = t.tile(std::vector<int>{a, b, c, a ^ b ^ c});
                if (!fill) {
                    continue;
                }
                tile.materialize();
                double const seed = salt + 0.37 * a + 0.11 * b + 0.05 * c;
                for (size_t i = 0; i < tile.size(); ++i) {
                    tile.data()[i] = 0.1 * std::sin(seed + 0.25 * static_cast<double>(i));
                }
            }
        }
    }
    return t;
}

/// The bytes of the largest block's three matrices among the iteration's contractions, from the
/// irreps alone: in an abelian group a contraction's block for pair irrep h is the GEMM of the
/// index pairs whose irreps multiply to h, rows by contracted keys, columns by contracted keys,
/// rows by columns.
std::uint64_t largest_block_matrices(Irreps const &irreps) {
    auto const pairs = [](std::vector<int> const &x, std::vector<int> const &y) {
        std::vector<std::uint64_t> out(x.size(), 0);
        for (std::size_t h = 0; h < x.size(); ++h) {
            for (std::size_t p = 0; p < x.size(); ++p) {
                out[h] += static_cast<std::uint64_t>(x[p] * y[p ^ h]);
            }
        }
        return out;
    };
    auto const    oo = pairs(irreps.occ, irreps.occ), vv = pairs(irreps.vir, irreps.vir), ov = pairs(irreps.occ, irreps.vir);
    std::uint64_t most = 0;
    for (std::size_t h = 0; h < oo.size(); ++h) {
        auto const gemm = [](std::uint64_t m, std::uint64_t n, std::uint64_t k) { return m * k + n * k + m * n; };
        for (std::uint64_t const elements : {gemm(oo[h], oo[h], vv[h]),    // klij <- klef ; ijef
                                             gemm(oo[h], vv[h], vv[h]),    // ijab <- ijef ; abef
                                             gemm(oo[h], vv[h], oo[h]),    // ijab <- klij ; klab
                                             gemm(ov[h], ov[h], ov[h])}) { // ijab <- ikac ; kbjc
            most = std::max(most, elements * sizeof(double));
        }
    }
    return most;
}

std::uint64_t tile_bytes(TiledRuntimeTensor<double> const &t) {
    std::uint64_t bytes = 0;
    for (auto const &[co, tile] : t.tiles()) {
        bytes += tile.size() * sizeof(double);
    }
    return bytes;
}

/// The dense picture of a rank-4 tiled tensor, absent tiles zero.
Tensor<double, 4> dense4(TiledRuntimeTensor<double> const &t) {
    auto        out = create_zero_tensor<double>("dense", t.dim(0), t.dim(1), t.dim(2), t.dim(3));
    auto const &off = t.tile_offsets();
    for (auto const &[co, tile] : t.tiles()) {
        if (!tile.is_materialized()) {
            continue;
        }
        for (size_t p = 0; p < tile.dim(0); ++p) {
            for (size_t q = 0; q < tile.dim(1); ++q) {
                for (size_t r = 0; r < tile.dim(2); ++r) {
                    for (size_t s = 0; s < tile.dim(3); ++s) {
                        out(off[0][co[0]] + p, off[1][co[1]] + q, off[2][co[2]] + r, off[3][co[3]] + s) =
                            tile(std::vector<size_t>{p, q, r, s});
                    }
                }
            }
        }
    }
    return out;
}

/// The most bytes of tensors whose names start with @p prefix that the graph's schedule holds at
/// once, walking its Materialize and Free nodes in the order the sequential executor runs them.
std::uint64_t scheduled_peak(cg::Graph const &graph, std::string_view prefix) {
    std::int64_t live = 0;
    std::int64_t peak = 0;
    for (auto const &n : graph.nodes()) {
        if (n.kind != cg::OpKind::Materialize && n.kind != cg::OpKind::Free) {
            continue;
        }
        auto const *desc = n.op_data.get_if<cg::AllocDescriptor>();
        auto const *h    = desc != nullptr ? graph.find_tensor(graph.buffer_of(desc->tensor_id)) : nullptr;
        if (h == nullptr || !h->name.starts_with(prefix)) {
            continue;
        }
        live += (n.kind == cg::OpKind::Materialize ? 1 : -1) * static_cast<std::int64_t>(h->total_bytes());
        peak = std::max(peak, live);
    }
    return static_cast<std::uint64_t>(peak);
}

/// One iteration of a CC-like doubles update over symmetry-blocked tensors: the integral blocks
/// are read-backed, the amplitudes update-backed, and W and R are the caller's intermediates. The
/// terms have the index shapes of CCD's: a W intermediate, the particle and hole ladders, a ring.
/// Each replay is checked against a reference, and what each replay read and held is checked
/// against the schedule: every tile read once, and the integrals held at most one block at a time.
/// @param densify Densify::Blocks replaces the default pipeline's TiledExpansion with one that
///        lowers every block of tile pairs to one GEMM; anything else keeps the default.
void cc_like_iteration(Irreps const &irreps, std::string const &tag, bool print, cg::passes::Densify densify = cg::passes::Densify::Auto) {
    bool const     blocks = densify == cg::passes::Densify::Blocks;
    TempFile const ints_file("cc_ints_" + tag + ".etn");
    TempFile const amps_file("cc_amps_" + tag + ".etn");
    auto const     v_oooo = symmetric(irreps, "V_oooo", "oooo", 1.0, true);
    auto const     v_oovv = symmetric(irreps, "V_oovv", "oovv", 2.0, true);
    auto const     v_ovov = symmetric(irreps, "V_ovov", "ovov", 3.0, true);
    auto const     v_vvvv = symmetric(irreps, "V_vvvv", "vvvv", 4.0, true);
    auto const     t2_0   = symmetric(irreps, "T2", "oovv", 5.0, true);
    {
        TensorFile ints(ints_file.path, TensorFile::Mode::Write);
        for (auto const *v : {&v_oooo, &v_oovv, &v_ovov, &v_vvvv}) {
            ints.write(v->name(), *v);
        }
        TensorFile amps(amps_file.path, TensorFile::Mode::Write);
        amps.write("T2", t2_0);
    }

    cg::Graph graph("cc_like");
    auto      Voooo = symmetric(irreps, "V_oooo", "oooo", 0.0, false);
    auto      Voovv = symmetric(irreps, "V_oovv", "oovv", 0.0, false);
    auto      Vovov = symmetric(irreps, "V_ovov", "ovov", 0.0, false);
    auto      Vvvvv = symmetric(irreps, "V_vvvv", "vvvv", 0.0, false);
    auto      T2    = symmetric(irreps, "T2", "oovv", 0.0, false);
    auto      W     = symmetric(irreps, "W", "oooo", 0.0, false);
    auto      R     = symmetric(irreps, "R", "oovv", 0.0, false);
    for (auto *v : {&Voooo, &Voovv, &Vovov, &Vvvvv}) {
        graph.annotate_backing(*v, tensor_io::etn_backing(ints_file.path, v->name()));
    }
    graph.annotate_backing(T2, tensor_io::etn_backing(amps_file.path, "T2", false, {}, true));
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("klij <- klij", 0.0, &W, 1.0, Voooo);
        cg::einsum("klij <- klef ; ijef", 1.0, &W, 0.5, Voovv, T2);
        cg::permute("ijab <- ijab", 0.0, &R, 1.0, Voovv);
        cg::einsum("ijab <- ijef ; abef", 1.0, &R, 0.5, T2, Vvvvv);
        cg::einsum("ijab <- klij ; klab", 1.0, &R, 0.5, W, T2);
        cg::einsum("ijab <- ikac ; kbjc", 1.0, &R, -1.0, T2, Vovov);
        cg::permute("ijab <- ijab", 1.0, &T2, 0.1, R);
    }

    std::uint64_t integral_bytes = 0;
    std::uint64_t largest_block  = 0;
    std::size_t   integral_tiles = 0;
    for (auto const *v : {&v_oooo, &v_oovv, &v_ovov, &v_vvvv}) {
        integral_bytes += tile_bytes(*v);
        largest_block = std::max(largest_block, tile_bytes(*v));
        integral_tiles += v->tiles().size();
    }
    std::uint64_t const t2_bytes      = tile_bytes(t2_0);
    std::uint64_t const scratch_bytes = tile_bytes(symmetric(irreps, "W", "oooo", 0.0, true)) + t2_bytes;

    // A budget that holds the intermediates, the amplitudes' current and next values, and one
    // integral block, and that the integrals held whole beside them would overrun. Lowered one GEMM
    // per block, a block's three matrices are held beside its tiles while it runs, so the budget
    // has room for the largest of them, and no more.
    std::uint64_t const matrices = blocks ? largest_block_matrices(irreps) : 0;
    std::uint64_t const budget   = scratch_bytes + 2 * t2_bytes + largest_block + matrices;
    // FreeInsertion's floor would keep these small tiles held; at benzene's sizes it is noise.
    cg::PassManager                             manager;
    std::shared_ptr<cg::passes::TiledExpansion> expansion;
    auto                                        defaults = cg::PassManager::create_default();
    for (auto const &pass : defaults.passes()) {
        if (pass->name() == "FreeInsertion") {
            manager.add(std::make_shared<cg::passes::FreeInsertion>(0));
        } else if (auto tiled = std::dynamic_pointer_cast<cg::passes::TiledExpansion>(pass)) {
            expansion = blocks ? std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, densify, cg::passes::FuseTiles::Auto) : tiled;
            manager.add(expansion);
        } else {
            manager.add(pass);
        }
    }
    REQUIRE(expansion != nullptr);
    REQUIRE(scratch_bytes + 2 * t2_bytes + integral_bytes > budget);
    manager.set_max_memory(fmt::format("{}b", budget));
    graph.apply(manager);

    std::uint64_t const integral_peak = scheduled_peak(graph, "V_");
    std::uint64_t const buffer_peak   = scheduled_peak(graph, "block_");
    CHECK(integral_peak <= largest_block);
    // One block's matrices at a time.
    CHECK(buffer_peak == matrices);

    // Every contraction's tile pairs form one complete block per irrep: the GEMMs a DPD code runs.
    std::size_t contractions = 0;
    for (auto const &report : expansion->block_reports()) {
        INFO(report.node);
        CHECK(report.blocks == irreps.occ.size());
        CHECK(report.complete == report.blocks);
        CHECK(report.grouped == blocks);
        ++contractions;
        if (print) {
            fmt::print("{}: '{}': {} pairs in {} blocks, est {:.1f} us blocked against {:.1f} us per tile\n", tag, report.node,
                       report.pairs, report.blocks, report.blocks_us, report.tiles_us);
        }
    }
    CHECK(contractions == 4);
    CHECK(expansion->num_blocks_grouped() == (blocks ? 4 * irreps.occ.size() : 0));

    auto expected_t2 = testing::reference_of(dense4(t2_0));
    for (int replay = 0; replay < 2; ++replay) {
        graph.execute();
        auto const   &run           = graph.last_run();
        std::uint64_t integral_read = 0;
        std::uint64_t max_reads     = 0;
        for (auto const &b : run.backings) {
            max_reads = std::max(max_reads, b.reads);
            if (b.tensor.starts_with("V_")) {
                integral_read += b.reads;
            }
        }
        // No tile is read twice in a replay, and every integral tile is read.
        CHECK(run.backings.size() == integral_tiles + T2.tiles().size());
        CHECK(max_reads == 1);
        CHECK(integral_read == integral_tiles);
        // W and R were allocated when expansion minted their tiles; the amplitudes are held twice,
        // the value the replay started from and the next one; the integrals come and go.
        CHECK(run.resident_bytes == scratch_bytes);
        CHECK(run.peak_bytes <= 2 * t2_bytes + integral_peak + buffer_peak);
        CHECK(run.peak_bytes + run.resident_bytes <= budget);
        if (print) {
            fmt::print("{}: {} integral tiles ({} bytes, largest block {}); {} nodes; replay {}: peak {} + resident {} of budget {}, "
                       "integrals held at most {} bytes, {} reads, at most {} per tile\n",
                       tag, integral_tiles, integral_bytes, largest_block, graph.nodes().size(), replay, run.peak_bytes, run.resident_bytes,
                       budget, integral_peak, integral_read, max_reads);
        }

        auto const t2_in = expected_t2;
        auto const w     = testing::reference_einsum("klij <- klef ; ijef", 1.0, dense4(v_oooo), 0.5, dense4(v_oovv), t2_in);
        auto       r     = testing::reference_einsum("ijab <- ijef ; abef", 1.0, dense4(v_oovv), 0.5, t2_in, dense4(v_vvvv));
        r                = testing::reference_einsum("ijab <- klij ; klab", 1.0, r, 0.5, w, t2_in);
        r                = testing::reference_einsum("ijab <- ikac ; kbjc", 1.0, r, -1.0, t2_in, dense4(v_ovov));
        expected_t2      = testing::reference_permute("ijab <- ijab", 1.0, t2_in, 0.1, r);

        TensorFile                 file(amps_file.path, TensorFile::Mode::Read);
        TiledRuntimeTensor<double> now("T2", Grid{{1}});
        file.read("T2", now);
        testing::require_tensors_close(dense4(now), expected_t2);
    }
}

} // namespace

TEST_CASE("A CC-like iteration over symmetry-blocked tiles reads each tile once and holds one integral block",
          "[TensorIO][Backing][Tiled]") {
    // C2v: four irreps, a sixteenth of D2h's tile pairs, so the suite stays quick.
    cc_like_iteration(Irreps{.occ = {2, 1, 1, 2}, .vir = {2, 1, 2, 1}}, "c2v", false);
}

// Each block of tile pairs gathered from backed tiles: every tile is still read once per replay,
// before the gather that lists it, and the amplitudes written back through the block scatters.
TEST_CASE("A CC-like iteration lowered one GEMM per block reads each tile once", "[TensorIO][Backing][Tiled]") {
    cc_like_iteration(Irreps{.occ = {2, 1, 1, 2}, .vir = {2, 1, 2, 1}}, "c2v_blocks", false, cg::passes::Densify::Blocks);
}

// The measurement the design called for, at D2h's eight irreps: some 25,600 nodes, about half a
// minute. Run it by its tag.
TEST_CASE("Tile residency and re-reads of a CC-like iteration in D2h", "[.][TensorIO][Backing][Tiled][residency]") {
    cc_like_iteration(Irreps{.occ = {2, 1, 1, 1, 1, 2, 1, 1}, .vir = {2, 2, 1, 1, 1, 2, 2, 1}}, "d2h", true);
}
