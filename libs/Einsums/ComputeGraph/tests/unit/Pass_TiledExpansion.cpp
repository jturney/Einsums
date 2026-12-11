//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Coverage: TiledExpansion lowers one opaque tiled-einsum node into per-tile
// DENSE nodes. The bar is that the expanded graph produces bit-for-bit what the
// unexpanded (opaque) path produces, including the semantics that are easy to get
// silently wrong: c_pf applied exactly once, structural zeros emitting nothing,
// and pre-existing output tiles that receive no contribution still being scaled.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
using einsums::testing::reference_einsum;
using einsums::testing::reference_permute;

/// Densification (small tiles lowered to gather + one dense einsum + scatter) is a
/// separate lowering with its own cases at the end of this file. Everything above
/// is testing the PER-TILE lowering -- node counts, screening, batching -- on tiles
/// deliberately too small to be worth dispatching, which is exactly what the
/// densify gate exists to catch. So these cases pin it off rather than fight it.
constexpr auto kPerTile = cg::passes::Densify::Never;
/// Likewise for the elementwise ops: these tiles are far too small for a dispatch
/// to pay for itself, so the fusion gate would collapse every scale, axpy and
/// divide group into one node. The per-tile cases below pin it off; the fusion
/// cases at the end of this file turn it back on.
constexpr auto kNoFuse = cg::passes::FuseTiles::Never;

namespace {

using Grid = std::vector<std::vector<int>>;

/// Build a 2-D tiled tensor over `grid`, populating only the listed tile coords.
TiledRuntimeTensor<double> make_tiled(std::string name, Grid const &grid, std::vector<std::vector<int>> const &coords) {
    TiledRuntimeTensor<double> t(std::move(name), grid);
    for (auto const &c : coords) {
        t.tile(c).materialize();
    }
    return t;
}

std::vector<std::vector<int>> full_coords(Grid const &grid) {
    std::vector<std::vector<int>> out;
    for (int i = 0; i < static_cast<int>(grid[0].size()); ++i) {
        for (int j = 0; j < static_cast<int>(grid[1].size()); ++j) {
            out.push_back({i, j});
        }
    }
    return out;
}

/// Fill every populated tile from a global (row, col) function.
template <typename F>
void fill(TiledRuntimeTensor<double> &T, F &&f) {
    auto const &off = T.tile_offsets();
    auto const &sz  = T.tile_sizes();
    for (int ti = 0; ti < static_cast<int>(sz[0].size()); ++ti) {
        for (int tj = 0; tj < static_cast<int>(sz[1].size()); ++tj) {
            if (!T.has_tile({ti, tj}))
                continue;
            auto &tile = T.tile({ti, tj});
            tile.materialize();
            for (int lr = 0; lr < sz[0][ti]; ++lr) {
                for (int lc = 0; lc < sz[1][tj]; ++lc) {
                    tile(std::vector<size_t>{static_cast<size_t>(lr), static_cast<size_t>(lc)}) = f(off[0][ti] + lr, off[1][tj] + lc);
                }
            }
        }
    }
}

/// Gather a dense R x C picture, absent tiles reading as zero.
std::vector<double> gather(TiledRuntimeTensor<double> const &T, size_t R, size_t C) {
    std::vector<double> M(R * C, 0.0);
    auto const         &off = T.tile_offsets();
    auto const         &sz  = T.tile_sizes();
    for (int ti = 0; ti < static_cast<int>(sz[0].size()); ++ti) {
        for (int tj = 0; tj < static_cast<int>(sz[1].size()); ++tj) {
            if (!T.has_tile({ti, tj}))
                continue;
            auto const &tile = T.tile({ti, tj});
            for (int lr = 0; lr < sz[0][ti]; ++lr) {
                for (int lc = 0; lc < sz[1][tj]; ++lc) {
                    M[(off[0][ti] + lr) * C + off[1][tj] + lc] =
                        tile(std::vector<size_t>{static_cast<size_t>(lr), static_cast<size_t>(lc)});
                }
            }
        }
    }
    return M;
}

/// Every tile coordinate of a grid, in a deterministic order (the unordered_map
/// behind tiles() must never drive anything two instances have to agree on).
std::vector<std::vector<int>> enumerate_coords(Grid const &grid) {
    std::vector<std::vector<int>> out{{}};
    for (auto const &axis : grid) {
        std::vector<std::vector<int>> next;
        for (auto const &prefix : out) {
            for (int t = 0; t < static_cast<int>(axis.size()); ++t) {
                auto c = prefix;
                c.push_back(t);
                next.push_back(std::move(c));
            }
        }
        out = std::move(next);
    }
    return out;
}

/// Build a tiled tensor of any rank, populating the listed coords.
TiledRuntimeTensor<double> make_ndim(std::string name, Grid const &grid, std::vector<std::vector<int>> const &coords) {
    TiledRuntimeTensor<double> t(std::move(name), grid);
    for (auto const &c : coords) {
        t.tile(c).materialize();
    }
    return t;
}

/// Fill deterministically from the tile coordinate and the element's offset, so
/// two independently built copies hold identical data.
void fill_det(TiledRuntimeTensor<double> &T, double salt) {
    for (auto const &coord : enumerate_coords(T.tile_sizes())) {
        if (!T.has_tile(coord)) {
            continue;
        }
        auto &tile = T.tile(coord);
        tile.materialize();
        double seed = salt;
        for (int c : coord) {
            seed = seed * 3.0 + static_cast<double>(c);
        }
        for (size_t i = 0; i < tile.size(); ++i) {
            tile.data()[i] = std::sin(seed + static_cast<double>(i) * 0.25);
        }
    }
}

/// Same populated tile set and identical contents. Compares every element of
/// every tile, which is stronger than gathering to a dense picture and works at
/// any rank.
void require_tiles_match(TiledRuntimeTensor<double> const &got, TiledRuntimeTensor<double> const &want) {
    // Guard against a vacuous pass: if the contraction produced no output tiles at
    // all, every comparison below is trivially satisfied and proves nothing.
    REQUIRE(want.num_filled_tiles() > 0);
    REQUIRE(got.num_filled_tiles() == want.num_filled_tiles());
    for (auto const &coord : enumerate_coords(want.tile_sizes())) {
        REQUIRE(got.has_tile(coord) == want.has_tile(coord));
        if (!want.has_tile(coord)) {
            continue;
        }
        auto const &g = got.tile(coord);
        auto const &w = want.tile(coord);
        REQUIRE(g.size() == w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            REQUIRE(std::abs(g.data()[i] - w.data()[i]) < 1e-11);
        }
    }
}

size_t nodes_of_kind(cg::Graph const &g, cg::OpKind k) {
    return static_cast<size_t>(std::ranges::count_if(g.nodes(), [k](cg::Node const &n) { return n.kind == k; }));
}

} // namespace

TEST_CASE("TiledExpansion - expanded result matches the opaque path", "[ComputeGraph][Passes][Tiled]") {
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto aval = [](int r, int c) { return 1.0 + static_cast<double>(r * 9 + c); };
    auto bval = [](int r, int c) { return 2.0 - static_cast<double>(r * 7 + c); };

    // Reference: the existing opaque tiled path.
    auto A_ref = make_tiled("A", gA, full_coords(gA));
    auto B_ref = make_tiled("B", gB, full_coords(gB));
    auto C_ref = make_tiled("C", gC, {});
    fill(A_ref, aval);
    fill(B_ref, bval);
    {
        cg::Graph              gref("tiled_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    // Expanded.
    auto A = make_tiled("A2", gA, full_coords(gA));
    auto B = make_tiled("B2", gB, full_coords(gB));
    auto C = make_tiled("C2", gC, {});
    fill(A, aval);
    fill(B, bval);

    cg::Graph graph("tiled_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    REQUIRE(nodes_of_kind(graph, cg::OpKind::Custom) == 1);
    REQUIRE(nodes_of_kind(graph, cg::OpKind::Einsum) == 0);

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 1);
    CHECK(pass->num_declined() == 0);
    // 2x2 output tiles, each accumulating over a 2-wide link: 8 contractions.
    CHECK(pass->num_tile_nodes() == 8);
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) == 8);

    graph.execute();

    auto const got  = gather(C, 5, 7);
    auto const want = gather(C_ref, 5, 7);
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::abs(got[i] - want[i]) < 1e-11);
    }
}

TEST_CASE("TiledExpansion - absent operand tiles emit no node", "[ComputeGraph][Passes][Tiled]") {
    // Block-diagonal A: only (0,0) and (1,1) present, so half the tile pairs are
    // structural zeros and must produce no work at all.
    Grid const g{{2, 3}, {2, 3}};

    auto A_ref = make_tiled("A", g, {{0, 0}, {1, 1}});
    auto B_ref = make_tiled("B", g, full_coords(g));
    auto C_ref = make_tiled("C", g, {});
    fill(A_ref, [](int r, int c) { return 1.0 + r + c; });
    fill(B_ref, [](int r, int c) { return 2.0 + r - c; });
    {
        cg::Graph              gref("sparse_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", g, {{0, 0}, {1, 1}});
    auto B = make_tiled("B2", g, full_coords(g));
    auto C = make_tiled("C2", g, {});
    fill(A, [](int r, int c) { return 1.0 + r + c; });
    fill(B, [](int r, int c) { return 2.0 + r - c; });

    cg::Graph graph("sparse_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    // Only k == i contributes, so 2 output tiles x 1 contribution each = 4 nodes
    // for a 2x2 output grid (i,j) with a single surviving k per i.
    CHECK(pass->num_tile_nodes() == 4);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) == 4);

    graph.execute();
    auto const got  = gather(C, 5, 5);
    auto const want = gather(C_ref, 5, 5);
    for (size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::abs(got[i] - want[i]) < 1e-11);
    }
}

TEST_CASE("TiledExpansion - a pre-existing output tile with no contribution is still scaled", "[ComputeGraph][Passes][Tiled]") {
    // The runtime scales EVERY pre-existing output tile by c_pf up front, even one
    // that no (A,B) pair reaches. Expanding only the contributing pairs would leave
    // it untouched - a silent numerical difference from the opaque path.
    //
    // A holds only tile (0,0), so only output tiles (0,*) receive contributions,
    // while C's pre-existing tile (1,1) receives none.
    Grid const g{{2, 2}, {2, 2}};

    auto A_ref = make_tiled("Ar", g, {{0, 0}});
    auto B_ref = make_tiled("Br", g, {{0, 0}, {0, 1}});
    auto C_ref = make_tiled("Cr", g, {{0, 0}, {1, 1}});
    fill(A_ref, [](int, int) { return 1.0; });
    fill(B_ref, [](int, int) { return 1.0; });
    fill(C_ref, [](int, int) { return 7.0; }); // pre-existing content
    {
        cg::Graph              gref("scale_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", 0.5, &C_ref, 1.0, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("Ae", g, {{0, 0}});
    auto B = make_tiled("Be", g, {{0, 0}, {0, 1}});
    auto C = make_tiled("Ce", g, {{0, 0}, {1, 1}});
    fill(A, [](int, int) { return 1.0; });
    fill(B, [](int, int) { return 1.0; });
    fill(C, [](int, int) { return 7.0; });

    cg::Graph graph("scale_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.5, &C, 1.0, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));
    // At least one Scale node, for the untouched pre-existing tile (1,1).
    CHECK(nodes_of_kind(graph, cg::OpKind::Scale) >= 1);

    graph.execute();
    auto const got  = gather(C, 4, 4);
    auto const want = gather(C_ref, 4, 4);
    for (size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::abs(got[i] - want[i]) < 1e-11);
    }
    // Concretely: the untouched tile held 7.0 and must now hold 3.5.
    CHECK(std::abs(got[2 * 4 + 2] - 3.5) < 1e-11);
}

TEST_CASE("TiledExpansion - declines over the node budget and leaves the graph alone", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{2, 2, 2}, {2, 2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       C = make_tiled("C", g, {});
    fill(A, [](int r, int c) { return 1.0 + r + c; });
    fill(B, [](int r, int c) { return 1.0 - r + c; });

    cg::Graph graph("budget");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    cg::PassManager pm;
    auto pass = std::make_shared<cg::passes::TiledExpansion>(/*max_nodes=*/4, -1.0, kPerTile, kNoFuse); // 3x3x3 = 27 combinations
    pm.add(pass);
    CHECK_FALSE(graph.apply(pm));

    CHECK(pass->num_expanded() == 0);
    CHECK(pass->num_declined() == 1);
    // The opaque node survives, so the graph still computes the right answer.
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 1);

    graph.execute();
    auto const got = gather(C, 6, 6);
    CHECK(std::abs(got[0]) > 0.0);
}

// ── Higher rank ───────────────────────────────────────────────────────────
// The enumeration is rank-general by construction (it walks the unique-index
// grid exactly as detail::tiled_runtime_einsum does), so these are coverage
// rather than a separate code path. Both compare against the opaque path
// element-by-element rather than a hand-derived answer.

TEST_CASE("TiledExpansion - rank-3 contraction matches the opaque path", "[ComputeGraph][Passes][Tiled]") {
    // C[i,j,k] = sum_l A[i,j,l] B[l,k]; the contracted l partition must align.
    Grid const gA{{2, 3}, {2}, {3, 4}};
    Grid const gB{{3, 4}, {2, 3}};
    Grid const gC{{2, 3}, {2}, {2, 3}};

    auto A_ref = make_ndim("A", gA, enumerate_coords(gA));
    auto B_ref = make_ndim("B", gB, enumerate_coords(gB));
    auto C_ref = make_ndim("C", gC, {});
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    {
        cg::Graph              gref("r3_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ijk <- ijl ; lk", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_ndim("A2", gA, enumerate_coords(gA));
    auto B = make_ndim("B2", gB, enumerate_coords(gB));
    auto C = make_ndim("C2", gC, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);

    cg::Graph graph("r3_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ijk <- ijl ; lk", &C, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));
    CHECK(pass->num_expanded() == 1);
    CHECK(pass->num_declined() == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) > 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - CCSD-shaped rank-4 contraction matches the opaque path", "[ComputeGraph][Passes][Tiled]") {
    // C[i,j,a,b] = sum_{c,d} A[i,j,c,d] B[c,d,a,b] -- the particle-ladder shape,
    // with two contracted indices rather than one.
    std::vector<int> const ip{2, 3}, jp{2}, ap{3}, bp{2, 2}, cp{2, 3}, dp{3};
    Grid const             gA{ip, jp, cp, dp};
    Grid const             gB{cp, dp, ap, bp};
    Grid const             gC{ip, jp, ap, bp};

    auto A_ref = make_ndim("A", gA, enumerate_coords(gA));
    auto B_ref = make_ndim("B", gB, enumerate_coords(gB));
    auto C_ref = make_ndim("C", gC, {});
    fill_det(A_ref, 0.5);
    fill_det(B_ref, 1.5);
    {
        cg::Graph              gref("r4_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ijab <- ijcd ; cdab", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_ndim("A2", gA, enumerate_coords(gA));
    auto B = make_ndim("B2", gB, enumerate_coords(gB));
    auto C = make_ndim("C2", gC, {});
    fill_det(A, 0.5);
    fill_det(B, 1.5);

    cg::Graph graph("r4_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ijab <- ijcd ; cdab", &C, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));
    CHECK(pass->num_expanded() == 1);
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - sparse rank-3 operands still match", "[ComputeGraph][Passes][Tiled]") {
    // Drop half of A's tiles so a large share of the rank-3 combinations are
    // structural zeros; the expanded graph must agree with the opaque path on
    // both the surviving values AND which output tiles come into existence.
    Grid const gA{{2, 3}, {2}, {3, 4}};
    Grid const gB{{3, 4}, {2, 3}};
    Grid const gC{{2, 3}, {2}, {2, 3}};

    std::vector<std::vector<int>> sparse_a;
    for (auto const &c : enumerate_coords(gA)) {
        if ((c[0] + c[2]) % 2 == 0) {
            sparse_a.push_back(c);
        }
    }
    REQUIRE(sparse_a.size() < enumerate_coords(gA).size());

    auto A_ref = make_ndim("A", gA, sparse_a);
    auto B_ref = make_ndim("B", gB, enumerate_coords(gB));
    auto C_ref = make_ndim("C", gC, {});
    fill_det(A_ref, 3.0);
    fill_det(B_ref, 4.0);
    {
        cg::Graph              gref("r3s_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ijk <- ijl ; lk", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_ndim("A2", gA, sparse_a);
    auto B = make_ndim("B2", gB, enumerate_coords(gB));
    auto C = make_ndim("C2", gC, {});
    fill_det(A, 3.0);
    fill_det(B, 4.0);

    cg::Graph graph("r3s_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ijk <- ijl ; lk", &C, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - tiled scale expands to one dense scale per tile", "[ComputeGraph][Passes][Tiled]") {
    Grid const                          g{{2, 3}, {4, 5}};
    std::vector<std::vector<int>> const populated{{0, 0}, {1, 1}, {0, 1}};

    // Reference: the opaque per-tile path.
    auto A_ref = make_tiled("A", g, populated);
    fill_det(A_ref, 1.5);
    {
        cg::Graph              gref("scale_ref");
        cg::CaptureGuard const guard(gref);
        cg::scale(-2.25, &A_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", g, populated);
    fill_det(A, 1.5);

    cg::Graph graph("scale_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::scale(-2.25, &A);
    }
    REQUIRE(nodes_of_kind(graph, cg::OpKind::Custom) == 1);

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 1);
    CHECK(pass->num_tile_nodes() == populated.size());
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Scale) == populated.size());

    graph.execute();
    require_tiles_match(A, A_ref);
}

TEST_CASE("TiledExpansion - tiled axpy expands to one dense axpy per stored X tile", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{2, 3}, {4, 5}};
    // (0,1) is in X but not Y, so Y must infer-and-create it; (1,0) is in Y but
    // not X, so it must be left exactly as it was.
    std::vector<std::vector<int>> const x_tiles{{0, 0}, {0, 1}};
    std::vector<std::vector<int>> const y_tiles{{0, 0}, {1, 0}};

    auto X_ref = make_tiled("X", g, x_tiles);
    auto Y_ref = make_tiled("Y", g, y_tiles);
    fill_det(X_ref, 0.5);
    fill_det(Y_ref, 2.5);
    {
        cg::Graph              gref("axpy_ref");
        cg::CaptureGuard const guard(gref);
        cg::axpy(1.75, X_ref, &Y_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto X = make_tiled("X2", g, x_tiles);
    auto Y = make_tiled("Y2", g, y_tiles);
    fill_det(X, 0.5);
    fill_det(Y, 2.5);

    cg::Graph graph("axpy_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::axpy(1.75, X, &Y);
    }
    REQUIRE(nodes_of_kind(graph, cg::OpKind::Custom) == 1);

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 1);
    CHECK(pass->num_tile_nodes() == x_tiles.size());
    CHECK(nodes_of_kind(graph, cg::OpKind::Axpby) == x_tiles.size());

    // Every emitted node must declare its read of the destination, or the
    // accumulation is invisible to the scheduler.
    for (auto const &nd : graph.nodes()) {
        if (nd.kind != cg::OpKind::Axpby) {
            continue;
        }
        REQUIRE(nd.outputs.size() == 1);
        REQUIRE(std::ranges::find(nd.inputs, nd.outputs[0]) != nd.inputs.end());
    }

    graph.execute();
    require_tiles_match(Y, Y_ref);
}

TEST_CASE("TiledExpansion - expands a tiled tensor that is produced then scaled", "[ComputeGraph][Passes][Tiled]") {
    // C is created by the einsum and then scaled. The scale cannot read C's tile
    // set off the object at pass time, because those tiles do not exist yet; it
    // reads the set the einsum is predicted to write. Both expand.
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto A_ref = make_tiled("A", gA, full_coords(gA));
    auto B_ref = make_tiled("B", gB, full_coords(gB));
    auto C_ref = make_tiled("C", gC, {});
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    {
        cg::Graph              gref("scale_after_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        cg::scale(3.0, &C_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", gA, full_coords(gA));
    auto B = make_tiled("B2", gB, full_coords(gB));
    auto C = make_tiled("C2", gC, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);

    cg::Graph graph("scale_after_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
        cg::scale(3.0, &C);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 2);
    CHECK(pass->num_declined() == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);
    // One scale per C tile, and the contraction did not degenerate into scales.
    CHECK(nodes_of_kind(graph, cg::OpKind::Scale) == C_ref.num_filled_tiles());
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) > 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - expands a chain where one contraction feeds the next", "[ComputeGraph][Passes][Tiled]") {
    // D = (A*B)*E. C is both an output and an input, so the second contraction has
    // to take C's sparsity from what the first is predicted to write.
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};
    Grid const gE{{3, 4}, {2, 2}};
    Grid const gD{{2, 3}, {2, 2}};

    auto build = [&](char const *tag, TiledRuntimeTensor<double> &C_out, TiledRuntimeTensor<double> &D_out) {
        auto A = make_tiled(std::string("A") + tag, gA, full_coords(gA));
        auto B = make_tiled(std::string("B") + tag, gB, full_coords(gB));
        auto E = make_tiled(std::string("E") + tag, gE, full_coords(gE));
        fill_det(A, 1.0);
        fill_det(B, 2.0);
        fill_det(E, 3.0);
        return std::make_tuple(std::move(A), std::move(B), std::move(E), &C_out, &D_out);
    };

    auto C_ref = make_tiled("C", gC, {});
    auto D_ref = make_tiled("D", gD, {});
    {
        auto [A, B, E, Cp, Dp] = build("r", C_ref, D_ref);
        cg::Graph              gref("chain_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", Cp, A, B);
        cg::einsum("il <- ij ; jl", Dp, *Cp, E);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto C = make_tiled("C2", gC, {});
    auto D = make_tiled("D2", gD, {});
    auto A = make_tiled("A2", gA, full_coords(gA));
    auto B = make_tiled("B2", gB, full_coords(gB));
    auto E = make_tiled("E2", gE, full_coords(gE));
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(E, 3.0);

    cg::Graph graph("chain_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
        cg::einsum("il <- ij ; jl", &D, C, E);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 2);
    CHECK(pass->num_declined() == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);

    graph.execute();
    require_tiles_match(C, C_ref);
    require_tiles_match(D, D_ref);
}

TEST_CASE("TiledExpansion - declines when an unexpandable node shares the tiled tensor", "[ComputeGraph][Passes][Tiled]") {
    // A tiled element_transform has no descriptor and can never expand, so it goes
    // on naming C's whole-tensor id. Expanding the einsum would replace every write
    // of C with writes to per-tile ids, leaving that reader with no writer at all
    // and free to be scheduled before the tiles are filled.
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto square = [](double x) { return x * x; };

    auto A_ref = make_tiled("A", gA, full_coords(gA));
    auto B_ref = make_tiled("B", gB, full_coords(gB));
    auto C_ref = make_tiled("C", gC, {});
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    {
        cg::Graph              gref("strand_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        cg::element_transform(&C_ref, square);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", gA, full_coords(gA));
    auto B = make_tiled("B2", gB, full_coords(gB));
    auto C = make_tiled("C2", gC, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);

    cg::Graph graph("strand_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
        cg::element_transform(&C, square);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    CHECK_FALSE(graph.apply(pm));

    CHECK(pass->num_expanded() == 0);
    CHECK(pass->num_declined() == 1);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - declines a tiled axpy over mismatched tile grids", "[ComputeGraph][Passes][Tiled]") {
    // Same 5 x 9 shape, different partitions. The runtime throws; declining keeps
    // the opaque node so it still throws rather than expanding to something that
    // silently pairs up mismatched tiles.
    auto X = make_tiled("X", Grid{{2, 3}, {4, 5}}, full_coords(Grid{{2, 3}, {4, 5}}));
    auto Y = make_tiled("Y", Grid{{5}, {9}}, full_coords(Grid{{5}, {9}}));

    cg::Graph graph("axpy_mismatch");
    {
        cg::CaptureGuard const guard(graph);
        cg::axpy(1.0, X, &Y);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    graph.apply(pm);

    CHECK(pass->num_expanded() == 0);
    CHECK(pass->num_declined() == 1);
    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 1);
    REQUIRE_THROWS(graph.execute());
}

TEST_CASE("TiledExpansion - the emitted tile GEMMs are batchable", "[ComputeGraph][Passes][Tiled]") {
    // The measurable payoff of expanding. A uniform tile grid makes every tile
    // GEMM the same shape, and the ones writing distinct C tiles are independent,
    // so GEMMBatching can collapse them into gemm_batch calls. If this ever stops
    // firing, expansion is paying node-count cost for nothing.
    Grid const g{{2, 2}, {2, 2}}; // 4 x 4, every tile 2 x 2

    auto A_ref = make_tiled("A", g, full_coords(g));
    auto B_ref = make_tiled("B", g, full_coords(g));
    auto C_ref = make_tiled("C", g, {});
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    {
        cg::Graph              gref("batch_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", g, full_coords(g));
    auto B = make_tiled("B2", g, full_coords(g));
    auto C = make_tiled("C2", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);

    cg::Graph graph("batch_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    cg::PassManager pm;
    auto            expand = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    auto            batch  = std::make_shared<cg::passes::GEMMBatching>(cg::CostModel::detect_default());
    pm.add(expand);
    pm.add(batch);
    REQUIRE(graph.apply(pm));

    CHECK(expand->num_expanded() == 1);
    // Two batches: the first write to each of the 4 output tiles (c_pf=0), then the
    // second accumulation into each (c_pf=1). All 8 tile GEMMs are absorbed.
    CHECK(batch->num_batches() == 2);
    CHECK(batch->total_batched() == 8);
    CHECK(nodes_of_kind(graph, cg::OpKind::BatchedGemm) == 2);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) == 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - the default pipeline lowers a tiled contraction", "[ComputeGraph][Passes][Tiled]") {
    // End to end through populate_default: nothing opaque survives and the answer is
    // unchanged. Which lowering the default picks is priced on the host's cost model, so
    // it is not pinned here; the cases that fix a lowering or a cost model cover each.
    Grid const g{{2, 2}, {2, 2}};

    auto A_ref = make_tiled("A", g, full_coords(g));
    auto B_ref = make_tiled("B", g, full_coords(g));
    auto C_ref = make_tiled("C", g, {});
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    {
        cg::Graph              gref("pipeline_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", g, full_coords(g));
    auto B = make_tiled("B2", g, full_coords(g));
    auto C = make_tiled("C2", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);

    cg::Graph graph("pipeline_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    REQUIRE(nodes_of_kind(graph, cg::OpKind::Custom) == 1);

    auto pm = cg::PassManager::create_default();
    REQUIRE(graph.apply(pm));

    CHECK(nodes_of_kind(graph, cg::OpKind::Custom) == 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

namespace {

/// Zero one stored tile in place, leaving it present but numerically zero -- the
/// symmetry-forbidden block case: stored because the grid is uniform, exactly zero
/// because the irrep product does not contain the totally symmetric rep.
void zero_tile(TiledRuntimeTensor<double> &T, std::vector<int> const &coord) {
    auto &tile = T.tile(coord);
    tile.materialize();
    for (size_t i = 0; i < tile.size(); ++i) {
        tile.data()[i] = 0.0;
    }
}

/// Scale one stored tile down to a small but nonzero magnitude.
void shrink_tile(TiledRuntimeTensor<double> &T, std::vector<int> const &coord, double factor) {
    auto &tile = T.tile(coord);
    tile.materialize();
    for (size_t i = 0; i < tile.size(); ++i) {
        tile.data()[i] *= factor;
    }
}

} // namespace

TEST_CASE("TiledExpansion - a stored-but-zero operand tile is screened out", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{2, 2}, {2, 2}};

    auto build = [&](std::string tag, TiledRuntimeTensor<double> & /*C*/) {
        auto A = make_tiled("A" + tag, g, full_coords(g));
        auto B = make_tiled("B" + tag, g, full_coords(g));
        fill_det(A, 1.0);
        fill_det(B, 2.0);
        zero_tile(A, {0, 0}); // present, exactly zero
        return std::make_pair(std::move(A), std::move(B));
    };

    // Reference: no screening, so every present tile pair gets a node.
    auto C_ref    = make_tiled("C", g, {});
    auto [Ar, Br] = build("r", C_ref);
    {
        cg::Graph              gref("screen_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, Ar, Br);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto C      = make_tiled("C2", g, {});
    auto [A, B] = build("2", C);
    cg::Graph graph("screen_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    cg::PassManager pm;
    // Tolerance 0: exact. Only tiles that are identically zero are pruned, so the
    // numbers must match the unscreened reference exactly.
    auto pass = std::make_shared<cg::passes::TiledExpansion>(4096, 0.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    // A(0,0) pairs with B(0,j) for j in {0,1}: two contributions pruned.
    CHECK(pass->num_screened() == 2);
    CHECK(pass->num_tile_nodes() == 6);

    graph.execute();
    // Compare gathered values, not tile sets: screening is allowed to leave an
    // output tile uncreated, which is the whole point.
    CHECK(gather(C, 4, 4) == gather(C_ref, 4, 4));
}

TEST_CASE("TiledExpansion - screening is off unless a tolerance is given", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       C = make_tiled("C", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    zero_tile(A, {0, 0});

    cg::Graph graph("screen_default_off");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse); // default ctor
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    // No tile inspected, no contribution dropped: the default must not silently
    // change the emitted node set, since screening is a numerical decision.
    CHECK(pass->num_screened() == 0);
    CHECK(pass->num_tile_nodes() == 8);
}

TEST_CASE("TiledExpansion - a positive tolerance screens small tiles approximately", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       C = make_tiled("C", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    shrink_tile(A, {1, 1}, 1e-14); // small but not zero

    cg::Graph graph("screen_threshold");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, 1e-10, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_screened() == 2); // A(1,1) x B(1,j), j in {0,1}
    CHECK(pass->num_tile_nodes() == 6);
}

TEST_CASE("TiledExpansion - a produced operand is never screened on value", "[ComputeGraph][Passes][Tiled]") {
    // C is written by the first contraction, so at pass time its tiles hold
    // whatever was in them beforehand -- here, deliberately zeros. Screening on
    // that would prune the second contraction's work against values the graph has
    // not computed yet.
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       E = make_tiled("E", g, full_coords(g));
    auto       C = make_tiled("C", g, full_coords(g)); // pre-created AND zero
    auto       D = make_tiled("D", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(E, 3.0);
    for (auto const &co : full_coords(g)) {
        zero_tile(C, co);
    }

    auto C_ref = make_tiled("Cr", g, full_coords(g));
    auto D_ref = make_tiled("Dr", g, {});
    auto A_ref = make_tiled("Ar", g, full_coords(g));
    auto B_ref = make_tiled("Br", g, full_coords(g));
    auto E_ref = make_tiled("Er", g, full_coords(g));
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    fill_det(E_ref, 3.0);
    for (auto const &co : full_coords(g)) {
        zero_tile(C_ref, co);
    }
    {
        cg::Graph              gref("produced_screen_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ij <- ik ; kj", &C_ref, A_ref, B_ref);
        cg::einsum("il <- ij ; jl", &D_ref, C_ref, E_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    cg::Graph graph("produced_screen");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
        cg::einsum("il <- ij ; jl", &D, C, E);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, 0.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 2);
    CHECK(pass->num_screened() == 0); // C is written here, so it is never measured

    graph.execute();
    CHECK(gather(D, 4, 4) == gather(D_ref, 4, 4));
}

TEST_CASE("TiledExpansion - screened sparsity propagates to the next contraction", "[ComputeGraph][Passes][Tiled]") {
    // Every contribution to one C tile screens out, so that tile is never created.
    // The second contraction then sees it as ABSENT and skips its work too, without
    // being told anything: the propagation falls out of the predicted tile sets.
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       E = make_tiled("E", g, full_coords(g));
    auto       C = make_tiled("C", g, {}); // empty: infer-and-create
    auto       D = make_tiled("D", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(E, 3.0);
    // Zero the whole first row of A, so C(0,*) receives nothing at all.
    zero_tile(A, {0, 0});
    zero_tile(A, {0, 1});

    cg::Graph graph("propagate");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
        cg::einsum("il <- ij ; jl", &D, C, E);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, 0.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    graph.execute();

    // C's first tile row was never created.
    CHECK_FALSE(C.has_tile({0, 0}));
    CHECK_FALSE(C.has_tile({0, 1}));
    CHECK(C.has_tile({1, 0}));

    // And D's first tile row is zero as a result, whether or not it was created.
    auto const d = gather(D, 4, 4);
    for (size_t r = 0; r < 2; ++r) {
        for (size_t c = 0; c < 4; ++c) {
            CHECK(d[r * 4 + c] == 0.0);
        }
    }
    // The rest is real work, not an accidentally empty graph.
    CHECK(std::ranges::any_of(d, [](double v) { return v != 0.0; }));
}

TEST_CASE("TiledExpansion - tiled direct_division expands per tile", "[ComputeGraph][Passes][Tiled]") {
    // The amplitude update. It has to expand, not merely run: an unexpandable
    // node sharing the amplitudes would strand them and decline the whole graph.
    Grid const                          g{{2, 2}, {2, 2}};
    std::vector<std::vector<int>> const num{{0, 0}, {1, 1}};
    std::vector<std::vector<int>> const den = full_coords(g);
    std::vector<std::vector<int>> const dst = full_coords(g);

    auto A_ref = make_tiled("A", g, num);
    auto B_ref = make_tiled("B", g, den);
    auto C_ref = make_tiled("C", g, dst);
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 7.0); // fill_det uses sin(); shift below keeps it away from 0
    fill_det(C_ref, 2.0);
    for (auto const &co : den) {
        auto &t = B_ref.tile(co);
        for (size_t i = 0; i < t.size(); ++i) {
            t.data()[i] += 3.0;
        }
    }
    {
        cg::Graph              gref("divide_ref");
        cg::CaptureGuard const guard(gref);
        cg::direct_division(1.5, A_ref, B_ref, 0.25, &C_ref);
        const_cast<cg::Graph &>(gref).execute();
    }

    auto A = make_tiled("A2", g, num);
    auto B = make_tiled("B2", g, den);
    auto C = make_tiled("C2", g, dst);
    fill_det(A, 1.0);
    fill_det(B, 7.0);
    fill_det(C, 2.0);
    for (auto const &co : den) {
        auto &t = B.tile(co);
        for (size_t i = 0; i < t.size(); ++i) {
            t.data()[i] += 3.0;
        }
    }

    cg::Graph graph("divide_expand");
    {
        cg::CaptureGuard const guard(graph);
        cg::direct_division(1.5, A, B, 0.25, &C);
    }
    REQUIRE(nodes_of_kind(graph, cg::OpKind::Custom) == 0); // records as DirectDivision

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_expanded() == 1);
    // Two numerator tiles divide; the other two destination tiles are only scaled
    // by beta, which is the same leftover rule the contraction path uses.
    CHECK(nodes_of_kind(graph, cg::OpKind::DirectDivision) == num.size());
    CHECK(nodes_of_kind(graph, cg::OpKind::Scale) == dst.size() - num.size());

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - a batched group writes every element of every destination", "[ComputeGraph][Passes][Tiled]") {
    // Non-uniform occupied blocks with uniform virtual blocks: the (1,1),(2,2),(3,3)
    // output tiles are all 2x4, so GEMMBatching groups them while (0,0) at 4x4
    // stays alone. The destinations are poisoned first, so any element the batch
    // fails to write stays poisoned instead of depending on what the heap held.
    Grid const                          ov{{4, 2, 2, 2}, {4, 4, 4, 4}};
    Grid const                          vv{{4, 4, 4, 4}, {4, 4, 4, 4}};
    std::vector<std::vector<int>> const diag{{0, 0}, {1, 1}, {2, 2}, {3, 3}};

    auto poison = [](TiledRuntimeTensor<double> &T) {
        for (auto const &kv : T.tiles()) {
            auto &t = const_cast<RuntimeTensor<double> &>(kv.second);
            t.materialize();
            for (size_t i = 0; i < t.size(); ++i) {
                t.data()[i] = 1.0e30;
            }
        }
    };

    auto A     = make_tiled("A", ov, diag);
    auto F     = make_tiled("F", vv, diag);
    auto C_ref = make_tiled("Cr", ov, diag);
    auto C     = make_tiled("C", ov, diag);
    fill_det(A, 1.0);
    fill_det(F, 2.0);

    poison(C_ref);
    {
        cg::Graph              gref("batch_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ia <- ie ; ae", &C_ref, A, F);
        const_cast<cg::Graph &>(gref).execute();
    }

    poison(C);
    cg::Graph graph("batch_poison");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ia <- ie ; ae", &C, A, F);
    }

    cg::PassManager pm;
    auto            expand = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    auto            batch  = std::make_shared<cg::passes::GEMMBatching>(cg::CostModel::detect_default());
    pm.add(expand);
    pm.add(batch);
    REQUIRE(graph.apply(pm));
    REQUIRE(batch->num_batches() > 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - an overwrite batch followed by an accumulate batch", "[ComputeGraph][Passes][Tiled]") {
    // The T1 residual shape: one contraction overwrites the destination tiles
    // (c_pf=0) and a second accumulates into them (c_pf=1). Both expand into
    // groups of three 2x4 tiles, so both batch, and the second reads what the
    // first wrote. Destinations are poisoned so an unwritten element is visible.
    Grid const                          ov{{4, 2, 2, 2}, {4, 4, 4, 4}};
    Grid const                          vv{{4, 4, 4, 4}, {4, 4, 4, 4}};
    Grid const                          oo{{4, 2, 2, 2}, {4, 2, 2, 2}};
    std::vector<std::vector<int>> const diag{{0, 0}, {1, 1}, {2, 2}, {3, 3}};

    auto poison = [](TiledRuntimeTensor<double> &T) {
        for (auto const &kv : T.tiles()) {
            auto &t = const_cast<RuntimeTensor<double> &>(kv.second);
            t.materialize();
            for (size_t i = 0; i < t.size(); ++i) {
                t.data()[i] = 1.0e30;
            }
        }
    };

    auto A     = make_tiled("A", ov, diag);
    auto F     = make_tiled("F", vv, diag);
    auto M     = make_tiled("M", oo, diag);
    auto C_ref = make_tiled("Cr", ov, diag);
    auto C     = make_tiled("C", ov, diag);
    fill_det(A, 1.0);
    fill_det(F, 2.0);
    fill_det(M, 3.0);

    poison(C_ref);
    {
        cg::Graph              gref("chain_ref");
        cg::CaptureGuard const guard(gref);
        cg::einsum("ia <- ie ; ae", 0.0, &C_ref, 1.0, A, F);
        cg::einsum("ia <- ma ; mi", 1.0, &C_ref, -1.0, A, M);
        const_cast<cg::Graph &>(gref).execute();
    }

    poison(C);
    cg::Graph graph("chain_poison");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ia <- ie ; ae", 0.0, &C, 1.0, A, F);
        cg::einsum("ia <- ma ; mi", 1.0, &C, -1.0, A, M);
    }

    cg::PassManager pm;
    auto            expand = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    auto            batch  = std::make_shared<cg::passes::GEMMBatching>(cg::CostModel::detect_default());
    pm.add(expand);
    pm.add(batch);
    REQUIRE(graph.apply(pm));
    REQUIRE(batch->num_batches() > 0);
    graph.execute();
    require_tiles_match(C, C_ref);
}

// ── Densified lowering ──────────────────────────────────────────────────────
// Below min_tile_flops the pass stops emitting one node per tile pair and instead
// gathers, contracts once, and scatters back. The cases above pin that off; these
// exercise it.

TEST_CASE("TiledExpansion - densified result matches the per-tile lowering", "[ComputeGraph][Passes][Tiled]") {
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto aval = [](int r, int c) { return 1.0 + static_cast<double>(r * 9 + c); };
    auto bval = [](int r, int c) { return 2.0 - static_cast<double>(r * 7 + c); };

    auto run = [&](cg::passes::Densify densify, size_t &n_einsum, size_t &n_gather) {
        auto A = make_tiled("A", gA, full_coords(gA));
        auto B = make_tiled("B", gB, full_coords(gB));
        auto C = make_tiled("C", gC, {});
        fill(A, aval);
        fill(B, bval);
        cg::Graph graph("g");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", &C, A, B);
        }
        cg::PassManager pm;
        pm.add(std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, densify, kNoFuse));
        pm.add(std::make_shared<cg::passes::Materialization>());
        REQUIRE(graph.apply(pm));
        n_einsum = nodes_of_kind(graph, cg::OpKind::Einsum);
        n_gather = nodes_of_kind(graph, cg::OpKind::TileGather);
        graph.execute();
        return gather(C, 5, 7);
    };

    size_t     per_tile_einsums = 0, per_tile_gathers = 0, dense_einsums = 0, dense_gathers = 0;
    auto const reference = run(kPerTile, per_tile_einsums, per_tile_gathers);
    auto const densified = run(cg::passes::Densify::Always, dense_einsums, dense_gathers);

    // The lowering really did change: many einsums and no marshalling, versus one
    // einsum fed by two gathers.
    CHECK(per_tile_einsums > 1);
    CHECK(per_tile_gathers == 0);
    CHECK(dense_einsums == 1);
    CHECK(dense_gathers == 2);

    // Same answer. Not bitwise: the dense contraction sums a link index in one
    // sweep where the per-tile form sums it in per-tile chunks, so the two differ
    // by floating-point association only.
    REQUIRE(reference.size() == densified.size());
    for (size_t i = 0; i < reference.size(); ++i) {
        REQUIRE_THAT(densified[i], Catch::Matchers::WithinRel(reference[i], 1e-12));
    }
}

TEST_CASE("TiledExpansion - densifying creates no tile the per-tile path would not", "[ComputeGraph][Passes][Tiled]") {
    // A sparse operand pair: only the diagonal blocks are stored, so only the
    // diagonal output blocks may be written. Densifying computes the full product
    // internally, and the scatter must still discard everything else rather than
    // materializing output tiles the per-tile lowering never creates.
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto A = make_tiled("A", gA, {{0, 0}, {1, 1}});
    auto B = make_tiled("B", gB, {{0, 0}, {1, 1}});
    auto C = make_tiled("C", gC, {});
    fill(A, [](int r, int c) { return 1.0 + static_cast<double>(r + c); });
    fill(B, [](int r, int c) { return 2.0 - static_cast<double>(r + c); });

    cg::Graph graph("sparse");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, cg::passes::Densify::Always, kNoFuse);
    pm.add(pass);
    pm.add(std::make_shared<cg::passes::Materialization>());
    REQUIRE(graph.apply(pm));
    REQUIRE(pass->num_densified() == 1);
    graph.execute();

    CHECK(C.has_tile({0, 0}));
    CHECK(C.has_tile({1, 1}));
    CHECK_FALSE(C.has_tile({0, 1}));
    CHECK_FALSE(C.has_tile({1, 0}));
}

TEST_CASE("TiledExpansion - Auto keeps the per-tile lowering for large sparse tiles", "[ComputeGraph][Passes][Tiled]") {
    // The other side of the cost comparison. Only the diagonal blocks are stored, so
    // densifying would contract the off-diagonal blocks the tiled form skips
    // entirely -- and at this tile size the per-tile contractions are already large
    // enough to run near peak, so there is no throughput left to buy with that extra
    // arithmetic. Auto must decline. Small tiles reverse this (see above), which is
    // precisely why the decision is a time comparison and not a size threshold.
    Grid const g{{64, 64}, {64, 64}};

    auto A = make_tiled("A", g, {{0, 0}, {1, 1}});
    auto B = make_tiled("B", g, {{0, 0}, {1, 1}});
    auto C = make_tiled("C", g, {});
    fill(A, [](int r, int c) { return 1.0 + static_cast<double>((r + c) % 7); });
    fill(B, [](int r, int c) { return 2.0 - static_cast<double>((r * 3 + c) % 5); });

    cg::Graph graph("large_sparse");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, cg::passes::Densify::Auto, kNoFuse);
    pm.add(pass);
    REQUIRE(graph.apply(pm));
    CHECK(pass->num_densified() == 0);
    CHECK(pass->num_expanded() == 1);
    CHECK(nodes_of_kind(graph, cg::OpKind::TileGather) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) > 1);
}

// ── Fused elementwise lowering ──────────────────────────────────────────────
// The tiled scale, axpy and divide collapse into a single TileElementwise node
// when their tiles are too small to be worth dispatching one at a time. The cases
// above pin that off with kNoFuse; these exercise it.

TEST_CASE("TiledExpansion - a fused scale matches the per-tile lowering", "[ComputeGraph][Passes][Tiled]") {
    Grid const                          g{{2, 3}, {4, 5}};
    std::vector<std::vector<int>> const populated{{0, 0}, {0, 1}, {1, 1}};

    auto run = [&](cg::passes::FuseTiles fuse, TiledRuntimeTensor<double> &A) {
        cg::Graph graph("scale_fuse");
        {
            cg::CaptureGuard const guard(graph);
            cg::scale(-2.25, &A);
        }
        cg::PassManager pm;
        auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, fuse);
        pm.add(pass);
        REQUIRE(graph.apply(pm));
        graph.execute();
        return std::make_tuple(pass->num_fused(), nodes_of_kind(graph, cg::OpKind::Scale),
                               nodes_of_kind(graph, cg::OpKind::TileElementwise));
    };

    auto A_ref = make_tiled("A", g, populated);
    fill_det(A_ref, 1.5);
    auto const [ref_fused, ref_scales, ref_tile_ew] = run(kNoFuse, A_ref);
    CHECK(ref_fused == 0);
    CHECK(ref_scales == populated.size());
    CHECK(ref_tile_ew == 0);

    auto A = make_tiled("A2", g, populated);
    fill_det(A, 1.5);
    auto const [fused, scales, tile_ew] = run(cg::passes::FuseTiles::Always, A);
    CHECK(fused == 1);
    CHECK(scales == 0);
    CHECK(tile_ew == 1);

    // Same operation on the same tiles, so this is bit-for-bit, not merely close.
    require_tiles_match(A, A_ref);
}

TEST_CASE("TiledExpansion - a fused axpy matches the per-tile lowering and declares its destination", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{2, 3}, {4, 5}};
    // (0,1) is in X but not Y, so Y must infer-and-create it; (1,0) is in Y but not
    // X, so the fused node must leave it exactly as it was.
    std::vector<std::vector<int>> const x_tiles{{0, 0}, {0, 1}};
    std::vector<std::vector<int>> const y_tiles{{0, 0}, {1, 0}};

    auto run = [&](cg::passes::FuseTiles fuse, TiledRuntimeTensor<double> &X, TiledRuntimeTensor<double> &Y, cg::Graph &graph) {
        {
            cg::CaptureGuard const guard(graph);
            cg::axpy(1.75, X, &Y);
        }
        cg::PassManager pm;
        auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, fuse);
        pm.add(pass);
        REQUIRE(graph.apply(pm));
        graph.execute();
        return pass->num_fused();
    };

    auto      X_ref = make_tiled("X", g, x_tiles);
    auto      Y_ref = make_tiled("Y", g, y_tiles);
    cg::Graph gref("axpy_per_tile");
    fill_det(X_ref, 0.5);
    fill_det(Y_ref, 2.5);
    CHECK(run(kNoFuse, X_ref, Y_ref, gref) == 0);

    auto      X = make_tiled("X2", g, x_tiles);
    auto      Y = make_tiled("Y2", g, y_tiles);
    cg::Graph graph("axpy_fused");
    fill_det(X, 0.5);
    fill_det(Y, 2.5);
    CHECK(run(cg::passes::FuseTiles::Always, X, Y, graph) == 1);
    CHECK(nodes_of_kind(graph, cg::OpKind::Axpby) == 0);
    REQUIRE(nodes_of_kind(graph, cg::OpKind::TileElementwise) == 1);

    // The accumulation reads every tile it writes. Dropping that from the fused
    // node would let the scheduler move a producer of Y past it.
    for (auto const &nd : graph.nodes()) {
        if (nd.kind != cg::OpKind::TileElementwise) {
            continue;
        }
        CHECK(nd.outputs.size() == x_tiles.size());
        for (auto out : nd.outputs) {
            CHECK(std::ranges::find(nd.inputs, out) != nd.inputs.end());
        }
    }

    require_tiles_match(Y, Y_ref);
}

TEST_CASE("TiledExpansion - a fused divide matches the per-tile lowering, leftovers included", "[ComputeGraph][Passes][Tiled]") {
    Grid const                          g{{2, 2}, {2, 2}};
    std::vector<std::vector<int>> const num{{0, 0}, {1, 1}};
    std::vector<std::vector<int>> const den = full_coords(g);
    std::vector<std::vector<int>> const dst = full_coords(g);

    auto build = [&](TiledRuntimeTensor<double> &A, TiledRuntimeTensor<double> &B, TiledRuntimeTensor<double> &C) {
        fill_det(A, 1.0);
        fill_det(B, 7.0); // fill_det uses sin(); the shift below keeps it away from 0
        fill_det(C, 2.0);
        for (auto const &co : den) {
            auto &t = B.tile(co);
            for (size_t i = 0; i < t.size(); ++i) {
                t.data()[i] += 3.0;
            }
        }
    };

    auto A_ref = make_tiled("A", g, num);
    auto B_ref = make_tiled("B", g, den);
    auto C_ref = make_tiled("C", g, dst);
    build(A_ref, B_ref, C_ref);
    {
        cg::Graph graph("divide_per_tile");
        {
            cg::CaptureGuard const guard(graph);
            cg::direct_division(1.5, A_ref, B_ref, 0.25, &C_ref);
        }
        cg::PassManager pm;
        pm.add(std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse));
        REQUIRE(graph.apply(pm));
        graph.execute();
    }

    auto A = make_tiled("A2", g, num);
    auto B = make_tiled("B2", g, den);
    auto C = make_tiled("C2", g, dst);
    build(A, B, C);
    cg::Graph graph("divide_fused");
    {
        cg::CaptureGuard const guard(graph);
        cg::direct_division(1.5, A, B, 0.25, &C);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, cg::passes::FuseTiles::Always);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    // The divides became one node and the two leftover beta-scales another.
    CHECK(pass->num_fused() == 2);
    CHECK(nodes_of_kind(graph, cg::OpKind::DirectDivision) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::Scale) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::TileElementwise) == 2);

    graph.execute();
    require_tiles_match(C, C_ref);
}

TEST_CASE("TiledExpansion - Auto fuses tiles too small to dispatch and leaves large ones alone", "[ComputeGraph][Passes][Tiled]") {
    // Decided against an explicit cost model rather than the detected one, so the
    // threshold this pins is the modelled one and not the host's bandwidth. With
    // the default profile a node costs 2.5 us to enter and memory runs at 40 GB/s,
    // so an in-place scale pays for its own dispatch at about 50 KB per tile.
    cg::CostModel const model;

    auto run = [&model](Grid const &g) {
        auto A = make_tiled("A", g, full_coords(g));
        fill_det(A, 1.5);
        cg::Graph graph("auto_fuse");
        {
            cg::CaptureGuard const guard(graph);
            cg::scale(-2.25, &A);
        }
        cg::PassManager pm;
        auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, cg::passes::FuseTiles::Auto, model);
        pm.add(pass);
        REQUIRE(graph.apply(pm));
        return pass->num_fused();
    };

    CHECK(run(Grid{{8, 8}, {8, 8}}) == 1);         // 512 B a tile: all dispatch
    CHECK(run(Grid{{256}, {256}}) == 0);           // 512 KB in one tile: nothing to fuse anyway
    CHECK(run(Grid{{256, 256}, {256, 256}}) == 0); // 512 KB a tile: the dispatch is noise
}

TEST_CASE("TiledExpansion - a contraction's leftover scales fuse", "[ComputeGraph][Passes][Tiled]") {
    // C holds four tiles but only the diagonal ones receive a contribution, so the
    // other two are merely scaled by the output prefactor. Those are elementwise and
    // just as small as any other tile op, so they collapse the same way.
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto A_ref = make_tiled("A", gA, {{0, 0}, {1, 1}});
    auto B_ref = make_tiled("B", gB, {{0, 0}, {1, 1}});
    auto C_ref = make_tiled("C", gC, full_coords(gC));
    fill_det(A_ref, 1.0);
    fill_det(B_ref, 2.0);
    fill_det(C_ref, 3.0);
    {
        cg::Graph graph("leftover_per_tile");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", 0.5, &C_ref, 1.0, A_ref, B_ref);
        }
        cg::PassManager pm;
        pm.add(std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse));
        REQUIRE(graph.apply(pm));
        graph.execute();
    }

    auto A = make_tiled("A2", gA, {{0, 0}, {1, 1}});
    auto B = make_tiled("B2", gB, {{0, 0}, {1, 1}});
    auto C = make_tiled("C2", gC, full_coords(gC));
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(C, 3.0);
    cg::Graph graph("leftover_fused");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.5, &C, 1.0, A, B);
    }
    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, cg::passes::FuseTiles::Always);
    pm.add(pass);
    REQUIRE(graph.apply(pm));

    CHECK(pass->num_fused() == 1);
    CHECK(nodes_of_kind(graph, cg::OpKind::Scale) == 0);
    CHECK(nodes_of_kind(graph, cg::OpKind::TileElementwise) == 1);
    CHECK(nodes_of_kind(graph, cg::OpKind::Einsum) > 0);

    graph.execute();
    require_tiles_match(C, C_ref);
}

// ── Gather reuse ────────────────────────────────────────────────────────────
// Densifying gathers each tiled operand into a dense buffer. One operand is
// typically contracted many times in a row, and re-copying it each time is waste
// while nothing has written it.

TEST_CASE("TiledExpansion - an operand gathered twice is gathered once", "[ComputeGraph][Passes][Tiled]") {
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto aval = [](int r, int c) { return 1.0 + static_cast<double>(r * 9 + c); };
    auto bval = [](int r, int c) { return 2.0 - static_cast<double>(r * 7 + c); };

    // Two contractions over the same operands into different outputs. Nothing
    // writes A or B in between, so both gathers of each may be shared.
    auto run = [&](cg::passes::Densify densify, size_t &n_gather, size_t &reused) {
        auto A = make_tiled("A", gA, full_coords(gA));
        auto B = make_tiled("B", gB, full_coords(gB));
        auto C = make_tiled("C", gC, {});
        auto D = make_tiled("D", gC, {});
        fill(A, aval);
        fill(B, bval);
        cg::Graph graph("reuse");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", &C, A, B);
            cg::einsum("ij <- ik ; kj", 2.0, &D, 1.0, A, B);
        }
        cg::PassManager pm;
        auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, densify, kNoFuse);
        pm.add(pass);
        pm.add(std::make_shared<cg::passes::Materialization>());
        REQUIRE(graph.apply(pm));
        n_gather = nodes_of_kind(graph, cg::OpKind::TileGather);
        reused   = pass->num_gathers_reused();
        graph.execute();
        return std::make_pair(gather(C, 5, 7), gather(D, 5, 7));
    };

    size_t     per_tile_gathers = 0, per_tile_reused = 0, dense_gathers = 0, dense_reused = 0;
    auto const reference = run(kPerTile, per_tile_gathers, per_tile_reused);
    auto const densified = run(cg::passes::Densify::Always, dense_gathers, dense_reused);

    CHECK(per_tile_gathers == 0);
    CHECK(per_tile_reused == 0);
    // Four operand gathers were called for; two were served from the first pair.
    CHECK(dense_gathers == 2);
    CHECK(dense_reused == 2);

    REQUIRE(reference.first.size() == densified.first.size());
    for (size_t i = 0; i < reference.first.size(); ++i) {
        REQUIRE_THAT(densified.first[i], Catch::Matchers::WithinRel(reference.first[i], 1e-12));
        REQUIRE_THAT(densified.second[i], Catch::Matchers::WithinRel(reference.second[i], 1e-12));
    }
}

TEST_CASE("TiledExpansion - a gathered operand that is written is gathered again", "[ComputeGraph][Passes][Tiled]") {
    // The invalidation that makes the reuse above safe. A is scaled between the two
    // contractions, so the second must see the scaled values -- reusing the first
    // gather would silently contract the stale copy.
    Grid const gA{{2, 3}, {4, 5}};
    Grid const gB{{4, 5}, {3, 4}};
    Grid const gC{{2, 3}, {3, 4}};

    auto aval = [](int r, int c) { return 1.0 + static_cast<double>(r * 9 + c); };
    auto bval = [](int r, int c) { return 2.0 - static_cast<double>(r * 7 + c); };

    auto run = [&](cg::passes::Densify densify, size_t &n_gather, size_t &reused) {
        auto A = make_tiled("A", gA, full_coords(gA));
        auto B = make_tiled("B", gB, full_coords(gB));
        auto C = make_tiled("C", gC, {});
        auto D = make_tiled("D", gC, {});
        fill(A, aval);
        fill(B, bval);
        cg::Graph graph("invalidate");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", &C, A, B);
            cg::scale(-3.0, &A);
            cg::einsum("ij <- ik ; kj", &D, A, B);
        }
        cg::PassManager pm;
        auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, densify, kNoFuse);
        pm.add(pass);
        pm.add(std::make_shared<cg::passes::Materialization>());
        REQUIRE(graph.apply(pm));
        n_gather = nodes_of_kind(graph, cg::OpKind::TileGather);
        reused   = pass->num_gathers_reused();
        graph.execute();
        return gather(D, 5, 7);
    };

    size_t     per_tile_gathers = 0, per_tile_reused = 0, dense_gathers = 0, dense_reused = 0;
    auto const reference = run(kPerTile, per_tile_gathers, per_tile_reused);
    auto const densified = run(cg::passes::Densify::Always, dense_gathers, dense_reused);

    // A is gathered twice; only B is shared.
    CHECK(dense_gathers == 3);
    CHECK(dense_reused == 1);

    REQUIRE(reference.size() == densified.size());
    for (size_t i = 0; i < reference.size(); ++i) {
        REQUIRE_THAT(densified[i], Catch::Matchers::WithinRel(reference[i], 1e-12));
    }
}

// ── Tiled tensors shared across graphs ─────────────────────────────────────
// A loop body is a graph of its own, and the Loop node in its parent names none of
// the tensors the body touches. A tiled tensor that one graph writes and another
// reads is therefore never expanded, on either side.

namespace {

/// The dense picture of a 2-D tiled tensor, absent tiles zero, for reference_einsum.
Tensor<double, 2> to_dense(TiledRuntimeTensor<double> const &T, size_t R, size_t C) {
    auto const flat = gather(T, R, C);
    auto       out  = create_zero_tensor<double>("dense", R, C);
    for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < C; ++c) {
            out(r, c) = flat[r * C + c];
        }
    }
    return out;
}

void require_close(TiledRuntimeTensor<double> const &got, testing::ReferenceResult<double> const &want, size_t R, size_t C) {
    auto                                      flat = gather(got, R, C);
    einsums::detail::TensorImpl<double> const view(flat.data(), std::vector<size_t>{R, C}, std::vector<size_t>{C, 1});
    testing::require_tensors_close(view, want);
}

void require_close(TiledRuntimeTensor<double> const &got, Tensor<double, 2> const &want, size_t R, size_t C) {
    auto const flat = gather(got, R, C);
    for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < C; ++c) {
            REQUIRE_THAT(flat[r * C + c], Catch::Matchers::WithinAbs(want(r, c), 1e-11));
        }
    }
}

} // namespace

TEST_CASE("TiledExpansion - a loop body reading what a declined parent producer writes stays opaque", "[ComputeGraph][Passes][Tiled]") {
    // The parent's contraction is over the node budget and stays the opaque tiled op.
    // The body's permute reads its output, which has no tiles at pass time. The body
    // used to be planned on its own, predicting that output from its stored tiles, of
    // which it had none, so the permute expanded into the leftover scale of E alone.
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       T = make_tiled("T", g, {});
    auto       E = make_tiled("E", g, full_coords(g));
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(E, 3.0);

    auto const T_ref = reference_einsum("ij <- ik ; kj", to_dense(A, 4, 4), to_dense(B, 4, 4));
    auto       E_ref = testing::reference_of(to_dense(E, 4, 4));
    for (int it = 0; it < 2; ++it) {
        E_ref = reference_permute("ji <- ij", 0.5, E_ref, 2.0, T_ref);
    }

    cg::Graph graph("declined_parent_producer");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &T, A, B);
    }
    auto &body = graph.add_loop("loop", 2, [](size_t it) { return it < 1; });
    {
        cg::CaptureGuard const guard(body);
        cg::permute("ji <- ij", 0.5, &E, 2.0, T);
    }

    cg::PassManager pm;
    // 2x2x2 = 8 tile contractions is over the budget; the permute's 4 tiles are not.
    auto pass = std::make_shared<cg::passes::TiledExpansion>(/*max_nodes=*/6, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    CHECK_FALSE(graph.apply(pm));
    CHECK(pass->num_expanded() == 0);
    CHECK(pass->num_declined() == 2);

    graph.execute();
    require_close(E, E_ref, 4, 4);
}

TEST_CASE("TiledExpansion - a loop body never screens a tensor its parent writes", "[ComputeGraph][Passes][Tiled]") {
    // X is stored and zero at pass time, and the parent overwrites it before the loop.
    // The body's own writes were all the screening test looked at, so the body used to
    // measure X's zero tiles, screen every contribution out, and leave D as it was.
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       X = make_tiled("X", g, full_coords(g));
    auto       E = make_tiled("E", g, full_coords(g));
    auto       D = make_tiled("D", g, full_coords(g));
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(E, 3.0);
    fill_det(D, 4.0);
    for (auto const &co : full_coords(g)) {
        zero_tile(X, co);
    }

    // D += X E on each of two iterations.
    auto const X_ref = reference_einsum("ij <- ik ; kj", to_dense(A, 4, 4), to_dense(B, 4, 4));
    auto const E_d   = to_dense(E, 4, 4);
    auto       D_ref = testing::reference_of(to_dense(D, 4, 4));
    for (int it = 0; it < 2; ++it) {
        D_ref = reference_einsum("il <- ij ; jl", 1.0, D_ref, 1.0, X_ref, E_d);
    }

    cg::Graph graph("screen_across_graphs");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &X, A, B);
    }
    auto &body = graph.add_loop("loop", 2, [](size_t it) { return it < 1; });
    {
        cg::CaptureGuard const guard(body);
        cg::einsum("il <- ij ; jl", 1.0, &D, 1.0, X, E);
    }

    cg::PassManager pm;
    auto            pass = std::make_shared<cg::passes::TiledExpansion>(4096, 0.0, kPerTile, kNoFuse);
    pm.add(pass);
    CHECK_FALSE(graph.apply(pm));
    CHECK(pass->num_screened() == 0);
    CHECK(pass->num_expanded() == 0);

    graph.execute();
    require_close(D, D_ref, 4, 4);
}

TEST_CASE("TiledExpansion - a loop body's scratch materialized in the parent stays opaque", "[ComputeGraph][Passes][Tiled]") {
    // T is graph-owned tiled scratch declared in the parent and used only inside the
    // loop body, so Materialization puts its Materialize and zeroing Initialize in the
    // parent. What orders those before the loop is the loop naming T through its body.
    // TiledExpansion skipped lifecycle nodes when it looked for tensors shared across
    // graphs, so it expanded the body and renamed every touch of T to a tile id: the
    // loop stopped naming T, Reorder moved the zeroing after the loop, and under a
    // DataflowExecutor the zeroing raced the body. The resource-pass fuzz caught it as
    // a wrong Y on a few runs in a hundred; the structure below fails every time.
    Grid const g{{2, 2}, {2, 2}};
    auto       A = make_tiled("A", g, full_coords(g));
    auto       B = make_tiled("B", g, full_coords(g));
    auto       Y = make_tiled("Y", g, full_coords(g));
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    fill_det(Y, 3.0);

    // Y += A B on each of two iterations.
    auto const AB    = reference_einsum("ij <- ik ; kj", to_dense(A, 4, 4), to_dense(B, 4, 4));
    auto       Y_ref = testing::reference_of(to_dense(Y, 4, 4));
    for (int it = 0; it < 2; ++it) {
        Y_ref = reference_permute("ij <- ij", 1.0, Y_ref, 1.0, AB);
    }

    cg::Graph graph("scratch_materialized_in_parent");
    graph.set_executor(std::make_shared<cg::DataflowExecutor>());
    auto &T    = graph.declare_zero_tiled_tensor<double>("T", g, /*intermediate=*/true);
    auto &body = graph.add_loop("loop", 2, [](size_t it) { return it < 1; });
    body.set_executor(std::make_shared<cg::DataflowExecutor>());
    {
        cg::CaptureGuard const guard(body);
        cg::einsum("ij <- ik ; kj", 0.0, &T, 1.0, A, B);
        cg::axpy(1.0, T, &Y);
    }

    cg::PassManager pm;
    pm.add<cg::passes::Materialization>();
    auto pass = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, kNoFuse);
    pm.add(pass);
    pm.add<cg::passes::Reorder>();
    graph.apply(pm);

    CHECK(pass->num_expanded() == 0);
    // Every node that writes T in the parent still precedes the loop.
    size_t loop_pos = 0;
    for (size_t i = 0; i < graph.nodes().size(); ++i) {
        if (graph.nodes()[i].kind == cg::OpKind::Loop) {
            loop_pos = i;
        }
    }
    for (size_t i = 0; i < graph.nodes().size(); ++i) {
        auto const kind = graph.nodes()[i].kind;
        if (kind == cg::OpKind::Materialize || kind == cg::OpKind::Initialize) {
            CHECK(i < loop_pos);
        }
    }

    for (int rep = 0; rep < 20; ++rep) {
        fill_det(Y, 3.0);
        graph.execute();
        require_close(Y, Y_ref, 4, 4);
    }
}

// Minting allocates every tile of an unbacked tensor, so once a tiled result's tiles are all
// minted its handle is held. Left Deferred, Materialization gave the parent a materialize() that
// allocated nothing, and the replay counted that parent at its dense extent: a block-diagonal
// result was reported in peak_bytes at four times what its tiles hold, and a replay well inside
// its memory budget was reported as over it.
TEST_CASE("TiledExpansion - a result whose tiles expansion allocated is not counted at its dense extent", "[ComputeGraph][Passes][Tiled]") {
    Grid const                 grid{{8, 8, 8, 8}, {8, 8, 8, 8}};
    TiledRuntimeTensor<double> A("A", grid);
    TiledRuntimeTensor<double> B("B", grid);
    TiledRuntimeTensor<double> C("C", grid);
    for (int k = 0; k < 4; ++k) {
        std::vector<int> const co{k, k};
        for (auto *t : {&A, &B}) {
            auto &tile = t->tile(co);
            tile.materialize();
            for (size_t i = 0; i < tile.size(); ++i) {
                tile.data()[i] = std::sin(0.3 * k + 0.01 * static_cast<double>(i) + (t == &A ? 0.0 : 1.0));
            }
        }
        static_cast<void>(C.tile(co)); // declared, not yet held
    }
    REQUIRE_FALSE(C.is_materialized());

    cg::Graph graph("block_diagonal");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }
    // Per tile, whatever the host's cost model would choose: densify buffers are counted in the
    // peak too, which is not what this case is about.
    auto const      defaults = cg::PassManager::create_default();
    cg::PassManager manager;
    for (auto const &pass : defaults.passes()) {
        if (pass->name() == "TiledExpansion") {
            manager.add(std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, kPerTile, cg::passes::FuseTiles::Auto));
        } else {
            manager.add(pass);
        }
    }
    graph.apply(manager);

    CHECK(std::ranges::none_of(graph.nodes(),
                               [](cg::Node const &n) { return n.kind == cg::OpKind::Materialize && n.label == "materialize(C)"; }));
    graph.execute();

    std::uint64_t const dense_bytes = 32 * 32 * sizeof(double);
    CHECK(graph.last_run().peak_bytes < dense_bytes);
    // The tiles were allocated when expansion minted them, so they are what the replay holds throughout.
    CHECK(graph.last_run().resident_bytes >= 4 * 64 * sizeof(double));

    auto expected = create_zero_tensor<double>("expected", 32, 32);
    auto a        = create_zero_tensor<double>("a", 32, 32);
    auto b        = create_zero_tensor<double>("b", 32, 32);
    auto got      = create_zero_tensor<double>("got", 32, 32);
    for (int k = 0; k < 4; ++k) {
        std::vector<int> const co{k, k};
        for (size_t r = 0; r < 8; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                std::vector<size_t> const at{r, c};
                a(8 * k + r, 8 * k + c)   = A.tile(co)(at);
                b(8 * k + r, 8 * k + c)   = B.tile(co)(at);
                got(8 * k + r, 8 * k + c) = C.tile(co)(at);
            }
        }
    }
    einsums::testing::require_tensors_close(got, reference_einsum("ij <- ik ; kj", a, b));
}

// A densified gather covered the tiles its operand held when the gather was emitted. Planning
// sees every tile the graph will create, so the per-tile lowering of T's reader includes T[1,0],
// which the update after it creates; the gather did not, and every replay after the first
// contracted T without it.
TEST_CASE("TiledExpansion - a densified gather covers a tile a later node creates", "[ComputeGraph][Passes][Tiled]") {
    Grid const grid{{2, 1}, {2, 1}};
    auto const fill = [&](std::string const &name, std::vector<std::vector<int>> const &coords, double salt) {
        TiledRuntimeTensor<double> t(name, grid);
        for (auto const &co : coords) {
            auto &tile = t.tile(co);
            tile.materialize();
            for (size_t i = 0; i < tile.size(); ++i) {
                tile.data()[i] = std::sin(salt + 3.0 * co[0] + co[1] + 0.25 * static_cast<double>(i));
            }
        }
        return t;
    };
    auto const dense = [](TiledRuntimeTensor<double> const &t) {
        auto        out = create_zero_tensor<double>("dense", 3, 3);
        auto const &off = t.tile_offsets();
        for (auto const &[co, tile] : t.tiles()) {
            for (size_t r = 0; r < tile.dim(0); ++r) {
                for (size_t c = 0; c < tile.dim(1); ++c) {
                    out(off[0][co[0]] + r, off[1][co[1]] + c) = tile(std::vector<size_t>{r, c});
                }
            }
        }
        return out;
    };

    auto const A  = fill("A", {{0, 0}, {1, 0}, {1, 1}}, 1.0);
    auto const t0 = fill("T", {{0, 0}, {1, 1}}, 2.0);
    for (auto const densify : {cg::passes::Densify::Never, cg::passes::Densify::Always, cg::passes::Densify::Blocks}) {
        INFO((densify == cg::passes::Densify::Always ? "densified" : densify == cg::passes::Densify::Blocks ? "blocks" : "per tile"));
        auto                       T = fill("T", {{0, 0}, {1, 1}}, 2.0);
        TiledRuntimeTensor<double> R("R", grid);
        cg::Graph                  graph("gains_a_tile");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", &R, A, T);
            cg::permute("ij <- ij", 0.0, &T, 0.5, R); // creates T[1,0], since A[1,0] T[0,0] reaches R[1,0]
        }
        auto            expansion = std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, densify, cg::passes::FuseTiles::Never);
        cg::PassManager manager;
        manager.add(expansion);
        manager.add(std::make_shared<cg::passes::Materialization>());
        graph.apply(manager);
        CHECK(expansion->num_densified() == (densify == cg::passes::Densify::Always ? 2 : 0));
        // The pairs (i,k,j) meet in one block, (0,0,0) (1,0,0) (1,1,1) and the (1,1,0) the update
        // adds, which leaves A[0,1] and T[0,1] as holes.
        CHECK(expansion->num_blocks_grouped() == (densify == cg::passes::Densify::Blocks ? 1 : 0));

        auto expected = einsums::testing::reference_of(dense(t0));
        for (int replay = 0; replay < 3; ++replay) {
            graph.execute();
            auto const product = reference_einsum("ij <- ik ; kj", dense(A), expected);
            expected           = reference_permute("ij <- ij", 0.0, product, 0.5, product);
            INFO("replay " << replay);
            einsums::testing::require_tensors_close(dense(T), expected);
        }
    }
}

namespace {

/// A rank-4 tensor over @p spaces ('o' or 'v') holding every tile allowed in an abelian group whose
/// irreps multiply as the XOR of their labels: the four coordinates XOR to zero.
TiledRuntimeTensor<double> symmetric4(std::string const &name, std::string_view spaces, std::vector<int> const &occ,
                                      std::vector<int> const &vir, std::vector<int> const &leave_out = {}) {
    Grid g;
    for (char s : spaces) {
        g.push_back(s == 'o' ? occ : vir);
    }
    int const                  n = static_cast<int>(occ.size());
    TiledRuntimeTensor<double> t(name, g);
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            for (int c = 0; c < n; ++c) {
                std::vector<int> const co{a, b, c, a ^ b ^ c};
                if (co == leave_out) {
                    continue;
                }
                auto &tile = t.tile(co);
                tile.materialize();
                for (size_t i = 0; i < tile.size(); ++i) {
                    tile.data()[i] = std::sin(0.3 * a + 0.2 * b + 0.1 * c + 0.01 * static_cast<double>(i));
                }
            }
        }
    }
    return t;
}

/// Per pair irrep h, the elements of the index pairs (x, y) whose irreps multiply to h.
std::vector<size_t> pair_extents(std::vector<int> const &x, std::vector<int> const &y) {
    std::vector<size_t> out(x.size(), 0);
    for (size_t h = 0; h < x.size(); ++h) {
        for (size_t p = 0; p < x.size(); ++p) {
            out[h] += static_cast<size_t>(x[p] * y[p ^ h]);
        }
    }
    return out;
}

std::vector<std::array<size_t, 3>> block_shapes(cg::passes::TiledExpansion::BlockReport const &r) {
    std::vector<std::array<size_t, 3>> out;
    for (size_t b = 0; b < r.blocks; ++b) {
        out.push_back({r.m[b], r.n[b], r.k[b]});
    }
    std::ranges::sort(out);
    return out;
}

std::vector<std::array<size_t, 3>> dpd_shapes(std::vector<size_t> const &m, std::vector<size_t> const &n, std::vector<size_t> const &k) {
    std::vector<std::array<size_t, 3>> out;
    for (size_t h = 0; h < m.size(); ++h) {
        out.push_back({m[h], n[h], k[h]});
    }
    std::ranges::sort(out);
    return out;
}

} // namespace

// The blocks are found from the tile pairs alone, and in an abelian group they are the pair
// irreps: one block per irrep, each complete, with the extents a DPD code's matrices have. The
// analysis changes nothing the pass emits.
TEST_CASE("TiledExpansion - tile pairs group into one block per pair irrep", "[ComputeGraph][Passes][Tiled]") {
    std::vector<int> const occ{2, 1, 1, 2};
    std::vector<int> const vir{2, 1, 2, 1};
    auto const             oo = pair_extents(occ, occ);
    auto const             vv = pair_extents(vir, vir);
    auto const             ov = pair_extents(occ, vir);

    auto const run = [&](auto const &capture, std::string_view a_spaces, std::string_view b_spaces, std::string_view c_spaces) {
        auto      A = symmetric4("A", a_spaces, occ, vir);
        auto      B = symmetric4("B", b_spaces, occ, vir);
        auto      C = symmetric4("C", c_spaces, occ, vir);
        cg::Graph graph("blocks");
        {
            cg::CaptureGuard const guard(graph);
            capture(C, A, B);
        }
        auto expansion =
            std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Never, cg::passes::FuseTiles::Never);
        cg::PassManager manager;
        manager.add(expansion);
        graph.apply(manager);
        REQUIRE(expansion->block_reports().size() == 1);
        auto const report = expansion->block_reports().front();
        // Analysis only: still one node per tile pair.
        CHECK(expansion->num_tile_nodes() == report.pairs);
        return report;
    };

    SECTION("particle ladder: rows ij, columns ab, contracted ef") {
        auto const r =
            run([](auto &C, auto const &A, auto const &B) { cg::einsum("ijab <- ijef ; abef", &C, A, B); }, "oovv", "vvvv", "oovv");
        CHECK(r.pairs == 4 * 4 * 4 * 4);
        CHECK(r.blocks == 4);
        CHECK(r.complete == 4);
        CHECK(block_shapes(r) == dpd_shapes(oo, vv, vv));
        CHECK(r.no_blocks.empty());
    }
    SECTION("ring: rows ia, columns jb, contracted kc, read out of storage order") {
        auto const r =
            run([](auto &C, auto const &A, auto const &B) { cg::einsum("ijab <- ikac ; kbjc", &C, A, B); }, "oovv", "ovov", "oovv");
        CHECK(r.blocks == 4);
        CHECK(r.complete == 4);
        CHECK(block_shapes(r) == dpd_shapes(ov, ov, ov));
    }
    SECTION("an index summed within one operand has no GEMM shape") {
        auto      A = symmetric4("A", "oovv", occ, vir);
        auto      B = symmetric4("B", "vvvv", occ, vir);
        auto      C = symmetric4("C", "oovv", occ, vir);
        cg::Graph graph("trace");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ijab <- ijef ; abeg", &C, A, B);
        }
        auto expansion =
            std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Never, cg::passes::FuseTiles::Never);
        cg::PassManager manager;
        manager.add(expansion);
        graph.apply(manager);
        REQUIRE(expansion->block_reports().size() == 1);
        auto const &r = expansion->block_reports().front();
        CHECK(r.blocks == 0);
        CHECK(r.no_blocks == "an index is summed within one operand");
    }
    SECTION("a block missing an allowed tile is incomplete") {
        // A file that leaves out a zero block: A's (i,j,e,f) = (0,1,2,3) tile, in pair irrep 1.
        auto      A = symmetric4("A", "oovv", occ, vir, {0, 1, 2, 3});
        auto      B = symmetric4("B", "vvvv", occ, vir);
        auto      C = symmetric4("C", "oovv", occ, vir);
        cg::Graph graph("hole");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ijab <- ijef ; abef", &C, A, B);
        }
        auto expansion =
            std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Never, cg::passes::FuseTiles::Never);
        cg::PassManager manager;
        manager.add(expansion);
        graph.apply(manager);
        REQUIRE(expansion->block_reports().size() == 1);
        auto const &r = expansion->block_reports().front();
        // The missing tile meets every B tile (a,b,2,3), one per column key of its block.
        CHECK(r.pairs == 4 * 4 * 4 * 4 - 4);
        CHECK(r.blocks == 4);
        CHECK(r.complete == 3);
    }
}

namespace {

/// A rank-4 tiled tensor as one dense tensor; absent tiles are zero.
Tensor<double, 4> dense4(TiledRuntimeTensor<double> const &t) {
    auto        out = create_zero_tensor<double>("dense", t.dim(0), t.dim(1), t.dim(2), t.dim(3));
    auto const &off = t.tile_offsets();
    for (auto const &[co, tile] : t.tiles()) {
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

/// Every element of every tile set to NaN, so a tile the lowering should write and does not shows.
void poison(TiledRuntimeTensor<double> &t) {
    for (auto &[co, tile] : t.tiles()) {
        for (size_t i = 0; i < tile.size(); ++i) {
            tile.data()[i] = std::numeric_limits<double>::quiet_NaN();
        }
    }
}

} // namespace

// Under Densify::Blocks each block of tile pairs is gathered into matrices, contracted by one GEMM
// and scattered back. The ladder's tiles are stored in their matrices' axis order and are copied
// as they are; the ring's are not, and are permuted on the way in and out.
TEST_CASE("TiledExpansion - Densify::Blocks lowers each block to one GEMM", "[ComputeGraph][Passes][Tiled]") {
    std::vector<int> const occ{2, 1, 1, 2};
    std::vector<int> const vir{2, 1, 2, 1};

    struct Term {
        std::string spec, a, b, c;
    };
    std::array<Term, 2> const terms{Term{"ijab <- ijef ; abef", "oovv", "vvvv", "oovv"},
                                    Term{"ijab <- ikac ; kbjc", "oovv", "ovov", "oovv"}};
    auto const               &term = terms[static_cast<size_t>(GENERATE(0, 1))];
    // Tiles absent from A: none, or one allowed tile, which leaves a hole in its block.
    bool const             hole      = GENERATE(false, true);
    std::vector<int> const leave_out = hole ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{};
    // The C prefactor: 0 overwrites whatever C held, including NaN; otherwise C accumulates.
    double const c_pf = GENERATE(0.0, 0.5);
    INFO(term.spec << ", A missing " << leave_out.size() << " coordinates, c_pf " << c_pf);

    auto const A = symmetric4("A", term.a, occ, vir, leave_out);
    auto const B = symmetric4("B", term.b, occ, vir);
    auto       C = symmetric4("C", term.c, occ, vir);
    if (c_pf == 0.0) {
        poison(C);
    }
    auto const c0 = dense4(C);

    cg::Graph graph("blocks");
    {
        cg::CaptureGuard const guard(graph);
        // Capture takes a literal spec, so each term is spelled here.
        if (term.spec == "ijab <- ijef ; abef") {
            cg::einsum("ijab <- ijef ; abef", c_pf, &C, 2.0, A, B);
        } else {
            cg::einsum("ijab <- ikac ; kbjc", c_pf, &C, 2.0, A, B);
        }
    }
    auto expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Blocks, cg::passes::FuseTiles::Never);
    cg::PassManager manager;
    manager.add(expansion);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);

    REQUIRE(expansion->block_reports().size() == 1);
    auto const &r = expansion->block_reports().front();
    CHECK(r.grouped == r.blocks);
    CHECK(r.blocks == occ.size());
    CHECK(expansion->num_blocks_grouped() == occ.size());
    // One GEMM per block and no tile contraction left.
    size_t einsums = 0;
    for (auto const &nd : graph.nodes()) {
        einsums += nd.kind == cg::OpKind::Einsum ? 1 : 0;
        CHECK_FALSE(nd.label.starts_with("tile_einsum"));
    }
    CHECK(einsums == occ.size());

    auto const expected = c_pf == 0.0 ? reference_einsum(term.spec, 2.0, dense4(A), dense4(B)) //
                                      : reference_einsum(term.spec, c_pf, c0, 2.0, dense4(A), dense4(B));
    for (int replay = 0; replay < 2; ++replay) {
        INFO("replay " << replay);
        if (replay == 1) {
            // Each replay starts from what C held before the first, so both check the same sum.
            auto const restore = symmetric4("C", term.c, occ, vir);
            for (auto &[co, tile] : C.tiles()) {
                auto const &from = restore.tiles().at(co);
                for (size_t i = 0; i < tile.size(); ++i) {
                    tile.data()[i] = c_pf == 0.0 ? std::numeric_limits<double>::quiet_NaN() : from.data()[i];
                }
            }
        }
        graph.execute();
        einsums::testing::require_tensors_close(dense4(C), expected);
    }
}

// Densify and block buffers are deferred intermediates: allocated before their gather, freed
// after their last reader. Whole-tensor densify holds the three dense buffers at its one einsum;
// the blocked lowering holds one block's three matrices at a time, the largest of which is the
// peak, where holding them all for the replay would be their sum.
TEST_CASE("TiledExpansion - densify and block buffers are held from their gather to their last reader", "[ComputeGraph][Passes][Tiled]") {
    std::vector<int> const occ{2, 1, 1, 2};
    std::vector<int> const vir{2, 1, 2, 1};
    auto const             mode = GENERATE(cg::passes::Densify::Always, cg::passes::Densify::Blocks);
    INFO((mode == cg::passes::Densify::Blocks ? "blocks" : "densified"));

    auto const A = symmetric4("A", "oovv", occ, vir);
    auto const B = symmetric4("B", "vvvv", occ, vir);
    auto       C = symmetric4("C", "oovv", occ, vir);
    poison(C);

    cg::Graph graph("buffer_lifetimes");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ijab <- ijef ; abef", 0.0, &C, 1.0, A, B);
    }
    auto            expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, mode, cg::passes::FuseTiles::Never);
    cg::PassManager manager;
    manager.add(expansion);
    manager.add(std::make_shared<cg::passes::Materialization>());
    manager.add(std::make_shared<cg::passes::FreeInsertion>(0));
    graph.apply(manager);

    REQUIRE(expansion->block_reports().size() == 1);
    auto const &r = expansion->block_reports().front();
    // Each tile of A, B and C sits in exactly one block, so the blocks' matrices together hold as
    // many elements as the three tiled tensors do.
    size_t largest = 0, tiles = 0;
    for (size_t b = 0; b < r.blocks; ++b) {
        size_t const bytes = (r.m[b] * r.k[b] + r.n[b] * r.k[b] + r.m[b] * r.n[b]) * sizeof(double);
        largest            = std::max(largest, bytes);
        tiles += bytes;
    }
    size_t const dense = (6 * 6 * 6 * 6 + 6 * 6 * 6 * 6 + 6 * 6 * 6 * 6) * sizeof(double);

    for (int replay = 0; replay < 2; ++replay) {
        INFO("replay " << replay);
        graph.execute();
        auto const &run = graph.last_run();
        CHECK(run.peak_bytes == (mode == cg::passes::Densify::Blocks ? largest : dense));
        // The tiles, held throughout; no buffer is.
        CHECK(run.resident_bytes == tiles);
        einsums::testing::require_tensors_close(dense4(C), reference_einsum("ijab <- ijef ; abef", dense4(A), dense4(B)));
        poison(C);
    }
}

namespace {

/// How many bytes the tiles of @p t hold.
std::uint64_t tile_bytes(TiledRuntimeTensor<double> const &t) {
    std::uint64_t bytes = 0;
    for (auto const &[co, tile] : t.tiles()) {
        bytes += tile.size() * sizeof(double);
    }
    return bytes;
}

bool is_lifecycle_node(cg::Node const &n) {
    return n.kind == cg::OpKind::Materialize || n.kind == cg::OpKind::Initialize || n.kind == cg::OpKind::Free;
}

} // namespace

// A tiled intermediate the graph declares is deferred and zeroed when materialized. Expansion used
// to allocate each of its tiles when it minted the tile, at pass time, so the whole intermediate was
// held from then until the first replay freed it tile by tile, and the memory planner could never
// place a tile. Each tile is now deferred and zeroed as the tensor is: allocated before its first
// writer, freed after its last reader (or placed in the planner's arena), and zeroed only when its
// first writer reads it. Arena storage is not zeroed, so under the default pipeline a tile whose
// first write accumulates gives a wrong answer without the zero.
TEST_CASE("TiledExpansion - a declared tiled intermediate is allocated and freed one tile at a time", "[ComputeGraph][Passes][Tiled]") {
    std::vector<int> const occ{2, 1, 1, 2};
    std::vector<int> const vir{2, 1, 2, 1};
    auto const             mode            = GENERATE(kPerTile, cg::passes::Densify::Blocks, cg::passes::Densify::Always);
    bool const             overwrite_first = GENERATE(true, false);
    bool const             full_pipeline   = GENERATE(false, true);
    INFO((full_pipeline ? "default pipeline" : "lifecycle passes only"));
    INFO((mode == kPerTile                      ? "per tile"
          : mode == cg::passes::Densify::Blocks ? "blocks"
                                                : "densified")
         << (overwrite_first ? ", W first overwritten" : ", W first accumulated into"));

    auto const Voooo = symmetric4("Voooo", "oooo", occ, vir);
    auto const Voovv = symmetric4("Voovv", "oovv", occ, vir);
    auto const T2    = symmetric4("T2", "oovv", occ, vir);
    auto       R     = symmetric4("R", "oovv", occ, vir);
    poison(R);

    cg::Graph graph("tiled_intermediate");
    auto     &W = graph.declare_zero_tiled_tensor<double>("W", std::vector<std::vector<int>>{occ, occ, occ, occ}, /*intermediate=*/true);
    {
        cg::CaptureGuard const guard(graph);
        if (overwrite_first) {
            cg::permute("klij <- klij", 0.0, &W, 1.0, Voooo);
        }
        cg::einsum("klij <- klef ; ijef", 1.0, &W, 0.5, Voovv, T2);
        cg::einsum("ijab <- klij ; klab", 0.0, &R, 1.0, W, T2);
    }
    auto const      expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, mode, kNoFuse);
    cg::PassManager manager;
    if (full_pipeline) {
        auto const defaults = cg::PassManager::create_default();
        for (auto const &pass : defaults.passes()) {
            if (pass->name() == "TiledExpansion") {
                manager.add(expansion);
            } else {
                manager.add(pass);
            }
        }
    } else {
        manager.add(expansion);
        manager.add(std::make_shared<cg::passes::Materialization>());
        manager.add(std::make_shared<cg::passes::FreeInsertion>(0));
    }
    graph.apply(manager);
    REQUIRE(expansion->num_expanded() == (overwrite_first ? 3U : 2U));

    // Each tile of W is materialized before the first node that touches it and freed after the last.
    REQUIRE_FALSE(W.tiles().empty());
    auto const &nodes = graph.nodes();
    for (auto const &[co, tile] : W.tiles()) {
        cg::TensorId const id = graph.find_tensor_id_by_ptr(&tile);
        REQUIRE(id != 0);
        INFO("W tile " << id);
        size_t materialize = nodes.size(), free = nodes.size(), first = nodes.size(), last = 0;
        bool   zeroed = false;
        for (size_t i = 0; i < nodes.size(); ++i) {
            auto const &n       = nodes[i];
            bool const  touches = std::ranges::find(n.inputs, id) != n.inputs.end() || std::ranges::find(n.outputs, id) != n.outputs.end();
            if (!touches) {
                continue;
            }
            if (n.kind == cg::OpKind::Materialize) {
                materialize = i;
            } else if (n.kind == cg::OpKind::Initialize) {
                zeroed = true;
            } else if (n.kind == cg::OpKind::Free) {
                free = i;
            } else if (!is_lifecycle_node(n)) {
                first = std::min(first, i);
                last  = std::max(last, i);
            }
        }
        REQUIRE(first < nodes.size());
        CHECK(materialize < first);
        // The default pipeline's memory planner places the tiles in its arena instead of freeing them.
        if (!full_pipeline) {
            CHECK(free > last);
            CHECK(free < nodes.size());
        }
        // Accumulated into first, a tile must start at zero; overwritten first per tile, it need not.
        if (!overwrite_first) {
            CHECK(zeroed);
        } else if (mode == kPerTile) {
            CHECK_FALSE(zeroed);
        }
    }

    auto const w0 =
        overwrite_first ? testing::reference_of(dense4(Voooo)) : testing::reference_of(create_zero_tensor<double>("zero", 6, 6, 6, 6));
    auto const W_ref = reference_einsum("klij <- klef ; ijef", 1.0, w0, 0.5, dense4(Voovv), dense4(T2));
    auto const R_ref = reference_einsum("ijab <- klij ; klab", W_ref, dense4(T2));
    for (int replay = 0; replay < 2; ++replay) {
        INFO("replay " << replay);
        graph.execute();
        // What the replay holds throughout is the caller's tensors it uses; no tile of W is among them.
        if (!full_pipeline) {
            CHECK(graph.last_run().resident_bytes ==
                  (overwrite_first ? tile_bytes(Voooo) : 0) + tile_bytes(Voovv) + tile_bytes(T2) + tile_bytes(R));
        }
        einsums::testing::require_tensors_close(dense4(R), R_ref);
        poison(R);
    }
}

// The elementwise executors read their destination: an axpy, fused or one tile at a time, adds into
// each tile. The first axpy into a declared tiled intermediate therefore needs each tile at zero on
// every replay, not holding the previous replay's sum or whatever the memory planner's arena held.
TEST_CASE("TiledExpansion - an axpy into a declared tiled intermediate starts from zero on every replay", "[ComputeGraph][Passes][Tiled]") {
    Grid const g{{3, 2, 3}, {2, 3}};
    auto const fuse          = GENERATE(kNoFuse, cg::passes::FuseTiles::Always);
    bool const full_pipeline = GENERATE(false, true);
    INFO((fuse == kNoFuse ? "one node per tile" : "fused") << (full_pipeline ? ", default pipeline" : ", lifecycle passes only"));
    auto X = make_tiled("X", g, full_coords(g));
    auto Y = make_tiled("Y", g, full_coords(g));
    fill_det(X, 1.0);

    cg::Graph graph("tiled_axpy");
    auto     &S = graph.declare_zero_tiled_tensor<double>("S", g, /*intermediate=*/true);
    {
        cg::CaptureGuard const guard(graph);
        cg::axpy(2.0, X, &S);
        cg::permute("ij <- ij", 0.0, &Y, 1.0, S);
    }
    auto const      expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, kPerTile, fuse);
    cg::PassManager manager;
    if (full_pipeline) {
        auto const defaults = cg::PassManager::create_default();
        for (auto const &pass : defaults.passes()) {
            if (pass->name() == "TiledExpansion") {
                manager.add(expansion);
            } else {
                manager.add(pass);
            }
        }
    } else {
        manager.add(expansion);
        manager.add(std::make_shared<cg::passes::Materialization>());
        manager.add(std::make_shared<cg::passes::FreeInsertion>(0));
    }
    graph.apply(manager);
    REQUIRE(expansion->num_expanded() == 2);

    auto const expected = reference_permute("ij <- ij", 0.0, create_zero_tensor<double>("zero", 8, 5), 2.0, to_dense(X, 8, 5));
    for (int replay = 0; replay < 3; ++replay) {
        INFO("replay " << replay);
        graph.execute();
        require_close(Y, expected, 8, 5);
    }
}

// When expansion declines the nodes on a declared tiled intermediate (here every one, over a node
// budget of one), the intermediate runs whole through the tiled executors and keeps the lifecycle
// it was declared with: materialized and zeroed before its first node, and freed after its last,
// with the tiles it holds kept across the free so the next replay finds the same tiles. The
// default pipeline leaves a tensor this small held rather than freed (FreeInsertion's floor), so
// there the zero alone is what gives the first write of each replay a zero to start from.
TEST_CASE("TiledExpansion - a declared tiled intermediate that is not expanded runs whole and starts each replay at zero",
          "[ComputeGraph][Passes][Tiled]") {
    std::vector<int> const occ{2, 1, 1, 2};
    std::vector<int> const vir{2, 1, 2, 1};
    bool const             overwrite_first = GENERATE(true, false);
    bool const             full_pipeline   = GENERATE(false, true);
    INFO((overwrite_first ? "W first overwritten" : "W first accumulated into")
         << (full_pipeline ? ", default pipeline" : ", lifecycle passes only"));

    auto const Voooo = symmetric4("Voooo", "oooo", occ, vir);
    auto const Voovv = symmetric4("Voovv", "oovv", occ, vir);
    auto const T2    = symmetric4("T2", "oovv", occ, vir);
    auto       R     = symmetric4("R", "oovv", occ, vir);
    poison(R);

    cg::Graph graph("tiled_intermediate_whole");
    auto     &W = graph.declare_zero_tiled_tensor<double>("W", std::vector<std::vector<int>>{occ, occ, occ, occ}, /*intermediate=*/true);
    {
        cg::CaptureGuard const guard(graph);
        if (overwrite_first) {
            cg::permute("klij <- klij", 0.0, &W, 1.0, Voooo);
        }
        cg::einsum("klij <- klef ; ijef", 1.0, &W, 0.5, Voovv, T2);
        cg::einsum("ijab <- klij ; klab", 0.0, &R, 1.0, W, T2);
    }
    auto const      expansion = std::make_shared<cg::passes::TiledExpansion>(1, -1.0, kPerTile, kNoFuse);
    cg::PassManager manager;
    if (full_pipeline) {
        auto const defaults = cg::PassManager::create_default();
        for (auto const &pass : defaults.passes()) {
            if (pass->name() == "TiledExpansion") {
                manager.add(expansion);
            } else {
                manager.add(pass);
            }
        }
    } else {
        manager.add(expansion);
        manager.add(std::make_shared<cg::passes::Materialization>());
        manager.add(std::make_shared<cg::passes::FreeInsertion>(0));
    }
    graph.apply(manager);
    REQUIRE(expansion->num_expanded() == 0);

    // W is one handle, materialized and zeroed before the first node on it and freed after the last.
    cg::TensorId const id = graph.find_tensor_id_by_ptr(&W);
    REQUIRE(id != 0);
    auto const &nodes       = graph.nodes();
    size_t      materialize = nodes.size(), zero = nodes.size(), free = nodes.size(), first = nodes.size(), last = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto const &n = nodes[i];
        if (std::ranges::find(n.inputs, id) == n.inputs.end() && std::ranges::find(n.outputs, id) == n.outputs.end()) {
            continue;
        }
        if (n.kind == cg::OpKind::Materialize) {
            materialize = i;
        } else if (n.kind == cg::OpKind::Initialize) {
            zero = i;
        } else if (n.kind == cg::OpKind::Free) {
            free = i;
        } else {
            first = std::min(first, i);
            last  = std::max(last, i);
        }
    }
    REQUIRE(first < nodes.size());
    CHECK(materialize < first);
    CHECK(zero < first);
    if (!full_pipeline) {
        CHECK(free > last);
        CHECK(free < nodes.size());
    }

    auto const w0 =
        overwrite_first ? testing::reference_of(dense4(Voooo)) : testing::reference_of(create_zero_tensor<double>("zero", 6, 6, 6, 6));
    auto const W_ref = reference_einsum("klij <- klef ; ijef", 1.0, w0, 0.5, dense4(Voovv), dense4(T2));
    auto const R_ref = reference_einsum("ijab <- klij ; klab", W_ref, dense4(T2));
    for (int replay = 0; replay < 2; ++replay) {
        INFO("replay " << replay);
        graph.execute();
        einsums::testing::require_tensors_close(dense4(R), R_ref);
        poison(R);
        // Freed after its last reader, W holds no storage between replays, and keeps its tiles.
        CHECK_FALSE(W.tiles().empty());
        if (!full_pipeline) {
            CHECK(std::ranges::none_of(W.tiles(), [](auto const &kv) { return kv.second.is_materialized(); }));
        }
    }
}

namespace {

/// A cost model in which a GEMM costs its flops at 1 GFLOP/s, memory nothing, every call @p call_us
/// and every buffer allocated @p alloc_us: the expected choices of the tests below follow from the
/// arithmetic by hand.
cg::CostModel calls_at(double call_us, double alloc_us = 0.0) {
    auto model                          = cg::CostModel::flop_count();
    model.cpu.kernel_launch_overhead_us = call_us;
    model.cpu.alloc_overhead_us         = alloc_us;
    return model;
}

} // namespace

// Densify::Auto prices one node per tile pair, one GEMM per block, and the whole contraction
// densified, and takes the cheapest. On the C2v ladder the four blocks hold 5.904 us of arithmetic
// whichever way they run, and densifying costs 93.312 us of it; a pair pays one call, a block four
// (two gathers, its GEMM, a scatter), the densified contraction four. With calls free the pairs
// tie the blocks and stay as they are; at 1 us a call the 256 pairs cost 261.9 us against 21.9 us
// as blocks and 97.3 us densified; at 30 us the densified 213.3 us beats the blocks' 485.9 us.
// Densifying pays three nodes beyond its GEMM, so at 6.5 us a call it costs 119.3 us against the
// blocks' 109.9 us (priced as one call it would win at 99.8 us). A tile pair writes into a tile that
// exists and pays no allocation, so at 1 us a call and 1000 us an allocation the pairs' 261.9 us
// beat the blocks, which allocate three buffers each, and the densified contraction, which
// allocates three (charged one per pair, the pairs would lose to densifying).
TEST_CASE("TiledExpansion - Densify::Auto chooses among per tile, blocks and densified", "[ComputeGraph][Passes][Tiled]") {
    std::vector<int> const occ{2, 1, 1, 2};
    std::vector<int> const vir{2, 1, 2, 1};

    struct Expect {
        double call_us;
        double alloc_us;
        size_t grouped;
        size_t densified;
        size_t tile_einsums;
    };
    std::array<Expect, 5> const cases{Expect{0.0, 0.0, 0, 0, 256}, Expect{1.0, 0.0, 4, 0, 0}, Expect{30.0, 0.0, 0, 1, 0},
                                      Expect{6.5, 0.0, 4, 0, 0}, Expect{1.0, 1000.0, 0, 0, 256}};
    auto const                 &want = cases[static_cast<size_t>(GENERATE(0, 1, 2, 3, 4))];
    INFO("call " << want.call_us << " us, allocation " << want.alloc_us << " us");

    auto const A = symmetric4("A", "oovv", occ, vir);
    auto const B = symmetric4("B", "vvvv", occ, vir);
    auto       C = symmetric4("C", "oovv", occ, vir);
    poison(C);

    cg::Graph graph("auto_choice");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ijab <- ijef ; abef", 0.0, &C, 1.0, A, B);
    }
    auto expansion = std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Auto, cg::passes::FuseTiles::Never,
                                                                  calls_at(want.call_us, want.alloc_us));
    cg::PassManager manager;
    manager.add(expansion);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);

    REQUIRE(expansion->block_reports().size() == 1);
    auto const &r = expansion->block_reports().front();
    CHECK(r.grouped == want.grouped);
    CHECK(expansion->num_blocks_grouped() == want.grouped);
    CHECK(expansion->num_densified() == want.densified);
    CHECK(std::ranges::count_if(graph.nodes(), [](cg::Node const &n) { return n.label.starts_with("tile_einsum"); }) ==
          static_cast<std::ptrdiff_t>(want.tile_einsums));

    graph.execute();
    einsums::testing::require_tensors_close(dense4(C), reference_einsum("ijab <- ijef ; abef", dense4(A), dense4(B)));
}

// One contraction can run some blocks as GEMMs and leave others per tile. A and B hold the 2 x 2
// tiles of their top-left corner and the lone tile (2,2), so the pairs form an eight-pair block and a
// one-pair block. Stored jk, B is laid out as its matrix is, columns by contracted index, and at 1 us
// a call the eight pairs cost 16 + 8 us against 16 + 4 us grouped, and the lone pair 2 + 1 us
// against 2 + 4 us: 23 us mixed, against 27 us per tile and 58 us densified. Stored kj, each of the
// block's four B tiles costs a permute call on its way in, so the block ties its pairs at 24 us and
// stays per tile.
TEST_CASE("TiledExpansion - Densify::Auto groups the blocks that pay and leaves the rest per tile", "[ComputeGraph][Passes][Tiled]") {
    Grid const                          g{{10, 10, 10}, {10, 10, 10}};
    std::vector<std::vector<int>> const stored{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}};
    auto                                A = make_tiled("A", g, stored);
    auto                                B = make_tiled("B", g, stored);
    auto                                C = make_tiled("C", g, {});
    fill_det(A, 1.0);
    fill_det(B, 2.0);
    bool const kj = GENERATE(false, true);
    INFO("B stored " << (kj ? "kj" : "jk"));

    cg::Graph graph("mixed");
    {
        cg::CaptureGuard const guard(graph);
        if (kj) {
            cg::einsum("ij <- ik ; kj", &C, A, B);
        } else {
            cg::einsum("ij <- ik ; jk", &C, A, B);
        }
    }
    auto expansion =
        std::make_shared<cg::passes::TiledExpansion>(1 << 20, -1.0, cg::passes::Densify::Auto, cg::passes::FuseTiles::Never, calls_at(1.0));
    cg::PassManager manager;
    manager.add(expansion);
    manager.add(std::make_shared<cg::passes::Materialization>());
    graph.apply(manager);

    REQUIRE(expansion->block_reports().size() == 1);
    auto const &r = expansion->block_reports().front();
    CHECK(r.blocks == 2);
    CHECK(r.grouped == (kj ? 0 : 1));
    CHECK(expansion->num_densified() == 0);
    CHECK(std::ranges::count_if(graph.nodes(), [](cg::Node const &n) { return n.label.starts_with("block_einsum"); }) == (kj ? 0 : 1));
    CHECK(std::ranges::count_if(graph.nodes(), [](cg::Node const &n) { return n.label.starts_with("tile_einsum"); }) == (kj ? 9 : 1));

    for (int replay = 0; replay < 2; ++replay) {
        INFO("replay " << replay);
        graph.execute();
        require_close(C, reference_einsum(kj ? "ij <- ik ; kj" : "ij <- ik ; jk", to_dense(A, 30, 30), to_dense(B, 30, 30)), 30, 30);
    }
}
