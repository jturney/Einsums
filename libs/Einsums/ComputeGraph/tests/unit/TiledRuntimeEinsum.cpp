//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Coverage: cg::einsum over TiledRuntimeTensor operands. The whole
// tiled tensor becomes a graph operand; the contraction walks the tile grid and
// composes dense per-tile einsums. Tests cover eager + captured execution, the
// non-symmetric (off-diagonal/rectangular) sparsity with infer-and-create
// output tiles, and the tile-partition alignment guard.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Passes/DeadNodeElimination.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

using Grid = std::vector<std::vector<int>>;

// Fill every grid tile of a 2-D tiled tensor from a global (row, col) function.
template <typename V, typename F>
void fill_tiled(TiledRuntimeTensor<V> &T, F &&f) {
    auto const &off = T.tile_offsets();
    auto const &sz  = T.tile_sizes();
    for (int ti = 0; ti < static_cast<int>(sz[0].size()); ++ti) {
        for (int tj = 0; tj < static_cast<int>(sz[1].size()); ++tj) {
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

// Reconstruct a dense R×C matrix from a 2-D tiled tensor (absent tiles read 0).
template <typename V>
std::vector<std::vector<V>> gather(TiledRuntimeTensor<V> const &T, int R, int C) {
    std::vector<std::vector<V>> M(R, std::vector<V>(C, V{}));
    auto const                 &off = T.tile_offsets();
    auto const                 &sz  = T.tile_sizes();
    for (auto const &[coord, tile] : T.tiles()) {
        int const ti = coord[0];
        int const tj = coord[1];
        for (int lr = 0; lr < sz[0][ti]; ++lr) {
            for (int lc = 0; lc < sz[1][tj]; ++lc) {
                M[off[0][ti] + lr][off[1][tj] + lc] = tile(std::vector<size_t>{static_cast<size_t>(lr), static_cast<size_t>(lc)});
            }
        }
    }
    return M;
}

/// Within 100 epsilon of @p want, relative to it and absolute near zero, for any element type.
template <typename V>
bool close_to(V got, V want) {
    return std::abs(got - want) <= 100.0 * std::numeric_limits<RemoveComplexT<V>>::epsilon() * (1.0 + std::abs(want));
}

/// The global coordinates of every element of a tile, visited in order: @p f(local, global).
template <typename F>
void for_each_tile_element(std::vector<int> const &coord, std::vector<std::vector<int>> const &sizes,
                           std::vector<std::vector<int>> const &offsets, F &&f) {
    size_t const        rank = coord.size();
    std::vector<size_t> local(rank, 0);
    std::vector<size_t> global(rank);
    for (size_t ax = 0; ax < rank; ++ax) {
        if (sizes[ax][coord[ax]] == 0) {
            return;
        }
    }
    while (true) {
        for (size_t ax = 0; ax < rank; ++ax) {
            global[ax] = static_cast<size_t>(offsets[ax][coord[ax]]) + local[ax];
        }
        f(local, global);
        size_t ax = rank;
        while (ax > 0) {
            --ax;
            if (++local[ax] < static_cast<size_t>(sizes[ax][coord[ax]])) {
                break;
            }
            local[ax] = 0;
            if (ax == 0) {
                return;
            }
        }
        if (rank == 0) {
            return;
        }
    }
}

/// A tiled tensor of any rank as a dense one; absent tiles read zero.
template <typename V>
RuntimeTensor<V> densify(TiledRuntimeTensor<V> const &T) {
    std::vector<size_t> dims;
    for (auto const &part : T.tile_sizes()) {
        size_t n = 0;
        for (int const p : part) {
            n += static_cast<size_t>(p);
        }
        dims.push_back(n);
    }
    RuntimeTensor<V> D("D", dims);
    D.zero();
    for (auto const &[coord, tile] : T.tiles()) {
        for_each_tile_element(coord, T.tile_sizes(), T.tile_offsets(),
                              [&](std::vector<size_t> const &local, std::vector<size_t> const &global) { D(global) = tile(local); });
    }
    return D;
}

/// Store every tile of @p T whose irreps (one per axis, irrep = tile index) multiply to the totally
/// symmetric one (XOR, as in an abelian point group), filled from a deterministic global function.
template <typename V>
void fill_symmetric(TiledRuntimeTensor<V> &T, int nirrep, double seed) {
    size_t const     rank = T.tile_sizes().size();
    std::vector<int> coord(rank, 0);
    while (true) {
        int x = 0;
        for (int const h : coord) {
            x ^= h;
        }
        if (x == 0) {
            auto &tile = T.tile(coord);
            tile.materialize();
            for_each_tile_element(coord, T.tile_sizes(), T.tile_offsets(),
                                  [&](std::vector<size_t> const &local, std::vector<size_t> const &g) {
                                      double v = seed;
                                      for (size_t ax = 0; ax < g.size(); ++ax) {
                                          v += (0.37 + 0.11 * static_cast<double>(ax)) * static_cast<double>(g[ax]);
                                      }
                                      tile(local) = testing::prefactor<V>(std::sin(v), std::cos(1.7 * v));
                                  });
        }
        size_t ax = rank;
        while (ax > 0) {
            --ax;
            if (++coord[ax] < nirrep) {
                break;
            }
            coord[ax] = 0;
            if (ax == 0) {
                return;
            }
        }
    }
}

/// The set of stored tile coordinates.
template <typename V>
std::set<std::vector<int>> tile_set(TiledRuntimeTensor<V> const &T) {
    std::set<std::vector<int>> out;
    for (auto const &[coord, tile] : T.tiles()) {
        out.insert(coord);
    }
    return out;
}

/// Every element of @p got within tolerance of @p want.
template <typename V>
bool all_close(RuntimeTensor<V> const &got, RuntimeTensor<V> const &want) {
    V const *g = got.data();
    V const *w = want.data();
    for (size_t e = 0; e < want.size(); ++e) {
        if (!close_to<V>(g[e], w[e])) {
            return false;
        }
    }
    return got.size() == want.size();
}

} // namespace

TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - tiled einsum GEMM (eager) matches dense", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    // i:{1,2}=3, k:{2,1}=3, j:{1,1}=2 ; contracted k partition matches in A and B.
    TiledRuntimeTensor<T> A("A", Grid{{1, 2}, {2, 1}});
    TiledRuntimeTensor<T> B("B", Grid{{2, 1}, {1, 1}});
    TiledRuntimeTensor<T> C("C", Grid{{1, 2}, {1, 1}});

    auto af = [](int r, int c) { return testing::prefactor<T>(1.0 + 3 * r + c, 0.5 * r - c); };
    auto bf = [](int r, int c) { return testing::prefactor<T>(0.5 + r - 2 * c, 1.0 - 0.25 * r); };
    fill_tiled(A, af);
    fill_tiled(B, bf);

    cg::einsum("ik;kj->ij", &C, A, B); // eager (c_pf=0, ab_pf=1)

    auto Cg = gather(C, 3, 2);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            T expected{};
            for (int k = 0; k < 3; ++k) {
                expected += af(i, k) * bf(k, j);
            }
            REQUIRE(close_to<T>(Cg[i][j], expected));
        }
    }
    // Infer-and-create: every output grid cell received a contribution.
    REQUIRE(C.num_filled_tiles() == 4);
}

TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - tiled einsum GEMM inside a captured graph", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    TiledRuntimeTensor<T> A("A", Grid{{1, 2}, {2, 1}});
    TiledRuntimeTensor<T> B("B", Grid{{2, 1}, {1, 1}});
    TiledRuntimeTensor<T> C("C", Grid{{1, 2}, {1, 1}});

    auto af = [](int r, int c) { return testing::prefactor<T>(2.0 - r + 0.25 * c, 0.75 * c - 0.5); };
    auto bf = [](int r, int c) { return testing::prefactor<T>(1.0 + 0.5 * r * c, r - 0.5 * c); };
    fill_tiled(A, af); // inputs must be materialized before execute
    fill_tiled(B, bf);

    cg::Graph g("tiled_gemm");
    {
        cg::CaptureGuard const guard(g);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    g.execute();

    auto Cg = gather(C, 3, 2);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            T expected{};
            for (int k = 0; k < 3; ++k) {
                expected += af(i, k) * bf(k, j);
            }
            REQUIRE(close_to<T>(Cg[i][j], expected));
        }
    }
}

TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - sparse inputs: missing tiles contribute zero", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    TiledRuntimeTensor<T> A("A", Grid{{1, 2}, {2, 1}});
    TiledRuntimeTensor<T> B("B", Grid{{2, 1}, {1, 1}});
    TiledRuntimeTensor<T> C("C", Grid{{1, 2}, {1, 1}});

    auto af = [](int r, int c) { return testing::prefactor<T>(1.0 + 3 * r + c, 0.5 * r - c); };
    auto bf = [](int r, int c) { return testing::prefactor<T>(0.5 + r - 2 * c, 1.0 - 0.25 * r); };

    // Populate only a subset of A's tiles (off-diagonal/rectangular pattern):
    // present: (0,0)=1x2, (1,1)=2x1.  Absent: (0,1), (1,0).
    auto const &asz  = A.tile_sizes();
    auto const &aoff = A.tile_offsets();
    for (std::vector<int> coord : {std::vector<int>{0, 0}, std::vector<int>{1, 1}}) {
        auto &tile = A.tile(coord);
        tile.materialize();
        for (int lr = 0; lr < asz[0][coord[0]]; ++lr) {
            for (int lc = 0; lc < asz[1][coord[1]]; ++lc) {
                tile(std::vector<size_t>{static_cast<size_t>(lr), static_cast<size_t>(lc)}) =
                    af(aoff[0][coord[0]] + lr, aoff[1][coord[1]] + lc);
            }
        }
    }
    fill_tiled(B, bf);

    cg::einsum("ik;kj->ij", &C, A, B);

    // Reference: A is zero wherever its tile is absent.
    auto a_present = [](int i, int k) { return (i == 0 && k < 2) || (i >= 1 && k >= 2); };
    auto Cg        = gather(C, 3, 2);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            T expected{};
            for (int k = 0; k < 3; ++k) {
                if (a_present(i, k)) {
                    expected += af(i, k) * bf(k, j);
                }
            }
            REQUIRE(close_to<T>(Cg[i][j], expected));
        }
    }
}

TEST_CASE("TiledRuntimeTensor - misaligned contracted partition throws", "[ComputeGraph][TiledRuntime]") {
    TiledRuntimeTensor<double> A("A", Grid{{1, 2}, {2, 1}}); // k partition {2,1}
    TiledRuntimeTensor<double> B("B", Grid{{1, 2}, {1, 1}}); // k partition {1,2}, mismatch
    TiledRuntimeTensor<double> C("C", Grid{{1, 2}, {1, 1}});

    fill_tiled(A, [](int, int) { return 1.0; });
    fill_tiled(B, [](int, int) { return 1.0; });

    REQUIRE_THROWS(cg::einsum("ik;kj->ij", &C, A, B));
}

TEST_CASE("TiledRuntimeTensor - accumulating tiled einsum in a loop is not hoisted", "[ComputeGraph][TiledRuntime]") {
    // C += A*B with A and B loop-invariant: the CCSD residual shape. A tiled
    // einsum is an OpKind::Custom node carrying a TiledEinsumDescriptor, so
    // LoopInvariantHoisting cannot read its destination prefactor the way it
    // reads a dense EinsumDescriptor's, and its inputs are {A,B} by the same
    // descriptor-driven convention the dense einsum uses. Both self-modifying
    // checks therefore miss it, and the accumulation gets hoisted out of the
    // loop to run once.
    //
    // Compared differentially against the identical dense loop so the test does
    // not encode add_loop's iteration semantics.
    auto af = [](int r, int c) { return 1.0 + 0.5 * r - 0.25 * c; };
    auto bf = [](int r, int c) { return 0.75 - 0.5 * r + c; };

    auto build_loop = [](cg::Graph &g, auto &A, auto &B, auto &C) {
        auto                  &body = g.add_loop("loop", 4, [](size_t iter) { return iter < 3; });
        cg::CaptureGuard const guard(body);
        cg::einsum("ik;kj->ij", 1.0, &C, 1.0, A, B); // C += A*B
    };

    // Dense oracle: OpKind::Einsum with a nonzero c_prefactor, which
    // reads_destination() already recognizes.
    Tensor<double, 2> Ad("Ad", 3, 3);
    Tensor<double, 2> Bd("Bd", 3, 2);
    Tensor<double, 2> Cd("Cd", 3, 2);
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            Ad(i, k) = af(i, k);
        }
    }
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 2; ++j) {
            Bd(k, j) = bf(k, j);
        }
    }
    Cd.zero();
    cg::Graph gd("dense_accum_loop");
    build_loop(gd, Ad, Bd, Cd);
    auto [dense_modified, dense_pass] = gd.apply<cg::passes::LoopInvariantHoisting>();
    CHECK(dense_pass.num_hoisted() == 0);
    gd.execute();

    // One pass of A*B at (0,0), to confirm the loop ran more than once.
    double single = 0.0;
    for (int k = 0; k < 3; ++k) {
        single += af(0, k) * bf(k, 0);
    }
    REQUIRE(std::abs(Cd(0, 0) - single) > 1e-12);

    TiledRuntimeTensor<double> At("At", Grid{{1, 2}, {2, 1}});
    TiledRuntimeTensor<double> Bt("Bt", Grid{{2, 1}, {1, 1}});
    TiledRuntimeTensor<double> Ct("Ct", Grid{{1, 2}, {1, 1}});
    fill_tiled(At, af);
    fill_tiled(Bt, bf);
    fill_tiled(Ct, [](int, int) { return 0.0; });
    cg::Graph gt("tiled_accum_loop");
    build_loop(gt, At, Bt, Ct);
    auto [tiled_modified, tiled_pass] = gt.apply<cg::passes::LoopInvariantHoisting>();
    REQUIRE(tiled_pass.num_hoisted() == 0);
    gt.execute();

    auto Ctg = gather(Ct, 3, 2);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            REQUIRE(std::abs(Ctg[i][j] - Cd(i, j)) < 1e-12);
        }
    }
}

// An irrep with no orbitals of a kind (water has no occupied A2) leaves tiles with zero extent. A pair
// of stored tiles that touches one contributes nothing, and the contraction skips its dense call; but
// it still decides the output's tile structure, which TiledExpansion reproduces, so the C tile it
// reaches must exist all the same.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - zero-extent tiles: output tiles still created, values match", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    TiledRuntimeTensor<T> A("A", Grid{{2, 0}, {1, 0, 2}}); // i: second block empty; k: middle block empty
    TiledRuntimeTensor<T> B("B", Grid{{1, 0, 2}, {0, 2}}); // j: first block empty
    TiledRuntimeTensor<T> C("C", Grid{{2, 0}, {0, 2}});
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 3; ++k) {
            A.tile({i, k}).materialize();
        }
    }
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 2; ++j) {
            B.tile({k, j}).materialize();
        }
    }
    for (auto &[coord, tile] : A.tiles()) {
        for (size_t e = 0; e < tile.size(); ++e) {
            tile.data()[e] = testing::prefactor<T>(0.5 + static_cast<double>(e), -0.25 * static_cast<double>(e));
        }
    }
    for (auto &[coord, tile] : B.tiles()) {
        for (size_t e = 0; e < tile.size(); ++e) {
            tile.data()[e] = testing::prefactor<T>(1.0 - 0.3 * static_cast<double>(e), 0.1 * static_cast<double>(e));
        }
    }

    cg::einsum("ik;kj->ij", &C, A, B);

    // Every (i, j) block is reached by some stored pair, the empty ones included.
    REQUIRE(C.num_filled_tiles() == 4);
    einsums::testing::require_tensors_close(densify(C), testing::reference_einsum("ij <- ik ; kj", densify(A), densify(B)));
}

// The CCSD ring term over symmetry-blocked operands, with an irrep that holds no occupied orbitals:
// pairs of stored tiles meet on the letters A and B share (m and e), and each C tile accumulates its
// contributions in the order the full grid walk gave them.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - symmetry-blocked rank-4 contraction matches a dense reference",
                        "[ComputeGraph][TiledRuntime]", testing::AllScalarTypes) {
    using T = TestType;
    std::vector<int> const occ{2, 0, 1, 1};
    std::vector<int> const vir{3, 2, 1, 2};
    TiledRuntimeTensor<T>  t2("t2", Grid{occ, occ, vir, vir}); // i m a e
    TiledRuntimeTensor<T>  W("W", Grid{occ, vir, vir, occ});   // m b e j
    TiledRuntimeTensor<T>  R("R", Grid{occ, occ, vir, vir});   // i j a b
    fill_symmetric(t2, 4, 0.1);
    fill_symmetric(W, 4, -0.4);
    fill_symmetric(R, 4, 0.7);
    RuntimeTensor<T> want = densify(R);

    cg::einsum("ijab <- imae ; mbej", T{0.5}, &R, T{2.0}, t2, W);

    einsums::testing::require_tensors_close(
        densify(R), testing::reference_einsum("ijab <- imae ; mbej", T{0.5}, want, T{2.0}, densify(t2), densify(W)));
    // R's stored tiles were all symmetry-allowed, and every contribution lands on one.
    for (auto const &coord : tile_set(R)) {
        REQUIRE((coord[0] ^ coord[1] ^ coord[2] ^ coord[3]) == 0);
    }
}

// An outer product shares no letter between A and B, so every stored A tile meets every stored B tile.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - tiled outer product pairs every stored tile", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    TiledRuntimeTensor<T> a("a", Grid{{2, 1, 3}});
    TiledRuntimeTensor<T> b("b", Grid{{1, 2}});
    TiledRuntimeTensor<T> C("C", Grid{{2, 1, 3}, {1, 2}});
    for (int t : {0, 2}) { // block 1 of a absent
        a.tile({t}).materialize();
    }
    b.tile({0}).materialize();
    b.tile({1}).materialize();
    for (auto *x : {&a, &b}) {
        for (auto &[coord, tile] : x->tiles()) {
            for (size_t e = 0; e < tile.size(); ++e) {
                tile.data()[e] = testing::prefactor<T>(1.0 + static_cast<double>(e) + coord[0], 0.5 * coord[0]);
            }
        }
    }

    cg::einsum("ij <- i ; j", &C, a, b);

    REQUIRE(tile_set(C) == std::set<std::vector<int>>{{0, 0}, {0, 1}, {2, 0}, {2, 1}});
    einsums::testing::require_tensors_close(densify(C), testing::reference_einsum("ij <- i ; j", densify(a), densify(b)));
}

namespace {

/// Occupied and virtual spaces over the irreps of an MO axis with @p nmo orbitals and @p nocc
/// occupied per irrep.
std::pair<IndexSpace, IndexSpace> occ_vir(std::vector<int> const &nmo, std::vector<int> const &nocc) {
    std::vector<std::pair<int, int>> o, v;
    for (size_t h = 0; h < nmo.size(); ++h) {
        o.emplace_back(0, nocc[h]);
        v.emplace_back(nocc[h], nmo[h]);
    }
    return {IndexSpace(o), IndexSpace(v)};
}

/// The view's blocks, copied into a tiled tensor of their own on the same grid.
template <typename V>
TiledRuntimeTensor<V> copy_of(TiledRuntimeTensorView<V> &view) {
    TiledRuntimeTensor<V>         out("copy", view.tile_sizes());
    std::vector<std::vector<int>> offsets(view.tile_sizes().size());
    for (size_t ax = 0; ax < offsets.size(); ++ax) {
        int at = 0;
        for (int const n : view.tile_sizes()[ax]) {
            offsets[ax].push_back(at);
            at += n;
        }
    }
    for (auto const &[coord, parent_tile] : view.parent().tiles()) {
        RuntimeTensorView<V> src  = view.tile_view(coord);
        auto                &tile = out.tile(coord);
        tile.materialize();
        for_each_tile_element(coord, view.tile_sizes(), offsets,
                              [&](std::vector<size_t> const &local, std::vector<size_t> const &) { tile(local) = src(local); });
    }
    return out;
}

} // namespace

// A pycc port slices irrep-blocked integrals by orbital space, as pycc slices ERI[v, v, v, v]. A view
// operand reads the parent's tiles cut to its spaces, on the parent's grid, so the contraction pairs
// the same tiles a copy of those blocks would. Not bit for bit: a view's tile is a strided slice of
// the parent's, and the dense kernel it takes may sum in another order than a contiguous copy's.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - a view operand contracts as a copy of its blocks", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);

    TiledRuntimeTensor<T> ERI("ERI", Grid{nmo, nmo, nmo, nmo});
    fill_symmetric(ERI, 4, 0.3);
    TiledRuntimeTensor<T> t2("t2", Grid{nocc, nocc, vir, vir});
    fill_symmetric(t2, 4, -0.2);

    auto                  vvvv     = ERI.view({v, v, v, v});
    TiledRuntimeTensor<T> eri_vvvv = copy_of(vvvv);

    TiledRuntimeTensor<T> by_view("by_view", Grid{nocc, nocc, vir, vir});
    TiledRuntimeTensor<T> by_copy("by_copy", Grid{nocc, nocc, vir, vir});
    cg::einsum("ijab <- ijef ; abef", T{0}, &by_view, T{0.5}, t2, vvvv);
    cg::einsum("ijab <- ijef ; abef", T{0}, &by_copy, T{0.5}, t2, eri_vvvv);

    REQUIRE(tile_set(by_view) == tile_set(by_copy));
    REQUIRE(all_close(densify(by_view), densify(by_copy)));
    einsums::testing::require_tensors_close(densify(by_view),
                                            testing::reference_einsum("ijab <- ijef ; abef", T{0.5}, densify(t2), densify(eri_vvvv)));
}

// Through a view, C is scaled and written only within the view's sub-blocks: the parent's other
// elements keep their values, and an absent parent tile the contraction reaches is created whole,
// zero outside the view's slice.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - a view output touches only its sub-blocks", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    std::vector<int> const nmo{3, 2};
    std::vector<int> const nocc{1, 1};
    auto const [o, v] = occ_vir(nmo, nocc);

    TiledRuntimeTensor<T> A("A", Grid{{1, 1}, {2, 1}}); // i (occ), e (vir)
    TiledRuntimeTensor<T> B("B", Grid{{2, 1}, {2, 1}}); // e (vir), a (vir)
    fill_symmetric(A, 2, 0.4);
    fill_symmetric(B, 2, -0.6);

    // The MO-span output stores only its (0, 0) tile, filled everywhere with 3.
    TiledRuntimeTensor<T> F("F", Grid{nmo, nmo});
    auto                 &f00 = F.tile({0, 0});
    f00.materialize();
    f00.set_all(T{3});
    auto ov = F.view({o, v});

    cg::einsum("ia <- ie ; ea", T{0.5}, &ov, T{1}, A, B);

    // Both diagonal blocks are reached; (1, 1) did not exist and is created.
    REQUIRE(tile_set(F) == std::set<std::vector<int>>{{0, 0}, {1, 1}});
    RuntimeTensor<T> prior("prior", std::vector<size_t>{2, 3});
    prior.zero();
    prior(std::vector<size_t>{0, 0}) = T{3}; // F(0, 1) and F(0, 2): irrep 0's o x v block, filled with 3
    prior(std::vector<size_t>{0, 1}) = T{3};
    auto const want                  = testing::reference_einsum("ia <- ie ; ea", T{0.5}, prior, T{1}, densify(A), densify(B));
    // The view's sub-blocks hold the result.
    RuntimeTensor<T> got("got", std::vector<size_t>{2, 3});
    got.zero();
    for (int h = 0; h < 2; ++h) {
        RuntimeTensorView<T> slice = ov.tile_view({h, h});
        for (size_t r = 0; r < slice.dim(0); ++r) {
            for (size_t c = 0; c < slice.dim(1); ++c) {
                got(std::vector<size_t>{static_cast<size_t>(h) + r, (h == 0 ? 0 : 2) + c}) = slice(std::vector<size_t>{r, c});
            }
        }
    }
    einsums::testing::require_tensors_close(got, want);
    // Outside them, F(0, 0) of irrep 0 and the o x o, v x o, v x v elements keep their 3.
    REQUIRE(f00(std::vector<size_t>{0, 0}) == T{3});
    REQUIRE(f00(std::vector<size_t>{1, 1}) == T{3});
    REQUIRE(f00(std::vector<size_t>{2, 2}) == T{3});
    REQUIRE(f00(std::vector<size_t>{1, 0}) == T{3});
    // The created tile is zero outside its o x v slice.
    auto const &f11 = F.tile({1, 1});
    REQUIRE(f11(std::vector<size_t>{0, 0}) == T{0});
    REQUIRE(f11(std::vector<size_t>{1, 0}) == T{0});
    REQUIRE(f11(std::vector<size_t>{1, 1}) == T{0});
}

// Captured, a view is a copy: a view operand's slices are copied into a graph-owned tiled tensor,
// and a view output is contracted into one and copied back into its parent's slices, so the graph
// holds only whole tiled tensors. Replayed, raw or optimized, it must give what the eager calls give,
// accumulation included: c_pf scales the view's sub-blocks on every replay and nothing else.
TEST_CASE("TiledRuntimeTensor - view operands inside a captured graph match the eager calls", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);

    auto const build = [&](char const *tag) {
        struct Operands {
            TiledRuntimeTensor<double> ERI, t2, R2, F, A, B;
        };
        Operands ops{TiledRuntimeTensor<double>(std::string("ERI") + tag, Grid{nmo, nmo, nmo, nmo}),
                     TiledRuntimeTensor<double>(std::string("t2") + tag, Grid{nocc, nocc, vir, vir}),
                     TiledRuntimeTensor<double>(std::string("R2") + tag, Grid{nocc, nocc, vir, vir}),
                     TiledRuntimeTensor<double>(std::string("F") + tag, Grid{nmo, nmo}),
                     TiledRuntimeTensor<double>(std::string("A") + tag, Grid{nocc, vir}),
                     TiledRuntimeTensor<double>(std::string("B") + tag, Grid{vir, vir})};
        fill_symmetric(ops.ERI, 4, 0.3);
        fill_symmetric(ops.t2, 4, -0.2);
        fill_symmetric(ops.R2, 4, 0.6);
        fill_symmetric(ops.F, 4, 0.9);
        fill_symmetric(ops.A, 4, 0.4);
        fill_symmetric(ops.B, 4, -0.6);
        return ops;
    };

    // The eager reference: both contractions, twice.
    auto ref = build("_ref");
    for (int replay = 0; replay < 2; ++replay) {
        auto vvvv = ref.ERI.view({v, v, v, v});
        auto ov   = ref.F.view({o, v});
        cg::einsum("ijab <- ijef ; abef", 0.5, &ref.R2, 1.0, ref.t2, vvvv);
        cg::einsum("ia <- ie ; ea", 0.5, &ov, 1.0, ref.A, ref.B);
    }

    for (bool const optimize : {false, true}) {
        auto      ops = build(optimize ? "_opt" : "_raw");
        cg::Graph graph(optimize ? "views_opt" : "views_raw");
        {
            cg::CaptureGuard const guard(graph);
            auto                   vvvv = ops.ERI.view({v, v, v, v});
            auto                   ov   = ops.F.view({o, v});
            cg::einsum("ijab <- ijef ; abef", 0.5, &ops.R2, 1.0, ops.t2, vvvv);
            cg::einsum("ia <- ie ; ea", 0.5, &ov, 1.0, ops.A, ops.B);
        }
        if (optimize) {
            graph.optimize();
        }
        graph.execute();
        graph.execute();
        INFO("optimized: " << optimize);
        REQUIRE(all_close(densify(ops.R2), densify(ref.R2)));
        REQUIRE(all_close(densify(ops.F), densify(ref.F))); // the view's slices and everything outside them
        REQUIRE(tile_set(ops.F) == tile_set(ref.F));
    }
}

// A captured view copy is a tiled node, and a tiled node records no descriptor a saved graph can
// rebuild, so saving refuses it as it refuses every tiled node.
TEST_CASE("TiledRuntimeTensor - a graph holding a tiled view copy refuses to save", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{3, 2};
    std::vector<int> const nocc{1, 1};
    auto const [o, v] = occ_vir(nmo, nocc);
    TiledRuntimeTensor<double> M("M", Grid{nmo, nmo});
    fill_symmetric(M, 2, 0.1);
    TiledRuntimeTensor<double> C("C", Grid{nocc, nocc});
    cg::Graph                  graph("view_save");
    {
        cg::CaptureGuard const guard(graph);
        auto                   ov = M.view({o, v});
        cg::einsum("ij <- ia ; ja", &C, ov, ov);
    }
    REQUIRE_FALSE(graph.serializability_report().empty());
}

// An eager tiled einsum chooses between running each pair of stored tiles and densifying (gather A
// and B, contract once, add the result into C's tiles), priced by the shared cost model as
// TiledExpansion prices a captured one. Both lowerings must create the same output tiles and agree
// to rounding, whatever the operands' sparsity and C's prior tiles.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - per-tile and densified lowerings agree", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    std::vector<int> const occ{2, 0, 1, 1};
    std::vector<int> const vir{3, 2, 1, 2};
    TiledRuntimeTensor<T>  t2("t2", Grid{occ, occ, vir, vir});
    TiledRuntimeTensor<T>  W("W", Grid{occ, vir, vir, occ});
    fill_symmetric(t2, 4, 0.1);
    fill_symmetric(W, 4, -0.4);
    auto const parsed = cg::detail::parse_einsum_cached("ijab <- imae ; mbej");

    std::set<std::vector<int>> tiles_by[2];
    RuntimeTensor<T>           result_by[2];
    for (int mode = 0; mode < 2; ++mode) {
        TiledRuntimeTensor<T> R("R", Grid{occ, occ, vir, vir});
        // A prior tile the contraction reaches, and one it does not (absent occupied block on i).
        R.tile({0, 0, 0, 0}).materialize();
        R.tile({0, 0, 0, 0}).set_all(T{2});
        R.tile({1, 1, 0, 0}).materialize();
        R.tile({1, 1, 0, 0}).set_all(T{5});
        RuntimeTensor<T> want     = densify(R);
        auto const       lowering = mode == 0 ? cg::detail::TiledLowering::PerTile : cg::detail::TiledLowering::Densify;
        cg::detail::tiled_runtime_einsum<T>(*parsed, T{0.5}, &R, T{2.0}, t2, W, lowering);
        REQUIRE(std::string(cg::detail::last_tiled_lowering()) == (mode == 0 ? "per_tile" : "densified"));

        einsums::testing::require_tensors_close(
            densify(R), testing::reference_einsum("ijab <- imae ; mbej", T{0.5}, want, T{2.0}, densify(t2), densify(W)));
        tiles_by[mode]  = tile_set(R);
        result_by[mode] = densify(R);
    }
    REQUIRE(tiles_by[0] == tiles_by[1]);
    REQUIRE(all_close(result_by[1], result_by[0]));
}

// A view operand and a view output take the densified lowering too: A reads through the view's
// slices, and the result is added only into the view's sub-blocks of C's parent.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - densified lowering reads and writes through views", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T = TestType;
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);
    TiledRuntimeTensor<T> ERI("ERI", Grid{nmo, nmo, nmo, nmo});
    fill_symmetric(ERI, 4, 0.3);
    TiledRuntimeTensor<T> t2("t2", Grid{nocc, nocc, vir, vir});
    fill_symmetric(t2, 4, -0.2);
    auto       vvvv   = ERI.view({v, v, v, v});
    auto const parsed = cg::detail::parse_einsum_cached("ijab <- ijef ; abef");

    TiledRuntimeTensor<T> per_tile("per_tile", Grid{nocc, nocc, vir, vir});
    TiledRuntimeTensor<T> dense("dense", Grid{nocc, nocc, vir, vir});
    cg::detail::tiled_runtime_einsum<T>(*parsed, T{0}, &per_tile, T{0.5}, t2, vvvv, cg::detail::TiledLowering::PerTile);
    cg::detail::tiled_runtime_einsum<T>(*parsed, T{0}, &dense, T{0.5}, t2, vvvv, cg::detail::TiledLowering::Densify);
    REQUIRE(tile_set(per_tile) == tile_set(dense));
    REQUIRE(all_close(densify(dense), densify(per_tile)));

    // Writing through F[o, v] densified leaves F's other elements untouched.
    TiledRuntimeTensor<T> F("F", Grid{nmo, nmo});
    fill_symmetric(F, 4, 0.9);
    RuntimeTensor<T> const before = densify(F);
    TiledRuntimeTensor<T>  A("A", Grid{nocc, vir});
    TiledRuntimeTensor<T>  B("B", Grid{vir, vir});
    fill_symmetric(A, 4, 0.4);
    fill_symmetric(B, 4, -0.6);
    auto       ov = F.view({o, v});
    auto const p2 = cg::detail::parse_einsum_cached("ia <- ie ; ea");
    cg::detail::tiled_runtime_einsum<T>(*p2, T{1}, &ov, T{1}, A, B, cg::detail::TiledLowering::Densify);
    RuntimeTensor<T> const after = densify(F);
    // Rows are the MO index; an occupied row of irrep h is offset(h) + [0, nocc[h]), a virtual column
    // offset(h) + [nocc[h], nmo[h]).
    std::vector<int> off{0};
    for (int const n : nmo) {
        off.push_back(off.back() + n);
    }
    auto const in_ov = [&](size_t r, size_t c) {
        for (size_t h = 0; h < nmo.size(); ++h) {
            if (static_cast<int>(r) >= off[h] && static_cast<int>(r) < off[h] + nocc[h]) {
                for (size_t g = 0; g < nmo.size(); ++g) {
                    if (static_cast<int>(c) >= off[g] + nocc[g] && static_cast<int>(c) < off[g + 1]) {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    size_t const n = static_cast<size_t>(off.back());
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) {
            if (!in_ov(r, c)) {
                REQUIRE(after(std::vector<size_t>{r, c}) == before(std::vector<size_t>{r, c}));
            }
        }
    }
}

// Auto prices both lowerings with the machine's cost model, so only choices with a margin no machine
// closes are pinned: a CCD-style contraction over many tiny irrep tiles makes hundreds of calls that
// one small dense contraction replaces, and four large block-diagonal tiles would densify into 64
// times their arithmetic.
TEST_CASE("TiledRuntimeTensor - automatic lowering densifies tiny tiles and keeps large sparse ones", "[ComputeGraph][TiledRuntime]") {
    {
        std::vector<int> const     occ{3, 0, 1, 1};
        std::vector<int> const     vir{8, 2, 3, 6};
        TiledRuntimeTensor<double> t2("t2", Grid{occ, occ, vir, vir});
        TiledRuntimeTensor<double> W("W", Grid{occ, vir, vir, occ});
        TiledRuntimeTensor<double> R("R", Grid{occ, occ, vir, vir});
        fill_symmetric(t2, 4, 0.1);
        fill_symmetric(W, 4, -0.4);
        cg::einsum("ijab <- imae ; mbej", &R, t2, W);
        REQUIRE(std::string(cg::detail::last_tiled_lowering()) == "densified");
    }
    {
        std::vector<int> const     blocks{128, 128, 128, 128};
        TiledRuntimeTensor<double> A("A", Grid{blocks, blocks});
        TiledRuntimeTensor<double> B("B", Grid{blocks, blocks});
        TiledRuntimeTensor<double> C("C", Grid{blocks, blocks});
        for (int h = 0; h < 4; ++h) {
            A.tile({h, h}).materialize();
            A.tile({h, h}).set_all(1.0);
            B.tile({h, h}).materialize();
            B.tile({h, h}).set_all(0.5);
        }
        cg::einsum("ij <- ik ; kj", &C, A, B);
        REQUIRE(std::string(cg::detail::last_tiled_lowering()) == "per_tile");
        REQUIRE(C.num_filled_tiles() == 4);
        REQUIRE(C.tile({2, 2})(std::vector<size_t>{3, 5}) == Catch::Approx(64.0));
    }
}

// A repeated eager contraction replays a remembered plan: the pairs, the output tiles they reach and
// the dense buffers, keyed on the spec, the partitions and which tiles A and B store. Nothing the plan
// keeps may go stale: new values on the same tiles, a tile added between calls, and a NaN in one call
// followed by finite data must each give exactly what a first call would.
TEST_CASE("TiledRuntimeTensor - a remembered densified plan never serves stale data", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const     occ{3, 0, 1, 1};
    std::vector<int> const     vir{8, 2, 3, 6};
    TiledRuntimeTensor<double> t2("t2", Grid{occ, occ, vir, vir});
    TiledRuntimeTensor<double> W("W", Grid{occ, vir, vir, occ});
    fill_symmetric(t2, 4, 0.1);
    fill_symmetric(W, 4, -0.4);

    auto const run = [&](double c_pf) {
        TiledRuntimeTensor<double> R("R", Grid{occ, occ, vir, vir});
        fill_symmetric(R, 4, 0.7);
        RuntimeTensor<double> want = densify(R);
        cg::einsum("ijab <- imae ; mbej", c_pf, &R, 1.0, t2, W);
        REQUIRE(std::string(cg::detail::last_tiled_lowering()) == "densified");
        einsums::testing::require_tensors_close(densify(R),
                                                testing::reference_einsum("ijab <- imae ; mbej", c_pf, want, 1.0, densify(t2), densify(W)));
    };

    run(0.5); // plans
    run(0.5); // replays

    SECTION("new values on the same tiles") {
        fill_symmetric(t2, 4, 0.9);
        fill_symmetric(W, 4, 0.3);
        run(1.0);
    }
    SECTION("a tile added to A") {
        // A symmetry-forbidden block: it changes which pairs contribute, so the plan must too.
        auto &extra = t2.tile({0, 0, 0, 1});
        extra.materialize();
        extra.set_all(0.25);
        run(0.5);
    }
    SECTION("a NaN in one call does not reach the next") {
        auto        &tile                     = t2.tile({0, 0, 0, 0});
        double const kept                     = tile(std::vector<size_t>{0, 0, 0, 0});
        tile(std::vector<size_t>{0, 0, 0, 0}) = std::numeric_limits<double>::quiet_NaN();
        TiledRuntimeTensor<double> R("R", Grid{occ, occ, vir, vir});
        cg::einsum("ijab <- imae ; mbej", &R, t2, W);
        tile(std::vector<size_t>{0, 0, 0, 0}) = kept;
        run(0.0);
    }
}

// Two views of one parent with the same extents select different elements; they share a plan's key,
// so the plan must read through whichever view the call passes.
TEST_CASE("TiledRuntimeTensor - views sharing a plan read their own slices", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{6, 2, 4, 4};
    std::vector<int> const nocc{3, 1, 2, 2}; // occupied and virtual extents equal in every irrep
    auto const [o, v] = occ_vir(nmo, nocc);
    TiledRuntimeTensor<double> M("M", Grid{nmo, nmo});
    fill_symmetric(M, 4, 0.2);
    TiledRuntimeTensor<double> X("X", Grid{nocc, nocc});
    fill_symmetric(X, 4, -0.3);

    for (auto const &[first, second] : {std::pair{o, v}, std::pair{v, o}, std::pair{o, v}}) {
        auto                       slice = M.view({first, second});
        TiledRuntimeTensor<double> C("C", Grid{nocc, nocc});
        cg::einsum("ij <- ik ; kj", &C, X, slice);

        // The slice as a dense matrix, read element by element through the view.
        RuntimeTensor<double> dense_slice("slice", std::vector<size_t>{8, 8});
        dense_slice.zero();
        std::vector<int> off{0};
        for (int const n : nocc) {
            off.push_back(off.back() + n);
        }
        for (int h = 0; h < 4; ++h) {
            if (!slice.has_tile({h, h})) {
                continue;
            }
            RuntimeTensorView<double> b = slice.tile_view({h, h});
            for (size_t r = 0; r < b.dim(0); ++r) {
                for (size_t c = 0; c < b.dim(1); ++c) {
                    dense_slice(std::vector<size_t>{off[h] + r, off[h] + c}) = b(std::vector<size_t>{r, c});
                }
            }
        }
        einsums::testing::require_tensors_close(densify(C), testing::reference_einsum("ij <- ik ; kj", densify(X), dense_slice));
    }
}

// TiledExpansion lowers a view copy to one node per tile, reading the whole parent tile and copying
// its slice, so a parent touched only through views expands like any tiled tensor instead of
// stranding every contraction on it. Both lowerings of the contraction must then reproduce the eager
// calls, replay after replay.
TEST_CASE("TiledRuntimeTensor - TiledExpansion lowers view copies per tile", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);

    for (auto const mode : {cg::passes::Densify::Never, cg::passes::Densify::Always}) {
        TiledRuntimeTensor<double> ERI("ERI", Grid{nmo, nmo, nmo, nmo}), t2("t2", Grid{nocc, nocc, vir, vir}),
            R2("R2", Grid{nocc, nocc, vir, vir}), F("F", Grid{nmo, nmo}), A("A", Grid{nocc, vir}), B("B", Grid{vir, vir});
        TiledRuntimeTensor<double> R2_ref("R2r", Grid{nocc, nocc, vir, vir}), F_ref("Fr", Grid{nmo, nmo});
        fill_symmetric(ERI, 4, 0.3);
        fill_symmetric(t2, 4, -0.2);
        fill_symmetric(A, 4, 0.4);
        fill_symmetric(B, 4, -0.6);
        fill_symmetric(R2, 4, 0.6);
        fill_symmetric(R2_ref, 4, 0.6);
        fill_symmetric(F, 4, 0.9);
        fill_symmetric(F_ref, 4, 0.9);

        for (int replay = 0; replay < 2; ++replay) {
            auto vvvv = ERI.view({v, v, v, v});
            auto ov   = F_ref.view({o, v});
            cg::einsum("ijab <- ijef ; abef", 0.5, &R2_ref, 1.0, t2, vvvv);
            cg::einsum("ia <- ie ; ea", 0.5, &ov, 1.0, A, B);
        }

        cg::Graph graph("views_expand");
        {
            cg::CaptureGuard const guard(graph);
            auto                   vvvv = ERI.view({v, v, v, v});
            auto                   ov   = F.view({o, v});
            cg::einsum("ijab <- ijef ; abef", 0.5, &R2, 1.0, t2, vvvv);
            cg::einsum("ia <- ie ; ea", 0.5, &ov, 1.0, A, B);
        }
        cg::PassManager pm;
        pm.add(std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, mode, cg::passes::FuseTiles::Never));
        pm.add(std::make_shared<cg::passes::Materialization>());
        REQUIRE(graph.apply(pm));

        size_t copies_in = 0, copies_out = 0;
        for (auto const &nd : graph.nodes()) {
            INFO("node: " << nd.label);
            REQUIRE_FALSE(nd.label.starts_with("tiled view copy"));
            REQUIRE_FALSE(nd.label.starts_with("tiled einsum"));
            copies_in += nd.label.starts_with("tile_view_copy_in") ? 1 : 0;
            copies_out += nd.label.starts_with("tile_view_copy_out") ? 1 : 0;
        }
        CHECK(copies_in > 0);
        CHECK(copies_out > 0);

        graph.execute();
        graph.execute();
        INFO("densify: " << (mode == cg::passes::Densify::Always));
        REQUIRE(all_close(densify(R2), densify(R2_ref)));
        REQUIRE(all_close(densify(F), densify(F_ref)));
        REQUIRE(tile_set(F) == tile_set(F_ref));
    }
}

// Two contractions read the same slices of P, and P is scaled between them. The second must see the
// scaled values: capture may share one copy of a slice only while nothing writes the parent, and a
// densified gather may read the parent in place of a copy only when nothing writes it between the
// copy and the gather. Checked raw and fully optimized, replayed twice, against the eager calls.
TEST_CASE("TiledRuntimeTensor - a write to the parent between two view reads is seen by the second", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);

    auto const run = [&](cg::Graph *graph, bool optimize) {
        TiledRuntimeTensor<double> P("P", Grid{nmo, nmo}), X("X", Grid{nocc, nocc}), C1("C1", Grid{nocc, vir}), C2("C2", Grid{nocc, vir});
        fill_symmetric(P, 4, 0.5);
        fill_symmetric(X, 4, -0.3);
        auto const body = [&] {
            auto ov = P.view({o, v});
            cg::einsum("ia <- ij ; ja", &C1, X, ov);
            cg::scale(2.0, &P);
            auto ov2 = P.view({o, v});
            cg::einsum("ia <- ij ; ja", &C2, X, ov2);
        };
        if (graph == nullptr) {
            body();
            body();
        } else {
            {
                cg::CaptureGuard const guard(*graph);
                body();
            }
            if (optimize) {
                graph->optimize();
            }
            graph->execute();
            graph->execute();
        }
        return std::pair{densify(C1), densify(C2)};
    };

    auto const [want1, want2] = run(nullptr, false);
    for (bool const optimize : {false, true}) {
        cg::Graph graph(optimize ? "parent_write_opt" : "parent_write_raw");
        auto const [got1, got2] = run(&graph, optimize);
        INFO("optimized: " << optimize);
        REQUIRE(all_close(got1, want1));
        REQUIRE(all_close(got2, want2));
    }
}

// A densified contraction reading a view gathers the parent's slices directly, so the view's copy
// has no reader left and dead-node elimination removes it; ERI[o, o, v, v] read under two names is
// one copy, not two, wherever a copy survives.
TEST_CASE("TiledRuntimeTensor - densified view reads leave no copy behind", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);
    TiledRuntimeTensor<double> ERI("ERI", Grid{nmo, nmo, nmo, nmo}), t2("t2", Grid{nocc, nocc, vir, vir});
    TiledRuntimeTensor<double> F1("F1", Grid{vir, vir}), F2("F2", Grid{vir, vir});
    TiledRuntimeTensor<double> F1_ref("F1r", Grid{vir, vir}), F2_ref("F2r", Grid{vir, vir});
    fill_symmetric(ERI, 4, 0.3);
    fill_symmetric(t2, 4, -0.2);
    {
        auto oovv = ERI.view({o, o, v, v});
        cg::einsum("ae <- mnaf ; mnef", &F1_ref, t2, oovv);
        cg::einsum("ae <- mnaf ; mnef", 2.0, &F2_ref, 1.0, t2, oovv);
    }

    cg::Graph graph("dead_copies");
    {
        cg::CaptureGuard const guard(graph);
        auto                   oovv_a = ERI.view({o, o, v, v});
        auto                   oovv_b = ERI.view({o, o, v, v}); // the same block under a second name
        cg::einsum("ae <- mnaf ; mnef", &F1, t2, oovv_a);
        cg::einsum("ae <- mnaf ; mnef", 2.0, &F2, 1.0, t2, oovv_b);
    }
    size_t captured_copies = 0;
    for (auto const &nd : graph.nodes()) {
        captured_copies += nd.label.starts_with("tiled view copy") ? 1 : 0;
    }
    CHECK(captured_copies == 1);

    cg::PassManager pm;
    pm.add(std::make_shared<cg::passes::TiledExpansion>(4096, -1.0, cg::passes::Densify::Always, cg::passes::FuseTiles::Never));
    pm.add(std::make_shared<cg::passes::DeadNodeElimination>());
    pm.add(std::make_shared<cg::passes::Materialization>());
    REQUIRE(graph.apply(pm));
    for (auto const &nd : graph.nodes()) {
        INFO("node: " << nd.label);
        CHECK_FALSE(nd.label.starts_with("tile_view_copy"));
    }
    graph.execute();
    REQUIRE(all_close(densify(F1), densify(F1_ref)));
    REQUIRE(all_close(densify(F2), densify(F2_ref)));
}

// In a captured CC loop the integrals do not change, so the copies of their view slices are loop
// invariant: LoopInvariantHoisting lifts them out of the loop body and they run once, not once per
// iteration. The accumulation itself stays in the loop.
TEST_CASE("TiledRuntimeTensor - copies of a constant view are hoisted out of a captured loop", "[ComputeGraph][TiledRuntime]") {
    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);
    TiledRuntimeTensor<double> ERI("ERI", Grid{nmo, nmo, nmo, nmo}), t2("t2", Grid{nocc, nocc, vir, vir});
    TiledRuntimeTensor<double> R2("R2", Grid{nocc, nocc, vir, vir}), R2_ref("R2r", Grid{nocc, nocc, vir, vir});
    fill_symmetric(ERI, 4, 0.3);
    fill_symmetric(t2, 4, -0.2);
    fill_symmetric(R2, 4, 0.6);
    fill_symmetric(R2_ref, 4, 0.6);
    for (int iter = 0; iter < 3; ++iter) {
        auto vvvv = ERI.view({v, v, v, v});
        cg::einsum("ijab <- ijef ; abef", 1.0, &R2_ref, 0.5, t2, vvvv);
    }

    cg::Graph graph("hoisted_views");
    {
        auto                  &body = graph.add_loop("cc", 3, [](size_t iter) { return iter < 3; });
        cg::CaptureGuard const guard(body);
        auto                   vvvv = ERI.view({v, v, v, v});
        cg::einsum("ijab <- ijef ; abef", 1.0, &R2, 0.5, t2, vvvv);
    }
    graph.optimize();
    size_t hoisted = 0;
    for (auto const &nd : graph.nodes()) {
        hoisted += nd.label.starts_with("tile_view_copy") || nd.label.starts_with("tile_gather") ? 1 : 0;
    }
    CHECK(hoisted > 0);
    graph.execute();
    REQUIRE(all_close(densify(R2), densify(R2_ref)));
}

// ── Permutation operators, full reductions, and a dense reduction output ──────────────────────────
//
// The data is blocked as point-group symmetry blocks it: four irreps with XOR as their product, as in
// C2v, a tile stored only where the irreps of its coordinates multiply to the totally symmetric one,
// and an irrep with no orbitals in a space left out of that space's grid, so a tile's position along
// an axis is not its irrep.

namespace {

/// One axis of a symmetry-blocked tensor: the irrep of each tile along it, and the tile's extent.
struct IrrepAxis {
    std::vector<int> irreps;
    std::vector<int> sizes;
};

IrrepAxis const kOcc{.irreps = {0, 2, 3}, .sizes = {2, 1, 1}};       // no occupied orbital in irrep 1
IrrepAxis const kVir{.irreps = {0, 1, 2, 3}, .sizes = {3, 2, 1, 2}}; // every irrep has a virtual

/// A tiled tensor over @p axes holding every totally symmetric tile, filled with values from @p seed.
template <typename T>
TiledRuntimeTensor<T> symmetric_tensor(std::string const &name, std::vector<IrrepAxis> const &axes, unsigned seed) {
    Grid grid;
    for (auto const &ax : axes) {
        grid.push_back(ax.sizes);
    }
    TiledRuntimeTensor<T>                  out(name, grid);
    std::mt19937                           rng(seed);
    std::uniform_real_distribution<double> value(-1.0, 1.0);

    std::vector<int> coord(axes.size(), 0);
    while (true) {
        int product = 0;
        for (size_t ax = 0; ax < axes.size(); ++ax) {
            product ^= axes[ax].irreps[static_cast<size_t>(coord[ax])];
        }
        if (product == 0) {
            auto &tile = out.tile(coord);
            tile.materialize();
            T *data = tile.data();
            for (size_t e = 0; e < tile.size(); ++e) {
                double const re = value(rng);
                data[e]         = testing::prefactor<T>(re, value(rng));
            }
        }
        size_t ax = axes.size();
        while (ax > 0) {
            --ax;
            if (++coord[ax] < static_cast<int>(axes[ax].sizes.size())) {
                break;
            }
            coord[ax] = 0;
            if (ax == 0) {
                return out;
            }
        }
    }
}

/// True when no node of @p graph is still an unlowered tiled einsum (of one operand or two) or permute:
/// TiledExpansion expanded every one rather than declining.
bool fully_expanded(cg::Graph const &graph) {
    for (auto const &nd : graph.nodes()) {
        if (nd.op_data.holds<cg::TiledEinsumDescriptor>() || nd.op_data.holds<cg::TiledUnaryEinsumDescriptor>() ||
            nd.op_data.holds<cg::TiledPermuteDescriptor>()) {
            UNSCOPED_INFO("left unexpanded: " << nd.label);
            return false;
        }
    }
    return true;
}

/// One term of an expanded permutation operator, spelled independently of the library's expansion:
/// the term adds sign * base into C with C's letters taken in the order @p c.
struct Term {
    char const *c;
    double      sign;
};

/// The dense expected value of ``C = c_pf C0 + ab_pf P(A B)``: the contraction without the operator,
/// then each term's signed permute of it, the first carrying c_pf.
template <typename T, typename C0, typename A, typename B>
auto operator_reference(char const *base_spec, char const *c_letters, std::vector<Term> const &terms, T c_pf, C0 const &c0, T ab_pf,
                        A const &a, B const &b) {
    auto const base = testing::reference_einsum(base_spec, ab_pf, a, b);
    auto       want = testing::reference_permute(fmt::format("{} <- {}", terms[0].c, c_letters), c_pf, c0,
                                                 testing::prefactor<T>(terms[0].sign, 0.0), base);
    for (size_t t = 1; t < terms.size(); ++t) {
        want = testing::reference_permute(fmt::format("{} <- {}", terms[t].c, c_letters), T{1}, want,
                                          testing::prefactor<T>(terms[t].sign, 0.0), base);
    }
    return want;
}

} // namespace

// A permutation operator on a tiled einsum expands as the dense engine expands it: the contraction
// once, then one signed permute per term, the output prefactor applied once. Each term writes the
// output tile at the permuted coordinate. Eager, and captured under the default pipeline with every
// piece lowered by TiledExpansion.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - permutation operators on a tiled einsum", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T          = TestType;
    T const ab_pf    = testing::prefactor<T>(0.75, 0.25);
    auto    c_pf_val = GENERATE(0.0, 1.0);
    T const c_pf     = testing::prefactor<T>(c_pf_val, 0.0);
    bool    captured = GENERATE(false, true);
    INFO("c_pf " << c_pf_val << (captured ? ", captured" : ", eager"));

    auto const check = [&](char const *spec, char const *base_spec, char const *c_letters, std::vector<Term> const &terms,
                           TiledRuntimeTensor<T> const &A, TiledRuntimeTensor<T> const &B, TiledRuntimeTensor<T> &C) {
        INFO(spec);
        auto const c0   = densify(C);
        auto const want = operator_reference<T>(base_spec, c_letters, terms, c_pf, c0, ab_pf, densify(A), densify(B));
        if (captured) {
            cg::Graph graph("operators");
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum(cg::EinsumFormatString(std::string_view{spec}), c_pf, &C, ab_pf, A, B);
            }
            graph.optimize();
            CHECK(fully_expanded(graph));
            graph.execute();
        } else {
            cg::einsum(cg::EinsumFormatString(std::string_view{spec}), c_pf, &C, ab_pf, A, B);
        }
        einsums::testing::require_tensors_close(densify(C), want);
    };

    SECTION("P(i/j)") {
        auto A = symmetric_tensor<T>("A", {kOcc, kOcc, kVir, kVir}, 1);
        auto B = symmetric_tensor<T>("B", {kOcc, kOcc}, 2);
        auto C = symmetric_tensor<T>("C", {kOcc, kOcc, kVir, kVir}, 3);
        check("i,j,a,b <- P(i/j) i,m,a,b ; m,j", "ijab <- imab ; mj", "ijab", {{"ijab", 1.0}, {"jiab", -1.0}}, A, B, C);
    }
    SECTION("P(i/j) P(a/b)") {
        auto A = symmetric_tensor<T>("A", {kOcc, kOcc, kVir, kVir}, 4);
        auto B = symmetric_tensor<T>("B", {kOcc, kOcc}, 5);
        auto C = symmetric_tensor<T>("C", {kOcc, kOcc, kVir, kVir}, 6);
        check("i,j,a,b <- P(i/j) P(a/b) i,m,a,b ; m,j", "ijab <- imab ; mj", "ijab",
              {{"ijab", 1.0}, {"jiab", -1.0}, {"ijba", -1.0}, {"jiba", 1.0}}, A, B, C);
    }
    SECTION("P(i/jk)") {
        // P(i/jk) = 1 - (ij) - (ik).
        auto A = symmetric_tensor<T>("A", {kOcc, kOcc, kOcc, kVir}, 7);
        auto B = symmetric_tensor<T>("B", {kOcc, kOcc}, 8);
        auto C = symmetric_tensor<T>("C", {kOcc, kOcc, kOcc, kVir}, 9);
        check("i,j,k,a <- P(i/jk) i,j,m,a ; m,k", "ijka <- ijma ; mk", "ijka", {{"ijka", 1.0}, {"jika", -1.0}, {"kjia", -1.0}}, A, B, C);
    }
}

// The same expansion on a tiled permute: every term reads the input, so the terms add into the
// output directly, the first carrying beta.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - a permutation operator on a tiled permute", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T          = TestType;
    T const alpha    = testing::prefactor<T>(-0.5, 0.25);
    T const beta     = testing::prefactor<T>(GENERATE(0.0, 1.0), 0.0);
    bool    captured = GENERATE(false, true);

    auto       A    = symmetric_tensor<T>("A", {kVir, kOcc, kVir, kOcc}, 10); // a i b j
    auto       C    = symmetric_tensor<T>("C", {kOcc, kOcc, kVir, kVir}, 11); // i j a b
    auto const c0   = densify(C);
    auto const a    = densify(A);
    auto       want = testing::reference_permute("ijab <- aibj", beta, c0, alpha, a);
    want            = testing::reference_permute("jiab <- aibj", T{1}, want, -alpha, a);

    if (captured) {
        cg::Graph graph("permute operator");
        {
            cg::CaptureGuard const guard(graph);
            cg::permute("i,j,a,b <- P(i/j) a,i,b,j", beta, &C, alpha, A);
        }
        graph.optimize();
        CHECK(fully_expanded(graph));
        graph.execute();
    } else {
        cg::permute("i,j,a,b <- P(i/j) a,i,b,j", beta, &C, alpha, A);
    }
    einsums::testing::require_tensors_close(densify(C), want);
}

// A full reduction of tiled operands writes a dense one-element output: the sum over pairs of tiles
// that meet on every shared letter, so the operands may list their letters in different orders, and
// the output prefactor applied once. A poisoned output shows that c_pf = 0 overwrites it.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - a full reduction into a dense scalar", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T          = TestType;
    T const ab_pf    = testing::prefactor<T>(0.5, -0.25);
    auto    c_pf_val = GENERATE(0.0, 1.0);
    T const c_pf     = testing::prefactor<T>(c_pf_val, 0.0);
    bool    captured = GENERATE(false, true);
    INFO("c_pf " << c_pf_val << (captured ? ", captured" : ", eager"));

    auto const T2  = symmetric_tensor<T>("T2", {kOcc, kOcc, kVir, kVir}, 12); // i j a b
    auto const ERI = symmetric_tensor<T>("ERI", {kOcc, kOcc, kVir, kVir}, 13);
    auto const L   = symmetric_tensor<T>("L", {kVir, kVir, kOcc, kOcc}, 14); // a b i j

    // a_dense and b_dense are the operands as dense tensors, for the reference.
    auto const run = [&](char const *spec, char const *ref_spec, auto &E, auto const &A, auto const &B, RuntimeTensor<T> const &a_dense,
                         RuntimeTensor<T> const &b_dense) {
        INFO(spec);
        // Poison: a reduction that scaled the output by zero instead of overwriting it would keep it.
        E.data()[0]     = c_pf_val == 0.0 ? testing::prefactor<T>(1e30, 0.0) : testing::prefactor<T>(0.25, 0.5);
        auto const want = testing::reference_einsum(ref_spec, c_pf, E, ab_pf, a_dense, b_dense);
        if (captured) {
            cg::Graph graph("reduction");
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum(cg::EinsumFormatString(std::string_view{spec}), c_pf, &E, ab_pf, A, B);
            }
            graph.optimize();
            CHECK(fully_expanded(graph));
            graph.execute();
        } else {
            cg::einsum(cg::EinsumFormatString(std::string_view{spec}), c_pf, &E, ab_pf, A, B);
        }
        CHECK_THAT(E, einsums::testing::close_to(want));
    };

    SECTION("matching letter orders, rank-0 output") {
        RuntimeTensor<T> E("E", std::vector<size_t>{});
        run("<- i,j,a,b ; i,j,a,b", "<- ijab ; ijab", E, T2, ERI, densify(T2), densify(ERI));
    }
    SECTION("different letter orders, rank-0 output") {
        RuntimeTensor<T> E("E", std::vector<size_t>{});
        run("<- a,b,i,j ; i,j,a,b", "<- abij ; ijab", E, L, ERI, densify(L), densify(ERI));
    }
    SECTION("different letter orders, one-element rank-1 output") {
        RuntimeTensor<T> E("E", std::vector<size_t>{1});
        run("<- a,b,i,j ; i,j,a,b", "<- abij ; ijab", E, L, ERI, densify(L), densify(ERI));
    }
    SECTION("a view operand, as an energy reads ERI[o, o, v, v]") {
        std::vector<int> const nmo{5, 2, 3, 4};
        std::vector<int> const nocc{2, 0, 1, 1};
        std::vector<int>       vir;
        for (size_t h = 0; h < nmo.size(); ++h) {
            vir.push_back(nmo[h] - nocc[h]);
        }
        auto const [o, v] = occ_vir(nmo, nocc);
        TiledRuntimeTensor<T> big("ERI", Grid{nmo, nmo, nmo, nmo}), t2("t2", Grid{nocc, nocc, vir, vir});
        fill_symmetric(big, 4, 0.3);
        fill_symmetric(t2, 4, -0.2);
        auto             oovv  = big.view({o, o, v, v});
        auto const       block = densify(copy_of(oovv));
        RuntimeTensor<T> E("E", std::vector<size_t>{});
        run("<- i,j,a,b ; i,j,a,b", "<- ijab ; ijab", E, t2, oovv, densify(t2), block);
    }
}

// What stays refused, and why each refusal is still right.
TEST_CASE("TiledRuntimeTensor - the tiled forms that stay refused", "[ComputeGraph][TiledRuntime]") {
    auto const A = symmetric_tensor<double>("A", {kOcc, kVir}, 20);
    auto const B = symmetric_tensor<double>("B", {kOcc, kVir}, 21);

    SECTION("a full reduction has no tiles to write into a tiled output") {
        TiledRuntimeTensor<double> E("E", Grid{{1}});
        CHECK_THROWS_AS(cg::einsum("<- i,a ; i,a", 0.0, &E, 1.0, A, B), std::invalid_argument);
    }
    SECTION("a dense output only for a full reduction") {
        RuntimeTensor<double> C("C", std::vector<size_t>{4, 4});
        CHECK_THROWS_AS(cg::einsum("i,j <- i,a ; j,a", 0.0, &C, 1.0, A, B), std::invalid_argument);
    }
    SECTION("a reduction's output holds one element") {
        RuntimeTensor<double> E("E", std::vector<size_t>{2});
        CHECK_THROWS_AS(cg::einsum("<- i,a ; i,a", 0.0, &E, 1.0, A, B), std::invalid_argument);
    }
    SECTION("a letter must carry one tile partition in both operands") {
        auto const            Bt = symmetric_tensor<double>("Bt", {kVir, kOcc}, 22);
        RuntimeTensor<double> E("E", std::vector<size_t>{});
        CHECK_THROWS_AS(cg::einsum("<- i,a ; i,a", 0.0, &E, 1.0, A, Bt), std::invalid_argument);
    }
    SECTION("a permute with an operator may not write its own input") {
        auto X = symmetric_tensor<double>("X", {kOcc, kOcc}, 23);
        CHECK_THROWS_AS(cg::permute("i,j <- P(i/j) i,j", 0.0, &X, 1.0, X), std::invalid_argument);
    }
}

// A view output with c_pf = 0 is overwritten wherever its parent stores a tile, also in the tiles no
// pair of input tiles reaches, which are zeroed: the eager call scales every stored tile's slice by
// c_pf. The captured call contracts into a copy of the view and copies it back, and it skipped
// copying the view in when c_pf was 0, so the copy lacked those tiles, nothing zeroed them, and they
// kept their old values.
TEST_CASE("TiledRuntimeTensor - a captured view output with c_pf 0 zeroes the tiles no pair reaches", "[ComputeGraph][TiledRuntime]") {
    IndexSpace const           whole(std::vector<std::pair<int, int>>{{0, 2}, {0, 2}});
    TiledRuntimeTensor<double> A("A", Grid{{2, 2}, {2, 2}}), B("B", Grid{{2, 2}, {2, 2}});
    A.tile({0, 0}).materialize();
    B.tile({0, 0}).materialize();
    A.tile({0, 0}).data()[0] = 1.0;
    B.tile({0, 0}).data()[0] = 1.0;

    auto const stale_parent = [] {
        TiledRuntimeTensor<double> P("P", Grid{{2, 2}, {2, 2}});
        for (auto const &coord : std::vector<std::vector<int>>{{0, 0}, {0, 1}, {1, 0}, {1, 1}}) {
            auto &tile = P.tile(coord);
            tile.materialize();
            for (size_t e = 0; e < tile.size(); ++e) {
                tile.data()[e] = 5.0;
            }
        }
        return P;
    };

    auto eager = stale_parent();
    {
        auto view = eager.view({whole, whole});
        cg::einsum("i,j <- i,k ; k,j", 0.0, &view, 1.0, A, B);
    }

    auto      captured = stale_parent();
    cg::Graph graph("view output");
    {
        cg::CaptureGuard const guard(graph);
        auto                   view = captured.view({whole, whole});
        cg::einsum("i,j <- i,k ; k,j", 0.0, &view, 1.0, A, B);
    }
    graph.execute();

    RuntimeTensor<double> const want = densify(eager);
    CHECK(want(std::vector<size_t>{3, 3}) == 0.0);
    REQUIRE(all_close(densify(captured), want));
}

// ── one-operand einsum over a tiled operand ──────────────────────────────────────────────────────

namespace {

/// Run the one-operand @p spec on tiled @p A into @p C, eager or captured (and optimized by the default
/// pipeline, which must lower it in full), and check C against the dense one-operand einsum of the
/// densified operand.
template <typename T, typename CType, typename AType>
void check_unary(char const *spec, T c_pf, CType &C, T a_pf, AType const &A, RuntimeTensor<T> const &a_dense, bool captured) {
    INFO(spec << (captured ? ", captured" : ", eager"));
    cg::UnaryEinsumFormatString const form{std::string_view{spec}};
    RuntimeTensor<T>                  want = [&] {
        if constexpr (TiledTensorConcept<CType>) {
            return densify(C);
        } else {
            return RuntimeTensor<T>(C);
        }
    }();
    cg::einsum(form, c_pf, &want, a_pf, a_dense);

    if (captured) {
        cg::Graph graph("tiled unary einsum");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum(form, c_pf, &C, a_pf, A);
        }
        auto manager = cg::PassManager::create_default();
        graph.apply(manager);
        CHECK(fully_expanded(graph));
        graph.execute();
    } else {
        cg::einsum(form, c_pf, &C, a_pf, A);
    }
    if constexpr (TiledTensorConcept<CType>) {
        REQUIRE(all_close(densify(C), want));
    } else {
        REQUIRE(all_close(C, want));
    }
}

} // namespace

TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - one-operand einsum matches the dense one", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T          = TestType;
    T const a_pf     = testing::prefactor<T>(0.75, -0.5);
    auto    c_pf_val = GENERATE(0.0, 0.5);
    T const c_pf     = testing::prefactor<T>(c_pf_val, 0.25);
    bool    captured = GENERATE(false, true);
    INFO("c_pf " << c_pf_val);

    SECTION("a relabelling") {
        auto const A = symmetric_tensor<T>("A", {kOcc, kVir, kVir}, 31);
        auto       C = symmetric_tensor<T>("C", {kVir, kOcc, kVir}, 32);
        check_unary("b,i,a <- i,a,b", c_pf, C, a_pf, A, densify(A), captured);
    }
    SECTION("a partial sum over a letter's tiles") {
        auto const A = symmetric_tensor<T>("A", {kOcc, kVir, kVir}, 33);
        auto       C = symmetric_tensor<T>("C", {kVir, kVir}, 34);
        check_unary("a,b <- i,a,b", c_pf, C, a_pf, A, densify(A), captured);
    }
    SECTION("a trace into a tiled output") {
        auto const G = symmetric_tensor<T>("G", {kOcc, kOcc, kVir, kVir}, 35);
        auto       J = symmetric_tensor<T>("J", {kVir, kVir}, 36);
        check_unary("a,b <- i,i,a,b", c_pf, J, a_pf, G, densify(G), captured);
    }
    SECTION("an exchange-like trace, the repeated letter apart") {
        auto const G = symmetric_tensor<T>("G", {kVir, kOcc, kVir, kOcc}, 37);
        auto       K = symmetric_tensor<T>("K", {kVir, kVir}, 38);
        check_unary("p,q <- p,i,q,i", c_pf, K, a_pf, G, densify(G), captured);
    }
    SECTION("a diagonal kept in the output") {
        auto const G = symmetric_tensor<T>("G", {kOcc, kVir, kOcc, kVir}, 39);
        auto       D = symmetric_tensor<T>("D", {kOcc, kVir}, 40);
        check_unary("i,a <- i,a,i,a", c_pf, D, a_pf, G, densify(G), captured);
    }
    SECTION("a full trace into a dense rank-0 scalar") {
        auto const       G = symmetric_tensor<T>("G", {kOcc, kVir, kOcc, kVir}, 41);
        RuntimeTensor<T> e("e", std::vector<size_t>{});
        e.data()[0] = testing::prefactor<T>(0.25, 0.5);
        check_unary("<- i,j,i,j", c_pf, e, a_pf, G, densify(G), captured);
    }
    SECTION("a matrix trace into a one-element rank-1 output") {
        auto const       M = symmetric_tensor<T>("M", {kVir, kVir}, 42);
        RuntimeTensor<T> e("e", std::vector<size_t>{1});
        e.data()[0] = testing::prefactor<T>(-0.5, 0.25);
        check_unary("<- a,a", c_pf, e, a_pf, M, densify(M), captured);
    }
    SECTION("a sum of every element into a scalar") {
        auto const       A = symmetric_tensor<T>("A", {kOcc, kVir}, 43);
        RuntimeTensor<T> e("e", std::vector<size_t>{});
        e.data()[0] = testing::prefactor<T>(1.0, 0.0);
        check_unary("<- i,a", c_pf, e, a_pf, A, densify(A), captured);
    }
}

// Absent tiles of A are zero: an output tile nothing reaches is not created, an existing one nothing
// reaches is only scaled, and a tile off a repeated letter's diagonal of tiles is never read.
TEST_CASE("TiledRuntimeTensor - one-operand einsum over absent tiles", "[ComputeGraph][TiledRuntime]") {
    bool const captured = GENERATE(false, true);
    INFO((captured ? "captured" : "eager"));

    TiledRuntimeTensor<double> G("G", Grid{{2, 1}, {2, 1}, {3, 2}, {3, 2}});
    auto const                 fill = [&](std::vector<int> const &coord, double base) {
        auto &tile = G.tile(coord);
        tile.materialize();
        for (size_t e = 0; e < tile.size(); ++e) {
            tile.data()[e] = base + 0.125 * static_cast<double>(e);
        }
    };
    fill({0, 0, 0, 0}, 1.0);
    fill({1, 1, 0, 1}, -2.0);
    fill({0, 1, 1, 1}, 1e30); // off the diagonal of i's tiles: never read

    TiledRuntimeTensor<double> J("J", Grid{{3, 2}, {3, 2}});
    J.tile({1, 0}).materialize(); // nothing reaches it: scaled only
    for (size_t e = 0; e < J.tile({1, 0}).size(); ++e) {
        J.tile({1, 0}).data()[e] = 4.0;
    }

    check_unary("a,b <- i,i,a,b", 0.5, J, 2.0, G, densify(G), captured);
    REQUIRE(tile_set(J) == std::set<std::vector<int>>{{0, 0}, {0, 1}, {1, 0}});
    CHECK(J.tile({1, 0}).data()[0] == 2.0);
}

// A view operand reads the parent's tiles cut to its spaces, as an energy reads ERI[o, v, o, v]; a
// view output writes only its slices of the parent.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - one-operand einsum through views", "[ComputeGraph][TiledRuntime]", testing::AllScalarTypes) {
    using T             = TestType;
    bool const captured = GENERATE(false, true);
    T const    c_pf     = testing::prefactor<T>(0.5, 0.0);
    T const    a_pf     = testing::prefactor<T>(1.5, 0.5);

    std::vector<int> const nmo{5, 2, 3, 4};
    std::vector<int> const nocc{2, 0, 1, 1};
    std::vector<int>       vir;
    for (size_t h = 0; h < nmo.size(); ++h) {
        vir.push_back(nmo[h] - nocc[h]);
    }
    auto const [o, v] = occ_vir(nmo, nocc);

    TiledRuntimeTensor<T> ERI("ERI", Grid{nmo, nmo, nmo, nmo});
    fill_symmetric(ERI, 4, 0.3);
    auto       ovov  = ERI.view({o, v, o, v});
    auto const block = densify(copy_of(ovov));

    SECTION("a view operand traced into a scalar") {
        RuntimeTensor<T> e("e", std::vector<size_t>{});
        e.data()[0] = testing::prefactor<T>(0.25, -0.5);
        check_unary("<- i,a,i,a", c_pf, e, a_pf, ovov, block, captured);
    }
    SECTION("a view operand traced into a tiled output") {
        TiledRuntimeTensor<T> K("K", Grid{vir, vir});
        fill_symmetric(K, 4, -0.1);
        check_unary("a,b <- i,a,i,b", c_pf, K, a_pf, ovov, block, captured);
    }
    SECTION("a view output keeps the parent's other elements") {
        TiledRuntimeTensor<T> F("F", Grid{nmo, nmo});
        fill_symmetric(F, 4, 0.7);
        auto const before = densify(F);
        auto       fvv    = F.view({v, v});
        auto const fvv_in = densify(copy_of(fvv));

        RuntimeTensor<T> want = fvv_in;
        cg::einsum("a,b <- i,a,i,b", c_pf, &want, a_pf, block);
        if (captured) {
            cg::Graph graph("view output");
            {
                cg::CaptureGuard const guard(graph);
                auto                   view = F.view({v, v});
                cg::einsum("a,b <- i,a,i,b", c_pf, &view, a_pf, ovov);
            }
            graph.execute();
        } else {
            cg::einsum("a,b <- i,a,i,b", c_pf, &fvv, a_pf, ovov);
        }
        auto fvv_out = F.view({v, v});
        REQUIRE(all_close(densify(copy_of(fvv_out)), want));
        // Rows and columns of an occupied orbital are outside the view and keep their values.
        auto const after = densify(F);
        CHECK(after(std::vector<size_t>{0, 0}) == before(std::vector<size_t>{0, 0}));
        CHECK(after(std::vector<size_t>{1, 4}) == before(std::vector<size_t>{1, 4}));
    }
}

namespace {

/// Every element of @p got equals the matching element of @p want exactly: no tolerance, for a lowering that must repeat the
/// eager call's arithmetic.
template <typename T>
bool identical(RuntimeTensor<T> const &got, RuntimeTensor<T> const &want) {
    if (got.size() != want.size()) {
        UNSCOPED_INFO("sizes " << got.size() << " and " << want.size());
        return false;
    }
    for (size_t e = 0; e < got.size(); ++e) {
        if (!(got.data()[e] == want.data()[e])) {
            UNSCOPED_INFO("element " << e << " differs");
            return false;
        }
    }
    return true;
}

/// How many stored tiles of @p A a one-operand einsum over @p letters reads: those on every repeated
/// letter's diagonal of tiles. Counted from the spec, not from the library's walk.
template <typename T>
size_t diagonal_tiles(TiledRuntimeTensor<T> const &A, std::vector<char> const &letters) {
    size_t count = 0;
    for (auto const &[coord, tile] : A.tiles()) {
        bool on = true;
        for (size_t p = 0; p < letters.size(); ++p) {
            for (size_t q = p + 1; q < letters.size(); ++q) {
                on = on && (letters[p] != letters[q] || coord[p] == coord[q]);
            }
        }
        count += on ? 1 : 0;
    }
    return count;
}

size_t count_kind(cg::Graph const &graph, cg::OpKind kind) {
    return static_cast<size_t>(std::ranges::count_if(graph.nodes(), [kind](cg::Node const &nd) { return nd.kind == kind; }));
}

} // namespace

// Defends: TiledExpansion's lowering of the tiled one-operand einsum repeats the eager kernel's
// arithmetic, step for step. Every C tile the node finds is scaled first, then each stored tile of A on
// the diagonal adds into its C tile with C prefactor 1, in ascending order of A's coordinates, so the
// lowered graph matches the eager call bit for bit, on the first replay and on the next, which starts
// from what the first left. A lowering that folded c_pf into the first add, or summed the tiles in
// another order, would differ in the last bits.
TEMPLATE_LIST_TEST_CASE("TiledRuntimeTensor - lowered one-operand einsum matches the eager call exactly", "[ComputeGraph][TiledRuntime]",
                        testing::AllScalarTypes) {
    using T             = TestType;
    double const c_pf_r = GENERATE(0.0, 1.0, 0.5);
    T const      c_pf   = testing::prefactor<T>(c_pf_r, c_pf_r == 0.5 ? 0.25 : 0.0);
    T const      a_pf   = testing::prefactor<T>(0.75, -0.5);
    INFO("c_pf " << c_pf_r);

    auto const run = [&](char const *spec, std::vector<char> const &letters, TiledRuntimeTensor<T> &A, auto &C, auto &eager_C) {
        INFO(spec);
        cg::UnaryEinsumFormatString const form{std::string_view{spec}};
        cg::Graph                         graph("tiled unary einsum");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum(form, c_pf, &C, a_pf, A);
        }
        auto manager = cg::PassManager::create_default();
        graph.apply(manager);
        REQUIRE(fully_expanded(graph));
        CHECK(count_kind(graph, cg::OpKind::UnaryEinsum) == diagonal_tiles(A, letters));

        for (int replay = 0; replay < 2; ++replay) {
            INFO("replay " << replay);
            graph.execute();
            cg::einsum(form, c_pf, &eager_C, a_pf, A);
            if constexpr (TiledTensorConcept<std::remove_cvref_t<decltype(C)>>) {
                REQUIRE(tile_set(C) == tile_set(eager_C));
                REQUIRE(identical(densify(C), densify(eager_C)));
            } else {
                REQUIRE(identical(C, eager_C));
            }
            // The next replay reads a changed operand, so a stale result cannot pass.
            auto &first = A.tiles().begin()->second;
            first.data()[0] += testing::prefactor<T>(0.5, 0.125);
        }
    };

    SECTION("a relabelling") {
        auto A = symmetric_tensor<T>("A", {kOcc, kVir, kVir}, 71);
        auto C = symmetric_tensor<T>("C", {kVir, kOcc, kVir}, 72), eager_C = symmetric_tensor<T>("eager_C", {kVir, kOcc, kVir}, 72);
        run("b,i,a <- i,a,b", {'i', 'a', 'b'}, A, C, eager_C);
    }
    SECTION("a partial sum over a letter's tiles") {
        auto A = symmetric_tensor<T>("A", {kOcc, kVir, kVir}, 73);
        auto C = symmetric_tensor<T>("C", {kVir, kVir}, 74), eager_C = symmetric_tensor<T>("eager_C", {kVir, kVir}, 74);
        run("a,b <- i,a,b", {'i', 'a', 'b'}, A, C, eager_C);
    }
    SECTION("a trace into a tiled output that starts empty") {
        auto                  G = symmetric_tensor<T>("G", {kOcc, kOcc, kVir, kVir}, 75);
        TiledRuntimeTensor<T> J("J", Grid{kVir.sizes, kVir.sizes}), eager_J("eager_J", Grid{kVir.sizes, kVir.sizes});
        run("a,b <- i,i,a,b", {'i', 'i', 'a', 'b'}, G, J, eager_J);
    }
    SECTION("a diagonal kept in the output") {
        auto G = symmetric_tensor<T>("G", {kOcc, kVir, kOcc, kVir}, 76);
        auto D = symmetric_tensor<T>("D", {kOcc, kVir}, 77), eager_D = symmetric_tensor<T>("eager_D", {kOcc, kVir}, 77);
        run("i,a <- i,a,i,a", {'i', 'a', 'i', 'a'}, G, D, eager_D);
    }
    SECTION("a full trace into a dense rank-0 scalar") {
        auto             G = symmetric_tensor<T>("G", {kOcc, kVir, kOcc, kVir}, 78);
        RuntimeTensor<T> e("e", std::vector<size_t>{}), eager_e("eager_e", std::vector<size_t>{});
        e.data()[0] = eager_e.data()[0] = testing::prefactor<T>(0.25, 0.5);
        run("<- i,j,i,j", {'i', 'j', 'i', 'j'}, G, e, eager_e);
    }
    SECTION("a matrix trace into a one-element rank-1 output") {
        auto             M = symmetric_tensor<T>("M", {kVir, kVir}, 79);
        RuntimeTensor<T> e("e", std::vector<size_t>{1}), eager_e("eager_e", std::vector<size_t>{1});
        e.data()[0] = eager_e.data()[0] = testing::prefactor<T>(-0.5, 0.25);
        run("<- a,a", {'a', 'a'}, M, e, eager_e);
    }
}

// An operand that stores no tile still scales the output by c_pf, once: the lowering keeps the scale
// although it emits no einsum.
TEST_CASE("TiledRuntimeTensor - lowered one-operand einsum over an empty operand only scales", "[ComputeGraph][TiledRuntime]") {
    TiledRuntimeTensor<double> const A("A", Grid{kOcc.sizes, kVir.sizes}); // stores no tile
    double const                     c_pf = GENERATE(0.0, 0.5);

    SECTION("into a tiled output") {
        auto      J = symmetric_tensor<double>("J", {kVir}, 81), eager_J = symmetric_tensor<double>("eager_J", {kVir}, 81);
        cg::Graph graph("empty operand");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("a <- i,a", c_pf, &J, 2.0, A);
        }
        auto manager = cg::PassManager::create_default();
        graph.apply(manager);
        REQUIRE(fully_expanded(graph));
        CHECK(count_kind(graph, cg::OpKind::UnaryEinsum) == 0);
        graph.execute();
        cg::einsum("a <- i,a", c_pf, &eager_J, 2.0, A);
        REQUIRE(tile_set(J) == tile_set(eager_J));
        REQUIRE(identical(densify(J), densify(eager_J)));
    }
    SECTION("into a dense scalar") {
        RuntimeTensor<double> e("e", std::vector<size_t>{});
        e.data()[0] = 3.0;
        cg::Graph graph("empty operand");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("<- i,a", c_pf, &e, 2.0, A);
        }
        auto manager = cg::PassManager::create_default();
        graph.apply(manager);
        REQUIRE(fully_expanded(graph));
        graph.execute();
        CHECK(e.data()[0] == c_pf * 3.0);
    }
}

// Defends: a node TiledExpansion declines keeps running the eager kernel. Over the pass's node budget
// the opaque node stays in the graph, still carrying its descriptor, and computes what the eager call
// does.
TEST_CASE("TiledRuntimeTensor - a declined one-operand einsum runs the eager kernel", "[ComputeGraph][TiledRuntime]") {
    auto const G = symmetric_tensor<double>("G", {kOcc, kOcc, kVir, kVir}, 85);
    auto       J = symmetric_tensor<double>("J", {kVir, kVir}, 86), eager_J = symmetric_tensor<double>("eager_J", {kVir, kVir}, 86);

    cg::Graph graph("declined");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("a,b <- i,i,a,b", 0.5, &J, 2.0, G);
    }
    REQUIRE(diagonal_tiles(G, {'i', 'i', 'a', 'b'}) > 1);
    cg::PassManager pm;
    pm.add(std::make_shared<cg::passes::TiledExpansion>(1, -1.0, cg::passes::Densify::Auto, cg::passes::FuseTiles::Never));
    graph.apply(pm);
    REQUIRE_FALSE(fully_expanded(graph));
    CHECK(count_kind(graph, cg::OpKind::UnaryEinsum) == 0);

    graph.execute();
    cg::einsum("a,b <- i,i,a,b", 0.5, &eager_J, 2.0, G);
    REQUIRE(tile_set(J) == tile_set(eager_J));
    REQUIRE(identical(densify(J), densify(eager_J)));
}

TEST_CASE("TiledRuntimeTensor - the one-operand tiled forms that are refused", "[ComputeGraph][TiledRuntime]") {
    auto const A = symmetric_tensor<double>("A", {kOcc, kVir}, 60);

    SECTION("a repeated letter must carry one tile partition") {
        RuntimeTensor<double> e("e", std::vector<size_t>{});
        CHECK_THROWS_AS(cg::einsum("<- i,i", 0.0, &e, 1.0, A), std::invalid_argument);
    }
    SECTION("an output letter must carry the operand's partition") {
        TiledRuntimeTensor<double> C("C", Grid{kVir.sizes, kVir.sizes});
        CHECK_THROWS_AS(cg::einsum("a,i <- i,a", 0.0, &C, 1.0, A), std::invalid_argument);
    }
    SECTION("a dense output only for a full reduction") {
        RuntimeTensor<double> C("C", std::vector<size_t>{4});
        CHECK_THROWS_AS(cg::einsum("i <- i,a", 0.0, &C, 1.0, A), std::invalid_argument);
    }
    SECTION("a full reduction's dense output holds one element") {
        RuntimeTensor<double> e("e", std::vector<size_t>{2});
        CHECK_THROWS_AS(cg::einsum("<- i,a", 0.0, &e, 1.0, A), std::invalid_argument);
    }
    SECTION("not in place") {
        auto X = symmetric_tensor<double>("X", {kOcc, kOcc}, 61);
        CHECK_THROWS_AS(cg::einsum("j,i <- i,j", 0.0, &X, 1.0, X), std::invalid_argument);
    }
}
