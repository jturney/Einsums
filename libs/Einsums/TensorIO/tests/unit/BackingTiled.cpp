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
