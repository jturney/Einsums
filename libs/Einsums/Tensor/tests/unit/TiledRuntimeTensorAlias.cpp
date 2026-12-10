//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

// Prototype: a TiledRuntimeTensor whose tiles ALIAS external row-major buffers
// (e.g. psi4 Matrix irrep blocks) with no copy. This is the zero-copy precursor
// to making such tensors the storage backend for psi4 Matrix/Vector.
TEST_CASE("TiledRuntimeTensor aliases external buffers (zero-copy)", "[tensor][tiled][alias]") {
    using namespace einsums;

    // Two irreps per axis: block (0,0) is 2x2, block (1,1) is 3x3, both row-major,
    // exactly how psi4 stores contiguous irrep blocks.
    std::vector<int> const     axis{2, 3};
    TiledRuntimeTensor<double> T("aliased", {axis, axis}, /*row_major=*/true);

    std::vector<double> blk00 = {1, 2, 3, 4};                         // 2x2
    std::vector<double> blk11 = {10, 11, 12, 13, 14, 15, 16, 17, 18}; // 3x3

    T.add_alias_tile({0, 0}, blk00.data(), /*row_major=*/true);
    T.add_alias_tile({1, 1}, blk11.data(), /*row_major=*/true);

    SECTION("tile data() points at the external buffer — no copy") {
        REQUIRE(T.tile({0, 0}).data() == blk00.data());
        REQUIRE(T.tile({1, 1}).data() == blk11.data());
    }

    SECTION("reads see the external data, row-major") {
        REQUIRE(T.tile({0, 0})(std::vector<size_t>{0, 0}) == 1.0);
        REQUIRE(T.tile({0, 0})(std::vector<size_t>{0, 1}) == 2.0); // row-major: next element
        REQUIRE(T.tile({0, 0})(std::vector<size_t>{1, 0}) == 3.0);
        REQUIRE(T.tile({1, 1})(std::vector<size_t>{2, 2}) == 18.0);
    }

    SECTION("zero-copy is live in both directions") {
        blk00[3] = 99.0; // mutate the external buffer
        REQUIRE(T.tile({0, 0})(std::vector<size_t>{1, 1}) == 99.0);
        T.tile({0, 0})(std::vector<size_t>{0, 0}) = -7.0; // write through the tensor
        REQUIRE(blk00[0] == -7.0);                        // shows in the external buffer
    }

    SECTION("aliased tiles are materialized and release/materialize-proof") {
        REQUIRE(T.tile({0, 0}).is_materialized());
        T.tile({0, 0}).materialize();                   // no-op
        REQUIRE(T.tile({0, 0}).data() == blk00.data()); // still pointing at the buffer
        T.tile({0, 0}).release();                       // no-op; must not free foreign memory
        REQUIRE(T.tile({0, 0}).data() == blk00.data());
        REQUIRE(blk00[0] == 1.0); // buffer untouched
    }

    SECTION("global shape reflects the grid") {
        REQUIRE(T.rank() == 2);
        REQUIRE(T.dims() == std::vector<size_t>{5, 5}); // 2 + 3 per axis
        REQUIRE(T.num_filled_tiles() == 2);
    }
}

// A tile is laid out as its tensor says. add_tile built every tile in the library's default layout
// whatever layout the tensor was constructed with, so a row-major tiled tensor held column-major
// tiles (or the reverse) while reporting the layout it was given.
TEST_CASE("TiledRuntimeTensor tiles follow the tensor's layout", "[tensor][tiled]") {
    for (bool const row_major : {true, false}) {
        INFO("row_major " << row_major);
        einsums::TiledRuntimeTensor<double> T("T", {{2, 3}, {4, 1}}, row_major);
        REQUIRE(T.is_row_major() == row_major);

        T.add_tile({1, 0});
        auto &declared = T.tile({1, 0});
        CHECK(declared.impl().is_row_major() == row_major);

        auto &created = T.tile({0, 0}); // created on first access
        created.materialize();
        CHECK(created.impl().is_row_major() == row_major);
        // A 2 x 4 tile: row-major steps 4 elements along the first axis, column-major 1.
        CHECK(created.stride(0) == (row_major ? 4U : 1U));
        CHECK(created.stride(1) == (row_major ? 1U : 2U));
    }
}

// A defaulted copy or move of TiledRuntimeTensor was once deleted without a word, by a mutex base
// nothing locked; a move that may throw also makes a std::vector of tiled tensors copy every tile
// when it grows.
static_assert(std::is_copy_assignable_v<einsums::TiledRuntimeTensor<double>>);
static_assert(std::is_move_assignable_v<einsums::TiledRuntimeTensor<double>>);
static_assert(std::is_nothrow_move_constructible_v<einsums::TiledRuntimeTensor<double>>);
static_assert(std::is_nothrow_move_assignable_v<einsums::TiledRuntimeTensor<double>>);

TEST_CASE("TiledRuntimeTensor copies and assigns its grid and tiles", "[tensor][tiled]") {
    einsums::TiledRuntimeTensor<double> a("a", std::vector<std::vector<int>>{{1, 2}, {2}});
    auto                               &tile = a.tile({1, 0});
    tile.materialize();
    tile.data()[3] = 4.0;

    einsums::TiledRuntimeTensor<double> b("b", std::vector<std::vector<int>>{{3}});
    b = a;
    REQUIRE(b.tile_sizes() == a.tile_sizes());
    REQUIRE(b.has_tile({1, 0}));
    CHECK(b.tile({1, 0}).data()[3] == 4.0);
    // A copy owns its tiles.
    b.tile({1, 0}).data()[3] = 5.0;
    CHECK(a.tile({1, 0}).data()[3] == 4.0);

    einsums::TiledRuntimeTensor<double> c("c", std::vector<std::vector<int>>{{3}});
    c = std::move(b);
    CHECK(c.tile_sizes() == a.tile_sizes());
    CHECK(c.tile({1, 0}).data()[3] == 5.0);
}
