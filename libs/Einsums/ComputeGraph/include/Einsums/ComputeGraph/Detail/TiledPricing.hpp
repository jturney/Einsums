//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <array>
#include <cstddef>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

struct CostModel;

EINSUMS_NAMESPACE_END(compute_graph)

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief The index roles a tiled contraction is priced by, one entry per unique index letter.
 *
 * A letter in C came from A or from B, and is an M or an N extent of each tile pair's GEMM; one
 * absent from C is contracted, a K extent. @c part holds each letter's tile partition.
 */
struct TiledContractionShape {
    std::vector<std::vector<int>> const *part{nullptr};
    std::vector<bool>                    in_c;
    std::vector<bool>                    in_a;
    std::size_t                          element_size{0};
};

/**
 * @brief Estimated microseconds for one tile pair's contraction, the tiles named by @p ucoord.
 *
 * Summed over every contributing pair, this is what running the contraction tile by tile costs;
 * each estimate carries a call's fixed overhead, which is what makes many small tiles lose to one
 * dense contraction. That overhead is ``DeviceProfile::kernel_launch_overhead_us``, the cost of an
 * einsum call as machine tuning measures it, and no allocation: a tile pair writes into a tile that
 * already exists. Shared by TiledExpansion and the eager tiled einsum, so both price alike.
 */
[[nodiscard]] EINSUMS_EXPORT double tile_pair_cost_us(CostModel const &model, TiledContractionShape const &shape,
                                                      std::vector<int> const &ucoord);

/**
 * @brief Estimated microseconds for the densified contraction: one contraction over the full extents,
 *        plus gathering A and B into dense buffers and accumulating the result back into C's tiles.
 *
 * The gather and scatter are memory traffic and are priced at bandwidth: A is M x K, B is K x N, C
 * is M x N and is touched twice.
 */
[[nodiscard]] EINSUMS_EXPORT double densified_cost_us(CostModel const &model, TiledContractionShape const &shape);

/**
 * @brief One block of a tiled contraction: the tile pairs that together make one GEMM.
 *
 * A contraction's indices split into row indices (in C and A only), column indices (in C and B
 * only), contracted indices (in A and B, not C) and batch indices (in all three). A tile pair has a
 * row key, a column key and a contracted key, its tile coordinates on those indices, each taken
 * together with its batch coordinates. Joining the three keys of every pair, the connected sets
 * are the blocks: a block's pairs contract its row tiles against its column tiles over its
 * contracted tiles, so gathering them makes one GEMM of the block's extents. Under an abelian point
 * group a block is the set of tiles of one pair irrep, found here with no notion of irreps.
 *
 * @versionadded{2.0.0}
 */
struct TilePairBlock {
    std::size_t rows{0};  ///< Distinct row keys.
    std::size_t cols{0};  ///< Distinct column keys.
    std::size_t ks{0};    ///< Distinct contracted keys.
    std::size_t pairs{0}; ///< Tile pairs in the block.
    std::size_t m{0};     ///< The block GEMM's row extent: the row keys' elements, summed.
    std::size_t n{0};     ///< Its column extent.
    std::size_t k{0};     ///< Its contracted extent.
    std::size_t batch{1}; ///< Elements of the batch tiles the block shares: that many GEMMs of m x n x k.
    /// Whether every (row, column, contracted) key combination is a pair the block holds, so the
    /// gathered GEMM does no arithmetic the tile pairs would not. Under an abelian point group a
    /// block is complete when every symmetry-allowed tile is stored.
    bool        complete{false};
    std::size_t a_tiles{0};    ///< Distinct A tiles the block gathers.
    std::size_t b_tiles{0};    ///< Distinct B tiles.
    std::size_t c_tiles{0};    ///< Distinct C tiles it scatters into.
    double      tiles_us{0.0}; ///< Estimated microseconds for the block's pairs run one GEMM each.
    /// Estimated microseconds for the block as the graph lowers it: two gather nodes, one GEMM and a
    /// scatter node, three buffers allocated, the gathers' and the scatter's traffic, and a permute
    /// call for each tile stored out of its matrix's axis order.
    double                   block_us{0.0};
    std::vector<std::size_t> pair_index; ///< The block's pairs, as positions in the list it was built from, ascending.
};

/**
 * @brief The blocks a tiled contraction's tile pairs form.
 *
 * @param[in] model   Prices each block both ways.
 * @param[in] shape   The contraction's index roles and tile partition, as the pricing above takes them.
 * @param[in] in_b    Per unique index, whether B carries it.
 * @param[in] ucoords One entry per tile pair the contraction runs: its tile coordinate on each unique index.
 * @param[in] permuted Whether A's, B's and C's tiles are stored out of their block matrix's axis order,
 *            so that each is permuted on its way into or out of the matrix.
 * @return The blocks, in the order their first pair appears in @p ucoords; empty when an index is
 *         summed within one operand (in neither C nor the other operand), which no GEMM expresses.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT std::vector<TilePairBlock> tile_blocks(CostModel const &model, TiledContractionShape const &shape,
                                                                    std::vector<bool> const             &in_b,
                                                                    std::vector<std::vector<int>> const &ucoords,
                                                                    std::array<bool, 3> const           &permuted);

/// @brief How the most recent eager tiled einsum on this thread ran: "per_tile", "densified", or
///        "grid_walk" (a spec whose output letters the inputs do not cover). Test introspection only,
///        like @c dispatch::last_dispatch_route.
[[nodiscard]] EINSUMS_EXPORT char const *&last_tiled_lowering();

/// @brief The cost model an eager tiled einsum prices its lowering with: the machine's default, built
///        on first use and shared by every thread after.
[[nodiscard]] EINSUMS_EXPORT CostModel const &eager_tiled_cost_model();

EINSUMS_NAMESPACE_END(compute_graph::detail)
