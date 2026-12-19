//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/PackedGemm/Describe.hpp>

#include <cstdint>
#include <optional>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(packed_gemm)

/**
 * @brief Geometry of a skinny GEMM: @f$M \times K@f$ times @f$K \times N@f$ with @f$N@f$ small.
 *
 * Element @f$(i, k)@f$ of @f$A@f$ is at ``a[i * a_rs + k * a_cs]``, @f$(k, j)@f$ of @f$B@f$ at
 * ``b[k * b_rs + j * b_cs]``, and @f$(i, j)@f$ of @f$C@f$ at ``c[i * c_rs + j * c_cs]``. One of
 * @ref a_rs and @ref a_cs must be 1. The outer axes repeat the product over further labels that @f$A@f$
 * and @f$C@f$ carry and @f$B@f$ does not: for each index, @f$A@f$ and @f$C@f$ move by that axis'
 * stride in @ref outer_a and @ref outer_c, and @f$B@f$ stays put.
 *
 * @versionadded{2.0.0}
 */
struct SkinnyLayout {
    int64_t              m{0};       ///< Rows of @f$C@f$ (the large free extent).
    int64_t              n{0};       ///< Columns of @f$C@f$ (the small free extent).
    int64_t              k{0};       ///< Summed extent.
    int64_t              a_rs{0};    ///< Stride of @f$A@f$ along @f$i@f$.
    int64_t              a_cs{0};    ///< Stride of @f$A@f$ along @f$k@f$.
    int64_t              b_rs{0};    ///< Stride of @f$B@f$ along @f$k@f$.
    int64_t              b_cs{0};    ///< Stride of @f$B@f$ along @f$j@f$.
    int64_t              c_rs{0};    ///< Stride of @f$C@f$ along @f$i@f$.
    int64_t              c_cs{0};    ///< Stride of @f$C@f$ along @f$j@f$.
    std::vector<int64_t> outer_dims; ///< Extents of the outer axes.
    std::vector<int64_t> outer_a;    ///< Stride of @f$A@f$ along each outer axis.
    std::vector<int64_t> outer_c;    ///< Stride of @f$C@f$ along each outer axis.
};

/**
 * @brief @f$C \leftarrow c_{pf} C + \alpha A B@f$ for a GEMM with one small free extent, reading @f$A@f$ once.
 *
 * A GEMM whose @f$N@f$ is a few columns does @f$N/4@f$ flops per byte of @f$A@f$ in double, so up to
 * a few dozen columns its time is one read of @f$A@f$, which a packed GEMM spends twice (once to pack
 * it) and a vendor GEMM tuned for large @f$N@f$ reads at a fraction of the machine's bandwidth. This
 * keeps a tile of @f$C@f$ in registers for the whole sum and reads @f$A@f$ straight from the caller's
 * memory; only @f$B@f$, at most @f$K N@f$ elements, is copied (scaled by @f$\alpha@f$).
 *
 * Rows are cut into blocks fixed by the shape, and each element of @f$C@f$ is written by one thread
 * in an order fixed by the shape and the SIMD rung, so the result is bitwise the same at every
 * thread count. A @p c_pf of zero overwrites @f$C@f$ without reading it. An empty sum, or an
 * @p alpha of zero, scales @f$C@f$ by @p c_pf without reading @f$A@f$ or @f$B@f$.
 *
 * @param layout The geometry.
 * @param c_pf Scale on @f$C@f$'s prior contents.
 * @param c The output; it may not overlap @f$A@f$ or @f$B@f$.
 * @param alpha Scale on the product.
 * @param a The large operand.
 * @param b The small operand.
 *
 * @throws std::invalid_argument If an extent is negative, the outer stride lists differ in length,
 * or neither of @f$A@f$'s strides is 1.
 *
 * @versionadded{2.0.0}
 */
template <typename T>
EINSUMS_EXPORT void skinny_gemm(SkinnyLayout const &layout, T c_pf, T *c, T alpha, T const *a, T const *b);

/**
 * @brief How a contraction maps onto @ref skinny_gemm: the geometry, and which operand is the large one.
 *
 * @versionadded{2.0.0}
 */
struct SkinnyPlan {
    SkinnyLayout layout;
    /// True when the contraction's B is the large operand, so @ref skinny_gemm takes B as its @p a.
    bool swap_ab{false};
    /// True when the large operand is contiguous along the summed index rather than the free one.
    bool k_contiguous{false};
    /// Elements of the large operand.
    int64_t large_elems{0};
};

/**
 * @brief The @ref skinny_gemm geometry of C = A B on operands laid out as @p C, @p A and @p B, if it has one.
 *
 * It has one when every index is either free in exactly one operand or summed over both (no batch,
 * broadcast or lone summed index, and no repeated letter), one operand's free indices form a single
 * run in it and in C, the summed indices form one run in each operand in the same order, and the
 * other operand has a unit stride along its summed run or along the first of its free indices. That
 * operand's free indices past the run become outer axes. Axes of extent one are ignored; a zero
 * extent has no plan. When both operands could be the small one, the one with fewer columns is.
 *
 * Says nothing about whether the kernel should run: that is @ref skinny_gemm_preferred.
 *
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT std::optional<SkinnyPlan> plan_skinny_gemm(OperandLayout const &C, OperandLayout const &A,
                                                                        OperandLayout const &B);

EINSUMS_NAMESPACE_END(packed_gemm)
