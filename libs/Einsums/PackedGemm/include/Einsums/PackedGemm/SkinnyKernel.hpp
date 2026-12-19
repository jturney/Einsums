//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <cstdint>

EINSUMS_NAMESPACE_BEGIN(packed_gemm)

/**
 * @brief One block of rows of a skinny GEMM, @f$C \leftarrow \beta C + A B@f$, on the selected SIMD rung.
 *
 * The block is @p m rows of @f$C@f$ (element @f$(i, j)@f$ at ``c[i * c_rs + j * c_cs]``) by all @p n
 * columns, summed over @p k. @p bp is the small operand, already scaled by the contraction's
 * @f$\alpha@f$ and packed densely in the order the kernel reads it. For @ref skinny_m_block_entry,
 * @f$A@f$ is M-contiguous (``a[i + kk * lda]``) and @p bp is @f$K \times N@f$ row-major
 * (``bp[kk * n + j]``). For @ref skinny_k_block_entry, @f$A@f$ is K-contiguous (``a[kk + i * lda]``)
 * and @p bp is @f$N \times K@f$ row-major (``bp[j * k + kk]``). For a complex type that panel is followed by a
 * second, ``bp[n * k + j * k + kk]``, holding the same elements with their real and imaginary parts
 * exchanged.
 *
 * A @p beta of zero stores without reading @f$C@f$. Each element's summation order depends only on
 * @p m, @p n, @p k and the rung, never on which thread runs the block.
 *
 * @versionadded{2.0.0}
 */
template <typename T>
using SkinnyBlockFn = void (*)(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k,
                               T beta);

/// The M-contiguous block kernel for the running CPU's rung.
template <typename T>
EINSUMS_EXPORT SkinnyBlockFn<T> skinny_m_block_entry();

/// The K-contiguous block kernel for the running CPU's rung.
template <typename T>
EINSUMS_EXPORT SkinnyBlockFn<T> skinny_k_block_entry();

EINSUMS_NAMESPACE_END(packed_gemm)
