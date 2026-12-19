//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Kernel bodies for the skinny GEMM. Private implementation header (src, not installed): it is
// included only by SkinnyKernelImpl.cpp, which first defines EINSUMS_SKINNY_KERNEL_NS to that rung's
// namespace and is itself compiled once per rung by stripes_add_dispatch_sources(), so
// VecTraits<T>::lanes and the Vec ops resolve to that rung's vector width.

#ifndef EINSUMS_SKINNY_KERNEL_NS
#    error "SkinnyKernelBody.hpp requires EINSUMS_SKINNY_KERNEL_NS to be defined before inclusion"
#endif

#include <Einsums/Config/Namespace.hpp>

#include <Stripes/Operations.hpp>
#include <Stripes/Reduce.hpp>
#include <Stripes/Vec.hpp>
#include <cstdint>
#include <type_traits>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(packed_gemm)
namespace EINSUMS_SKINNY_KERNEL_NS {

namespace skinny_detail {

// Vector registers the tile may fill: 32 on aarch64 and AVX-512, 16 on SSE and AVX2. Tiles leave
// two for the compiler.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__AVX512F__)
inline constexpr int kRegs = 32;
#else
inline constexpr int kRegs = 16;
#endif

// Widest column block of a tile. A wider N is cut into blocks of this many columns, and the rows of
// A a tile has loaded are read again from L1 for each block.
inline constexpr int kMaxNr = kRegs == 32 ? 8 : 4;

// Vectors of rows in an M-contiguous tile of nr columns: nr * mv accumulators, mv loads of A and nr
// broadcasts of B must fit, and more than four vectors gains nothing once the loads are hidden.
constexpr int m_tile_vectors(int nr) {
    int const mv = (kRegs - 2 - nr) / (nr + 1);
    return mv < 1 ? 1 : (mv > 4 ? 4 : mv);
}

// Rows of a K-contiguous tile: mr * nr accumulators plus mr + nr loads.
inline constexpr int kKTileRows = kRegs == 32 ? 4 : 2;

template <typename T>
inline constexpr bool vectorized = std::is_same_v<T, float> || std::is_same_v<T, double>;

template <typename T>
STRIPES_FORCEINLINE void store_one(T *dst, T value, T beta) {
    *dst = beta == T{0} ? value : beta * *dst + value;
}

// ---- M-contiguous A: a[i + kk * lda], bp[kk * ldb + j] ------------------------------------------

// MV vectors of rows by NR columns, summed over all k in registers.
template <typename T, int MV, int NR>
STRIPES_FORCEINLINE void m_tile(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t ldb, int64_t k, T beta) {
    using namespace stripes;
    constexpr int64_t L = VecTraits<T>::lanes;
    Vec<T>            acc[MV][NR];
    for (int v = 0; v < MV; ++v) {
        for (int j = 0; j < NR; ++j) {
            acc[v][j] = broadcast(T{0});
        }
    }
    for (int64_t kk = 0; kk < k; ++kk) {
        T const *col  = a + kk * lda;
        T const *brow = bp + kk * ldb;
        Vec<T>   av[MV];
        for (int v = 0; v < MV; ++v) {
            av[v] = loadu(col + v * L);
        }
        for (int j = 0; j < NR; ++j) {
            Vec<T> const bj = broadcast(brow[j]);
            for (int v = 0; v < MV; ++v) {
                acc[v][j] = fmadd(av[v], bj, acc[v][j]);
            }
        }
    }
    if (c_rs == 1) {
        for (int j = 0; j < NR; ++j) {
            T *cj = c + j * c_cs;
            for (int v = 0; v < MV; ++v) {
                Vec<T> r = acc[v][j];
                if (beta != T{0}) {
                    r = fmadd(broadcast(beta), loadu(cj + v * L), r);
                }
                storeu(cj + v * L, r);
            }
        }
    } else {
        alignas(64) T buf[L];
        for (int j = 0; j < NR; ++j) {
            for (int v = 0; v < MV; ++v) {
                storeu(buf, acc[v][j]);
                for (int64_t l = 0; l < L; ++l) {
                    store_one(c + (v * L + l) * c_rs + j * c_cs, buf[l], beta);
                }
            }
        }
    }
}

// One row by NR columns, for the rows past the last whole vector.
template <typename T, int NR>
STRIPES_FORCEINLINE void m_row(T *c, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t ldb, int64_t k, T beta) {
    T acc[NR]{};
    for (int64_t kk = 0; kk < k; ++kk) {
        T const av = a[kk * lda];
        for (int j = 0; j < NR; ++j) {
            acc[j] += av * bp[kk * ldb + j];
        }
    }
    for (int j = 0; j < NR; ++j) {
        store_one(c + j * c_cs, acc[j], beta);
    }
}

// All m rows of one column block of NR columns.
template <typename T, int NR>
void m_columns(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t ldb, int64_t m, int64_t k, T beta) {
    constexpr int     MV = m_tile_vectors(NR);
    constexpr int64_t L  = stripes::VecTraits<T>::lanes;
    int64_t           i  = 0;
    for (; i + MV * L <= m; i += MV * L) {
        m_tile<T, MV, NR>(c + i * c_rs, c_rs, c_cs, a + i, lda, bp, ldb, k, beta);
    }
    if constexpr (MV > 1) {
        for (; i + L <= m; i += L) {
            m_tile<T, 1, NR>(c + i * c_rs, c_rs, c_cs, a + i, lda, bp, ldb, k, beta);
        }
    }
    for (; i < m; ++i) {
        m_row<T, NR>(c + i * c_rs, c_cs, a + i, lda, bp, ldb, k, beta);
    }
}

template <typename T, int NR>
void m_columns_dispatch(int nr, T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t ldb, int64_t m, int64_t k,
                        T beta) {
    if constexpr (NR >= 1) {
        if (nr == NR) {
            m_columns<T, NR>(c, c_rs, c_cs, a, lda, bp, ldb, m, k, beta);
        } else {
            m_columns_dispatch<T, NR - 1>(nr, c, c_rs, c_cs, a, lda, bp, ldb, m, k, beta);
        }
    }
}

// ---- K-contiguous A: a[kk + i * lda], bp[j * ldb + kk] ------------------------------------------

// MR rows by NR columns: MR * NR vector accumulators over lanes of k, reduced once at the end.
template <typename T, int MR, int NR>
STRIPES_FORCEINLINE void k_tile(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t ldb, int64_t k, T beta) {
    using namespace stripes;
    constexpr int64_t L = VecTraits<T>::lanes;
    Vec<T>            acc[MR][NR];
    for (int r = 0; r < MR; ++r) {
        for (int j = 0; j < NR; ++j) {
            acc[r][j] = broadcast(T{0});
        }
    }
    int64_t kk = 0;
    for (; kk + L <= k; kk += L) {
        Vec<T> av[MR], bv[NR];
        for (int r = 0; r < MR; ++r) {
            av[r] = loadu(a + r * lda + kk);
        }
        for (int j = 0; j < NR; ++j) {
            bv[j] = loadu(bp + j * ldb + kk);
        }
        for (int r = 0; r < MR; ++r) {
            for (int j = 0; j < NR; ++j) {
                acc[r][j] = fmadd(av[r], bv[j], acc[r][j]);
            }
        }
    }
    T sum[MR][NR];
    for (int r = 0; r < MR; ++r) {
        for (int j = 0; j < NR; ++j) {
            sum[r][j] = reduce_add(acc[r][j]);
        }
    }
    for (; kk < k; ++kk) {
        for (int r = 0; r < MR; ++r) {
            for (int j = 0; j < NR; ++j) {
                sum[r][j] += a[r * lda + kk] * bp[j * ldb + kk];
            }
        }
    }
    for (int r = 0; r < MR; ++r) {
        for (int j = 0; j < NR; ++j) {
            store_one(c + r * c_rs + j * c_cs, sum[r][j], beta);
        }
    }
}

template <typename T, int MR>
void k_rows(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t ldb, int64_t n, int64_t k, T beta) {
    int64_t j = 0;
    for (; j + kMaxNr <= n; j += kMaxNr) {
        k_tile<T, MR, kMaxNr>(c + j * c_cs, c_rs, c_cs, a, lda, bp + j * ldb, ldb, k, beta);
    }
    [&]<int... R>(std::integer_sequence<int, R...>) {
        int const rem = static_cast<int>(n - j);
        ((rem == R + 1 ? (k_tile<T, MR, R + 1>(c + j * c_cs, c_rs, c_cs, a, lda, bp + j * ldb, ldb, k, beta), 0) : 0), ...);
    }(std::make_integer_sequence<int, kMaxNr - 1>{});
}

// ---- scalar form, for the complex types until they have vector kernels ---------------------------

template <typename T>
void m_block_scalar(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            T acc{0};
            for (int64_t kk = 0; kk < k; ++kk) {
                acc += a[i + kk * lda] * bp[kk * n + j];
            }
            store_one(c + i * c_rs + j * c_cs, acc, beta);
        }
    }
}

template <typename T>
void k_block_scalar(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta) {
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            T acc{0};
            for (int64_t kk = 0; kk < k; ++kk) {
                acc += a[kk + i * lda] * bp[j * k + kk];
            }
            store_one(c + i * c_rs + j * c_cs, acc, beta);
        }
    }
}

} // namespace skinny_detail

/// See SkinnyKernel.hpp. Rows are walked one tile at a time, and each tile runs every column block
/// while its rows of A are still in L1.
template <typename T>
void skinny_m_block(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta) {
    using namespace skinny_detail;
    if constexpr (vectorized<T>) {
        // Rows in groups of 96, which every tile height divides (2 to 32 rows on every rung), so each
        // column block's tiles cover a group whole and its rows of A are read from L1 after the first
        // block (96 rows by K = 89 columns is 68 KB of doubles).
        constexpr int64_t group = 96;
        for (int64_t i0 = 0; i0 < m; i0 += group) {
            int64_t const mi = m - i0 < group ? m - i0 : group;
            for (int64_t j0 = 0; j0 < n; j0 += kMaxNr) {
                int const nr = static_cast<int>(n - j0 < kMaxNr ? n - j0 : kMaxNr);
                m_columns_dispatch<T, kMaxNr>(nr, c + i0 * c_rs + j0 * c_cs, c_rs, c_cs, a + i0, lda, bp + j0, n, mi, k, beta);
            }
        }
    } else {
        m_block_scalar(c, c_rs, c_cs, a, lda, bp, m, n, k, beta);
    }
}

/// See SkinnyKernel.hpp.
template <typename T>
void skinny_k_block(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta) {
    using namespace skinny_detail;
    if constexpr (vectorized<T>) {
        int64_t i = 0;
        for (; i + kKTileRows <= m; i += kKTileRows) {
            k_rows<T, kKTileRows>(c + i * c_rs, c_rs, c_cs, a + i * lda, lda, bp, k, n, k, beta);
        }
        for (; i < m; ++i) {
            k_rows<T, 1>(c + i * c_rs, c_rs, c_cs, a + i * lda, lda, bp, k, n, k, beta);
        }
    } else {
        k_block_scalar(c, c_rs, c_cs, a, lda, bp, m, n, k, beta);
    }
}

} // namespace EINSUMS_SKINNY_KERNEL_NS
EINSUMS_NAMESPACE_END(packed_gemm)
