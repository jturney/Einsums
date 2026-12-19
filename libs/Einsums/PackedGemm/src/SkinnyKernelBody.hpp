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
#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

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

// Rows and widest column block of a K-contiguous tile: mr * nr accumulators plus mr + nr loads, so
// 4 x 4 (24 registers) on 32-register rungs and 2 x 4 (14) on 16-register ones.
inline constexpr int kKTileRows = kRegs == 32 ? 4 : 2;
inline constexpr int kKMaxNr    = 4;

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
    for (; j + kKMaxNr <= n; j += kKMaxNr) {
        k_tile<T, MR, kKMaxNr>(c + j * c_cs, c_rs, c_cs, a, lda, bp + j * ldb, ldb, k, beta);
    }
    [&]<int... R>(std::integer_sequence<int, R...>) {
        int const rem = static_cast<int>(n - j);
        ((rem == R + 1 ? (k_tile<T, MR, R + 1>(c + j * c_cs, c_rs, c_cs, a, lda, bp + j * ldb, ldb, k, beta), 0) : 0), ...);
    }(std::make_integer_sequence<int, kKMaxNr - 1>{});
}

// ---- complex: two real accumulators per output -------------------------------------------------
//
// A complex product needs each operand's real and imaginary lanes to meet, which an interleaved
// register gets only by shuffling. Rather than shuffle on every k, each output keeps two real sums
// whose lanes are combined once at the end: the M-contiguous tile sums a * re(b) and a * im(b)
// against broadcasts, and the K-contiguous tile sums a * b and a * swap(b), where swap(b) is the
// second panel the driver packs. Lane pair (re, im) of a times re(b) is (ar br, ai br) and times im(b)
// is (ar bi, ai bi), so the product is (ar br - ai bi, ai br + ar bi): the first sum's real lane less
// the second's imaginary one, and the first's imaginary lane plus the second's real one.

// Complex values in one register of the real type: zero on a one-lane build, which then runs the
// scalar forms below.
template <typename T>
struct complex_lane_count {
    static constexpr int64_t value = 0;
};
template <typename U>
struct complex_lane_count<std::complex<U>> {
    static constexpr int64_t value = stripes::VecTraits<U>::lanes / 2;
};
template <typename T>
inline constexpr int64_t complex_lanes = complex_lane_count<T>::value;

template <typename T>
inline constexpr bool complex_vectorized = complex_lanes<T> >= 1;

// Vectors of rows in an M-contiguous complex tile of nr columns: 2 nr mv accumulators, mv loads of A
// and the two broadcasts of one column of B.
constexpr int cm_tile_vectors(int nr) {
    int const mv = (kRegs - 4) / (2 * nr + 1);
    return mv < 1 ? 1 : (mv > 4 ? 4 : mv);
}

// MV vectors of complex rows by NR columns.
template <typename C, int MV, int NR>
STRIPES_FORCEINLINE void cm_tile(C *c, int64_t c_rs, int64_t c_cs, C const *a, int64_t lda, C const *bp, int64_t ldb, int64_t k, C beta) {
    using namespace stripes;
    using U              = typename C::value_type;
    constexpr int64_t L  = VecTraits<U>::lanes;
    constexpr int64_t CL = L / 2;
    Vec<U>            sr[MV][NR], si[MV][NR]; // sums of a * re(b) and a * im(b)
    for (int v = 0; v < MV; ++v) {
        for (int j = 0; j < NR; ++j) {
            sr[v][j] = broadcast(U{0});
            si[v][j] = broadcast(U{0});
        }
    }
    for (int64_t kk = 0; kk < k; ++kk) {
        U const *col  = reinterpret_cast<U const *>(a + kk * lda);
        U const *brow = reinterpret_cast<U const *>(bp + kk * ldb);
        Vec<U>   av[MV];
        for (int v = 0; v < MV; ++v) {
            av[v] = loadu(col + v * L);
        }
        for (int j = 0; j < NR; ++j) {
            Vec<U> const br = broadcast(brow[2 * j]);
            Vec<U> const bi = broadcast(brow[2 * j + 1]);
            for (int v = 0; v < MV; ++v) {
                sr[v][j] = fmadd(av[v], br, sr[v][j]);
                si[v][j] = fmadd(av[v], bi, si[v][j]);
            }
        }
    }
    alignas(64) U r[L], i[L];
    for (int j = 0; j < NR; ++j) {
        for (int v = 0; v < MV; ++v) {
            storeu(r, sr[v][j]);
            storeu(i, si[v][j]);
            for (int64_t l = 0; l < CL; ++l) {
                store_one(c + (v * CL + l) * c_rs + j * c_cs, C{r[2 * l] - i[2 * l + 1], r[2 * l + 1] + i[2 * l]}, beta);
            }
        }
    }
}

// All m complex rows of one column block of NR columns.
template <typename C, int NR>
void cm_columns(C *c, int64_t c_rs, int64_t c_cs, C const *a, int64_t lda, C const *bp, int64_t ldb, int64_t m, int64_t k, C beta) {
    constexpr int     MV = cm_tile_vectors(NR);
    constexpr int64_t CL = complex_lanes<C>;
    int64_t           i  = 0;
    for (; i + MV * CL <= m; i += MV * CL) {
        cm_tile<C, MV, NR>(c + i * c_rs, c_rs, c_cs, a + i, lda, bp, ldb, k, beta);
    }
    if constexpr (MV > 1) {
        for (; i + CL <= m; i += CL) {
            cm_tile<C, 1, NR>(c + i * c_rs, c_rs, c_cs, a + i, lda, bp, ldb, k, beta);
        }
    }
    for (; i < m; ++i) {
        m_row<C, NR>(c + i * c_rs, c_cs, a + i, lda, bp, ldb, k, beta);
    }
}

template <typename C, int NR>
void cm_columns_dispatch(int nr, C *c, int64_t c_rs, int64_t c_cs, C const *a, int64_t lda, C const *bp, int64_t ldb, int64_t m, int64_t k,
                         C beta) {
    if constexpr (NR >= 1) {
        if (nr == NR) {
            cm_columns<C, NR>(c, c_rs, c_cs, a, lda, bp, ldb, m, k, beta);
        } else {
            cm_columns_dispatch<C, NR - 1>(nr, c, c_rs, c_cs, a, lda, bp, ldb, m, k, beta);
        }
    }
}

// Rows and widest column block of a K-contiguous complex tile: 2 mr nr accumulators plus mr loads of
// A and 2 nr of B, so 2 x 4 (26 registers) on 32-register rungs and 2 x 2 (14) on 16-register ones.
inline constexpr int kCKTileRows = 2;
inline constexpr int kCKMaxNr    = kRegs == 32 ? 4 : 2;

// MR complex rows by NR columns, over lanes of k.
template <typename C, int MR, int NR>
STRIPES_FORCEINLINE void ck_tile(C *c, int64_t c_rs, int64_t c_cs, C const *a, int64_t lda, C const *bp, C const *bs, int64_t ldb,
                                 int64_t k, C beta) {
    using namespace stripes;
    using U              = typename C::value_type;
    constexpr int64_t L  = VecTraits<U>::lanes;
    constexpr int64_t CL = L / 2;
    Vec<U>            sp[MR][NR], ss[MR][NR]; // sums of a * b and a * swap(b)
    for (int r = 0; r < MR; ++r) {
        for (int j = 0; j < NR; ++j) {
            sp[r][j] = broadcast(U{0});
            ss[r][j] = broadcast(U{0});
        }
    }
    int64_t kk = 0;
    for (; kk + CL <= k; kk += CL) {
        Vec<U> av[MR], bv[NR], sv[NR];
        for (int r = 0; r < MR; ++r) {
            av[r] = loadu(reinterpret_cast<U const *>(a + r * lda + kk));
        }
        for (int j = 0; j < NR; ++j) {
            bv[j] = loadu(reinterpret_cast<U const *>(bp + j * ldb + kk));
            sv[j] = loadu(reinterpret_cast<U const *>(bs + j * ldb + kk));
        }
        for (int r = 0; r < MR; ++r) {
            for (int j = 0; j < NR; ++j) {
                sp[r][j] = fmadd(av[r], bv[j], sp[r][j]);
                ss[r][j] = fmadd(av[r], sv[j], ss[r][j]);
            }
        }
    }
    // a * b holds (ar br, ai bi) per pair and a * swap(b) holds (ar bi, ai br).
    alignas(64) U p[L], q[L];
    C             sum[MR][NR];
    for (int r = 0; r < MR; ++r) {
        for (int j = 0; j < NR; ++j) {
            storeu(p, sp[r][j]);
            storeu(q, ss[r][j]);
            U re{0}, im{0};
            for (int64_t l = 0; l < CL; ++l) {
                re += p[2 * l] - p[2 * l + 1];
                im += q[2 * l] + q[2 * l + 1];
            }
            sum[r][j] = C{re, im};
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

template <typename C, int MR>
void ck_rows(C *c, int64_t c_rs, int64_t c_cs, C const *a, int64_t lda, C const *bp, C const *bs, int64_t ldb, int64_t n, int64_t k,
             C beta) {
    int64_t j = 0;
    for (; j + kCKMaxNr <= n; j += kCKMaxNr) {
        ck_tile<C, MR, kCKMaxNr>(c + j * c_cs, c_rs, c_cs, a, lda, bp + j * ldb, bs + j * ldb, ldb, k, beta);
    }
    [&]<int... R>(std::integer_sequence<int, R...>) {
        int const rem = static_cast<int>(n - j);
        ((rem == R + 1 ? (ck_tile<C, MR, R + 1>(c + j * c_cs, c_rs, c_cs, a, lda, bp + j * ldb, bs + j * ldb, ldb, k, beta), 0) : 0), ...);
    }(std::make_integer_sequence<int, kCKMaxNr - 1>{});
}

// ---- scalar form, for a complex type on a build whose register holds no complex value -----------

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

/// See SkinnyKernel.hpp.
template <typename T>
int64_t skinny_unit_rows(bool m_contig, int64_t k) {
#if defined(EINSUMS_SKINNY_HAVE_SME)
    // The SME tile covers 16 to 64 rows, so K-contiguous units are as tall as an M-contiguous one's
    // groups rather than about 32 KB of A.
    if constexpr (std::is_same_v<T, double>) {
        if (skinny_sme::usable()) {
            return m_contig ? 192 : 128;
        }
    }
#endif
    // M-contiguous: 192 rows, two to eight of the NEON kernel's row groups. K-contiguous: rows of
    // about 32 KB, a multiple of four so the row tiles never straddle units.
    if (m_contig) {
        return 192;
    }
    int64_t const rows = std::clamp<int64_t>(4096 / std::max<int64_t>(k, 1), 4, 256);
    return rows / 4 * 4;
}

#if defined(EINSUMS_SKINNY_HAVE_SME)
/// The double kernel on the SME unit, a group of rows at a time.
inline void sme_block(double *c, int64_t c_rs, int64_t c_cs, double const *a, int64_t lda, bool k_contig, double const *bp, int64_t m,
                      int64_t n, int64_t k, double beta) {
    int64_t const                    group = skinny_sme::group_rows(k);
    thread_local std::vector<double> stage;
    stage.resize(static_cast<size_t>(group * k));
    // The tile reads B one row of k at a time (K x N row-major); the K-contiguous panel is N x K.
    thread_local std::vector<double> bt;
    if (k_contig) {
        bt.resize(static_cast<size_t>(k * n));
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t kk = 0; kk < k; ++kk) {
                bt[static_cast<size_t>(kk * n + j)] = bp[j * k + kk];
            }
        }
        bp = bt.data();
    }
    for (int64_t i0 = 0; i0 < m; i0 += group) {
        int64_t const mi = m - i0 < group ? m - i0 : group;
        skinny_sme::group(c + i0 * c_rs, c_rs, c_cs, k_contig ? a + i0 * lda : a + i0, lda, k_contig, bp, mi, n, k, beta, stage.data());
    }
}
#endif

/// See SkinnyKernel.hpp. Rows are taken a group at a time: the group's rows of A are first copied into
/// a contiguous per-thread buffer of about 64 KB, reading each column's run of the group in one go, and
/// the tiles then run every column block from that buffer in L1. Without the copy each tile would read
/// one cache line from each of the K columns, a page apart, and the reads would run at a fraction of
/// the bandwidth a longer run gets.
template <typename T>
void skinny_m_block(T *c, int64_t c_rs, int64_t c_cs, T const *a, int64_t lda, T const *bp, int64_t m, int64_t n, int64_t k, T beta) {
    using namespace skinny_detail;
#if defined(EINSUMS_SKINNY_HAVE_SME)
    if constexpr (std::is_same_v<T, double>) {
        if (skinny_sme::usable()) {
            sme_block(c, c_rs, c_cs, a, lda, false, bp, m, n, k, beta);
            return;
        }
    }
#endif
    if constexpr (vectorized<T> || complex_vectorized<T>) {
        // Group height: a multiple of 24, which every NEON and AVX2 tile height divides, holding the
        // buffer near 64 KB (72 rows at K = 89, 24 at K = 234), at most 96.
        constexpr int64_t           budget = 65536 / static_cast<int64_t>(sizeof(T));
        int64_t const               group  = std::clamp<int64_t>(budget / k / 24 * 24, 24, 96);
        thread_local std::vector<T> stage;
        stage.resize(static_cast<size_t>(group * k));
        for (int64_t i0 = 0; i0 < m; i0 += group) {
            int64_t const mi = m - i0 < group ? m - i0 : group;
            for (int64_t kk = 0; kk < k; ++kk) {
                std::memcpy(stage.data() + kk * group, a + i0 + kk * lda, static_cast<size_t>(mi) * sizeof(T));
            }
            for (int64_t j0 = 0; j0 < n; j0 += kMaxNr) {
                int const nr = static_cast<int>(n - j0 < kMaxNr ? n - j0 : kMaxNr);
                if constexpr (vectorized<T>) {
                    m_columns_dispatch<T, kMaxNr>(nr, c + i0 * c_rs + j0 * c_cs, c_rs, c_cs, stage.data(), group, bp + j0, n, mi, k, beta);
                } else {
                    cm_columns_dispatch<T, kMaxNr>(nr, c + i0 * c_rs + j0 * c_cs, c_rs, c_cs, stage.data(), group, bp + j0, n, mi, k, beta);
                }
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
#if defined(EINSUMS_SKINNY_HAVE_SME)
    if constexpr (std::is_same_v<T, double>) {
        if (skinny_sme::usable()) {
            sme_block(c, c_rs, c_cs, a, lda, true, bp, m, n, k, beta);
            return;
        }
    }
#endif
    if constexpr (vectorized<T>) {
        int64_t i = 0;
        for (; i + kKTileRows <= m; i += kKTileRows) {
            k_rows<T, kKTileRows>(c + i * c_rs, c_rs, c_cs, a + i * lda, lda, bp, k, n, k, beta);
        }
        for (; i < m; ++i) {
            k_rows<T, 1>(c + i * c_rs, c_rs, c_cs, a + i * lda, lda, bp, k, n, k, beta);
        }
    } else if constexpr (complex_vectorized<T>) {
        T const *bs = bp + n * k;
        int64_t  i  = 0;
        for (; i + kCKTileRows <= m; i += kCKTileRows) {
            ck_rows<T, kCKTileRows>(c + i * c_rs, c_rs, c_cs, a + i * lda, lda, bp, bs, k, n, k, beta);
        }
        for (; i < m; ++i) {
            ck_rows<T, 1>(c + i * c_rs, c_rs, c_cs, a + i * lda, lda, bp, bs, k, n, k, beta);
        }
    } else {
        k_block_scalar(c, c_rs, c_cs, a, lda, bp, m, n, k, beta);
    }
}

} // namespace EINSUMS_SKINNY_KERNEL_NS
EINSUMS_NAMESPACE_END(packed_gemm)
