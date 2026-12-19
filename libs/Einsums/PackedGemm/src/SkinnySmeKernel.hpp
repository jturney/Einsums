//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The skinny GEMM on the SME unit, for double. Private implementation header (src, not installed):
// included only by SkinnyKernelImpl.cpp, and only in the `sme` rung's copy, which is compiled with
// +sme2+sme-f64f64.
//
// One tile shape serves both layouts of A. A group of rows of A is first laid out in a buffer with
// rows contiguous and one run per k (a copy for M-contiguous A, a transpose through ZA for
// K-contiguous A), and outer-product tiles then run over the buffer: per k, TR vectors of rows of A
// and TC vectors of the B panel's row k, and TR * TC FMOPA rank-1 updates into the eight ZA64
// tiles, which hold the whole tile of C for the whole sum. Everything runs in streaming mode, whose
// loads and stores go through the SME unit and L2 rather than the core's L1, so the buffer is sized
// for L2.
//
// Each element of C is a chain of fused multiply-adds over k in order, started from zero, then
// combined with beta * C in one fused multiply-add: the same arithmetic as the NEON M-contiguous tile,
// and like it independent of how rows are blocked.

#ifndef EINSUMS_SKINNY_KERNEL_NS
#    error "SkinnySmeKernel.hpp requires EINSUMS_SKINNY_KERNEL_NS to be defined before inclusion"
#endif

#include <Einsums/Config/Namespace.hpp>

#include <arm_sme.h>
#include <cstdint>

EINSUMS_NAMESPACE_BEGIN(packed_gemm)
namespace EINSUMS_SKINNY_KERNEL_NS {

namespace skinny_sme {

// Largest streaming vector length the store buffer allows: 2048 bits.
inline constexpr int64_t kMaxVl = 32;

// One A vector (rows r * vl ...) of the tile, or nothing past TR.
#define EINSUMS_SKINNY_SME_A(r)                                                                                                            \
    [[maybe_unused]] svbool_t const    pr##r = svwhilelt_b64_s64((r) * vl, mr_eff);                                                        \
    [[maybe_unused]] svfloat64_t const a##r  = TR > (r) ? svld1_f64(pr##r, col + (r) * vl) : svdup_f64(0.0);

#define EINSUMS_SKINNY_SME_B(cc)                                                                                                           \
    [[maybe_unused]] svfloat64_t const b##cc = TC > (cc) ? svld1_f64(pc##cc, brow + (cc) * vl) : svdup_f64(0.0);

#define EINSUMS_SKINNY_SME_MOPA(r, cc)                                                                                                     \
    if constexpr (TR > (r) && TC > (cc)) {                                                                                                 \
        svmopa_za64_f64_m((r) * TC + (cc), pr##r, pc##cc, a##r, b##cc);                                                                    \
    }

// Write vertical slice `slice` of ZA tile (r, cc): rows r * vl ... of column j of C.
#define EINSUMS_SKINNY_SME_STORE(r, cc)                                                                                                    \
    if constexpr (TR > (r) && TC > (cc)) {                                                                                                 \
        if ((cc) * vl + slice < nr_eff && (r) * vl < mr_eff) {                                                                             \
            int64_t const  j    = (cc) * vl + slice;                                                                                       \
            svbool_t const prow = svwhilelt_b64_s64((r) * vl, mr_eff);                                                                     \
            if (c_rs == 1) {                                                                                                               \
                double *dst = c + (r) * vl + j * c_cs;                                                                                     \
                if (beta == 0.0) {                                                                                                         \
                    svst1_ver_za64((r) * TC + (cc), static_cast<uint32_t>(slice), prow, dst);                                              \
                } else {                                                                                                                   \
                    svfloat64_t z = svread_ver_za64_f64_m(svdup_f64(0.0), prow, (r) * TC + (cc), static_cast<uint32_t>(slice));            \
                    z             = svmla_f64_x(prow, z, svld1_f64(prow, dst), svdup_f64(beta));                                           \
                    svst1_f64(prow, dst, z);                                                                                               \
                }                                                                                                                          \
            } else {                                                                                                                       \
                svfloat64_t const z = svread_ver_za64_f64_m(svdup_f64(0.0), prow, (r) * TC + (cc), static_cast<uint32_t>(slice));          \
                svst1_f64(svptrue_b64(), buf, z);                                                                                          \
                int64_t const rows = mr_eff - (r) * vl < vl ? mr_eff - (r) * vl : vl;                                                      \
                for (int64_t l = 0; l < rows; ++l) {                                                                                       \
                    double *dst = c + ((r) * vl + l) * c_rs + j * c_cs;                                                                    \
                    *dst        = beta == 0.0 ? buf[l] : beta * *dst + buf[l];                                                             \
                }                                                                                                                          \
            }                                                                                                                              \
        }                                                                                                                                  \
    }

/// @brief One tile: @p mr_eff rows (at most TR vectors) by @p nr_eff columns (at most TC vectors) of
/// C, summed over @p k from the row buffer @p s (row i, step kk at ``s[kk * lds + i]``) and the B
/// panel @p bp (``bp[kk * ldb + j]``).
template <int TR, int TC>
__attribute__((always_inline)) inline void tile(double const *s, int64_t lds, double const *bp, int64_t ldb, int64_t k, int64_t mr_eff,
                                                int64_t nr_eff, double *c, int64_t c_rs, int64_t c_cs, double beta,
                                                double *buf) __arm_streaming __arm_inout("za") {
    static_assert(TR * TC <= 8 && TR <= 8 && TC <= 4, "a tile uses at most the eight ZA64 tiles");
    int64_t const                   vl  = static_cast<int64_t>(svcntd());
    [[maybe_unused]] svbool_t const pc0 = svwhilelt_b64_s64(0, nr_eff);
    [[maybe_unused]] svbool_t const pc1 = svwhilelt_b64_s64(vl, nr_eff);
    [[maybe_unused]] svbool_t const pc2 = svwhilelt_b64_s64(2 * vl, nr_eff);
    [[maybe_unused]] svbool_t const pc3 = svwhilelt_b64_s64(3 * vl, nr_eff);

    svzero_za();
    for (int64_t kk = 0; kk < k; ++kk) {
        double const *col  = s + kk * lds;
        double const *brow = bp + kk * ldb;
        EINSUMS_SKINNY_SME_A(0)
        EINSUMS_SKINNY_SME_A(1)
        EINSUMS_SKINNY_SME_A(2)
        EINSUMS_SKINNY_SME_A(3)
        EINSUMS_SKINNY_SME_A(4)
        EINSUMS_SKINNY_SME_A(5)
        EINSUMS_SKINNY_SME_A(6)
        EINSUMS_SKINNY_SME_A(7)
        EINSUMS_SKINNY_SME_B(0)
        EINSUMS_SKINNY_SME_B(1)
        EINSUMS_SKINNY_SME_B(2)
        EINSUMS_SKINNY_SME_B(3)
        EINSUMS_SKINNY_SME_MOPA(0, 0)
        EINSUMS_SKINNY_SME_MOPA(0, 1)
        EINSUMS_SKINNY_SME_MOPA(0, 2)
        EINSUMS_SKINNY_SME_MOPA(0, 3)
        EINSUMS_SKINNY_SME_MOPA(1, 0)
        EINSUMS_SKINNY_SME_MOPA(1, 1)
        EINSUMS_SKINNY_SME_MOPA(1, 2)
        EINSUMS_SKINNY_SME_MOPA(1, 3)
        EINSUMS_SKINNY_SME_MOPA(2, 0)
        EINSUMS_SKINNY_SME_MOPA(2, 1)
        EINSUMS_SKINNY_SME_MOPA(3, 0)
        EINSUMS_SKINNY_SME_MOPA(3, 1)
        EINSUMS_SKINNY_SME_MOPA(4, 0)
        EINSUMS_SKINNY_SME_MOPA(5, 0)
        EINSUMS_SKINNY_SME_MOPA(6, 0)
        EINSUMS_SKINNY_SME_MOPA(7, 0)
    }
    for (int64_t slice = 0; slice < vl; ++slice) {
        EINSUMS_SKINNY_SME_STORE(0, 0)
        EINSUMS_SKINNY_SME_STORE(0, 1)
        EINSUMS_SKINNY_SME_STORE(0, 2)
        EINSUMS_SKINNY_SME_STORE(0, 3)
        EINSUMS_SKINNY_SME_STORE(1, 0)
        EINSUMS_SKINNY_SME_STORE(1, 1)
        EINSUMS_SKINNY_SME_STORE(1, 2)
        EINSUMS_SKINNY_SME_STORE(1, 3)
        EINSUMS_SKINNY_SME_STORE(2, 0)
        EINSUMS_SKINNY_SME_STORE(2, 1)
        EINSUMS_SKINNY_SME_STORE(3, 0)
        EINSUMS_SKINNY_SME_STORE(3, 1)
        EINSUMS_SKINNY_SME_STORE(4, 0)
        EINSUMS_SKINNY_SME_STORE(5, 0)
        EINSUMS_SKINNY_SME_STORE(6, 0)
        EINSUMS_SKINNY_SME_STORE(7, 0)
    }
}

#undef EINSUMS_SKINNY_SME_A
#undef EINSUMS_SKINNY_SME_B
#undef EINSUMS_SKINNY_SME_MOPA
#undef EINSUMS_SKINNY_SME_STORE

/// @brief Every row tile of one column block: TC vectors of columns, and the most row vectors that
/// leave the eight ZA64 tiles enough (8 by 1, 4 by 2, 2 by 3 or 4).
template <int TC>
__attribute__((always_inline)) inline void column_block(double const *s, int64_t lds, double const *bp, int64_t ldb, int64_t m, int64_t k,
                                                        int64_t nr, double *c, int64_t c_rs, int64_t c_cs, double beta,
                                                        double *buf) __arm_streaming __arm_inout("za") {
    constexpr int TR = TC == 1 ? 8 : (TC == 2 ? 4 : 2);
    int64_t const vl = static_cast<int64_t>(svcntd());
    for (int64_t i = 0; i < m; i += TR * vl) {
        int64_t const mr = m - i < TR * vl ? m - i : TR * vl;
        tile<TR, TC>(s + i, lds, bp, ldb, k, mr, nr, c + i * c_rs, c_rs, c_cs, beta, buf);
    }
}

/// @brief One group of @p m rows: lay A's rows out in @p stage (``stage[kk * m + i]``), then run every
/// tile over it. A is ``a[i + kk * lda]`` when @p k_contig is false and ``a[kk + i * lda]`` when it is
/// true; the transpose goes through ZA tile 0 a vl x vl block at a time, before any tile uses ZA.
__arm_new("za") __arm_locally_streaming inline void group(double *c, int64_t c_rs, int64_t c_cs, double const *a, int64_t lda,
                                                          bool k_contig, double const *bp, int64_t m, int64_t n, int64_t k, double beta,
                                                          double *stage) {
    int64_t const vl = static_cast<int64_t>(svcntd());
    if (!k_contig) {
        for (int64_t kk = 0; kk < k; ++kk) {
            for (int64_t i = 0; i < m; i += vl) {
                svbool_t const p = svwhilelt_b64_s64(i, m);
                svst1_f64(p, stage + kk * m + i, svld1_f64(p, a + kk * lda + i));
            }
        }
    } else {
        for (int64_t i0 = 0; i0 < m; i0 += vl) {
            int64_t const  rows = m - i0 < vl ? m - i0 : vl;
            svbool_t const prow = svwhilelt_b64_s64(0, rows);
            for (int64_t k0 = 0; k0 < k; k0 += vl) {
                int64_t const  ks = k - k0 < vl ? k - k0 : vl;
                svbool_t const pk = svwhilelt_b64_s64(0, ks);
                for (int64_t r = 0; r < rows; ++r) {
                    svld1_hor_za64(0, static_cast<uint32_t>(r), pk, a + (i0 + r) * lda + k0);
                }
                for (int64_t q = 0; q < ks; ++q) {
                    svst1_ver_za64(0, static_cast<uint32_t>(q), prow, stage + (k0 + q) * m + i0);
                }
            }
        }
    }

    double buf[kMaxVl];
    for (int64_t j0 = 0; j0 < n; j0 += 4 * vl) {
        int64_t const nr = n - j0 < 4 * vl ? n - j0 : 4 * vl;
        int64_t const tc = (nr + vl - 1) / vl;
        double       *cj = c + j0 * c_cs;
        double const *bj = bp + j0;
        if (tc == 1) {
            column_block<1>(stage, m, bj, n, m, k, nr, cj, c_rs, c_cs, beta, buf);
        } else if (tc == 2) {
            column_block<2>(stage, m, bj, n, m, k, nr, cj, c_rs, c_cs, beta, buf);
        } else if (tc == 3) {
            column_block<3>(stage, m, bj, n, m, k, nr, cj, c_rs, c_cs, beta, buf);
        } else {
            column_block<4>(stage, m, bj, n, m, k, nr, cj, c_rs, c_cs, beta, buf);
        }
    }
}

/// Whether this CPU's streaming vector length fits the store buffer.
inline bool usable() {
    return static_cast<int64_t>(svcntsd()) <= kMaxVl;
}

/// Rows of one group, held to about 1 MB of buffer: enough rows for whole tiles, few enough that the
/// buffer of every thread on a cluster stays in L2. Depends on @p k only.
inline int64_t group_rows(int64_t k) {
    int64_t const rows = (int64_t{1} << 17) / (k < 1 ? 1 : k) / 16 * 16;
    return rows < 16 ? 16 : (rows > 256 ? 256 : rows);
}

} // namespace skinny_sme

} // namespace EINSUMS_SKINNY_KERNEL_NS
EINSUMS_NAMESPACE_END(packed_gemm)
