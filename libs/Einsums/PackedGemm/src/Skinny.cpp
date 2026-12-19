//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/PackedGemm/Options.hpp>
#include <Einsums/PackedGemm/Skinny.hpp>
#include <Einsums/PackedGemm/SkinnyKernel.hpp>

#include <algorithm>
#include <complex>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

EINSUMS_NAMESPACE_BEGIN(packed_gemm)

namespace {

// Rows of C in one unit of work. M-contiguous A: 192 rows, two to eight of the kernel's row groups,
// each copied into L1 one column run at a time; the B0 probes read such runs at 62 to 73 GB/s from
// four threads. K-contiguous A:
// rows of about 32 KB, a multiple of four so the kernel's row tiles never straddle units. Both depend
// on the shape only, which is what keeps the result independent of the thread count.
int64_t unit_rows(bool m_contig, int64_t k) {
    if (m_contig) {
        return 192;
    }
    int64_t const rows = std::clamp<int64_t>(4096 / std::max<int64_t>(k, 1), 4, 256);
    return rows / 4 * 4;
}

template <typename T>
void scale_only(SkinnyLayout const &l, T c_pf, T *c, int64_t outer) {
    std::vector<int64_t> idx(l.outer_dims.size(), 0);
    for (int64_t o = 0; o < outer; ++o) {
        int64_t off = 0;
        for (size_t d = 0; d < idx.size(); ++d) {
            off += idx[d] * l.outer_c[d];
        }
        for (int64_t j = 0; j < l.n; ++j) {
            for (int64_t i = 0; i < l.m; ++i) {
                T &x = c[off + i * l.c_rs + j * l.c_cs];
                x    = c_pf == T{0} ? T{0} : c_pf * x;
            }
        }
        for (size_t d = 0; d < idx.size(); ++d) {
            if (++idx[d] < l.outer_dims[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
}

} // namespace

template <typename T>
void skinny_gemm(SkinnyLayout const &l, T c_pf, T *c, T alpha, T const *a, T const *b) {
    if (l.m < 0 || l.n < 0 || l.k < 0) {
        throw std::invalid_argument("skinny_gemm: negative extent");
    }
    if (l.outer_a.size() != l.outer_dims.size() || l.outer_c.size() != l.outer_dims.size()) {
        throw std::invalid_argument("skinny_gemm: the outer stride lists must match the outer extents");
    }
    int64_t outer = 1;
    for (int64_t const d : l.outer_dims) {
        if (d < 0) {
            throw std::invalid_argument("skinny_gemm: negative extent");
        }
        outer *= d;
    }
    if (l.m == 0 || l.n == 0 || outer == 0) {
        return;
    }
    if (l.k == 0 || alpha == T{0}) {
        scale_only(l, c_pf, c, outer);
        return;
    }
    if (l.a_rs != 1 && l.a_cs != 1) {
        throw std::invalid_argument("skinny_gemm: one of A's strides must be 1");
    }
    bool const    m_contig = l.a_rs == 1;
    int64_t const lda      = m_contig ? l.a_cs : l.a_rs;

    // B scaled by alpha, in the order the kernel reads it.
    std::vector<T> bp(static_cast<size_t>(l.k * l.n));
    for (int64_t j = 0; j < l.n; ++j) {
        for (int64_t kk = 0; kk < l.k; ++kk) {
            T const v                                                       = alpha * b[kk * l.b_rs + j * l.b_cs];
            bp[static_cast<size_t>(m_contig ? kk * l.n + j : j * l.k + kk)] = v;
        }
    }
    SkinnyBlockFn<T> const fn = m_contig ? skinny_m_block_entry<T>() : skinny_k_block_entry<T>();

    int64_t const rows   = unit_rows(m_contig, l.k);
    int64_t const blocks = (l.m + rows - 1) / rows;
    int64_t const units  = outer * blocks;
    int64_t const rank   = static_cast<int64_t>(l.outer_dims.size());

#ifdef _OPENMP
    // Same sizing as the stream route: enough elements of A per thread to pay for the region.
    int const threads = static_cast<int>(
        std::clamp<int64_t>(outer * l.m * l.k / config::get(option::PackedGemmStreamElemsPerThread), 1, omp_get_max_threads()));
    // Several units per grab, so a team on mixed cores still balances without a grab per unit.
    int64_t const grab = std::max<int64_t>(1, units / (static_cast<int64_t>(threads) * 16));
#    pragma omp   parallel for num_threads(threads) schedule(dynamic, grab) if (threads > 1)
#endif
    for (int64_t u = 0; u < units; ++u) {
        int64_t o    = u / blocks;
        int64_t aoff = 0, coff = 0;
        for (int64_t d = 0; d < rank; ++d) {
            int64_t const ix = o % l.outer_dims[static_cast<size_t>(d)];
            o /= l.outer_dims[static_cast<size_t>(d)];
            aoff += ix * l.outer_a[static_cast<size_t>(d)];
            coff += ix * l.outer_c[static_cast<size_t>(d)];
        }
        int64_t const i0 = (u % blocks) * rows;
        int64_t const mb = std::min(rows, l.m - i0);
        fn(c + coff + i0 * l.c_rs, l.c_rs, l.c_cs, a + aoff + i0 * l.a_rs, lda, bp.data(), mb, l.n, l.k, c_pf);
    }
}

#define EINSUMS_SKINNY_GEMM_INSTANTIATE(T)                                                                                                 \
    template EINSUMS_EXPORT void skinny_gemm<T>(SkinnyLayout const &, T, T *, T, T const *, T const *);

EINSUMS_SKINNY_GEMM_INSTANTIATE(float)
EINSUMS_SKINNY_GEMM_INSTANTIATE(double)
EINSUMS_SKINNY_GEMM_INSTANTIATE(std::complex<float>)
EINSUMS_SKINNY_GEMM_INSTANTIATE(std::complex<double>)

#undef EINSUMS_SKINNY_GEMM_INSTANTIATE

EINSUMS_NAMESPACE_END(packed_gemm)
