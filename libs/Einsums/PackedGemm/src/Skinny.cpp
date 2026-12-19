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
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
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

    // B scaled by alpha, in the order the kernel reads it. A complex K-contiguous kernel also reads B
    // with each element's real and imaginary parts exchanged, as a second panel after the first.
    constexpr bool is_complex = !std::is_floating_point_v<T>;
    bool const     swapped    = is_complex && !m_contig;
    std::vector<T> bp(static_cast<size_t>(l.k * l.n * (swapped ? 2 : 1)));
    for (int64_t j = 0; j < l.n; ++j) {
        for (int64_t kk = 0; kk < l.k; ++kk) {
            T const      v  = alpha * b[kk * l.b_rs + j * l.b_cs];
            size_t const at = static_cast<size_t>(m_contig ? kk * l.n + j : j * l.k + kk);
            bp[at]          = v;
            if constexpr (is_complex) {
                if (swapped) {
                    bp[at + static_cast<size_t>(l.k * l.n)] = T{v.imag(), v.real()};
                }
            }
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

namespace {

struct SkinnyAxis {
    std::string const *name;
    int64_t            dim;
    int64_t            stride;
};

// The axes of extent above one, or nothing for a zero extent, a repeated letter, or mismatched lists.
std::optional<std::vector<SkinnyAxis>> skinny_axes(OperandLayout const &op) {
    if (op.dims.size() != op.indices.size() || op.strides.size() != op.indices.size()) {
        return std::nullopt;
    }
    std::vector<SkinnyAxis> out;
    for (size_t d = 0; d < op.indices.size(); ++d) {
        for (size_t e = 0; e < d; ++e) {
            if (op.indices[e] == op.indices[d]) {
                return std::nullopt;
            }
        }
        if (op.dims[d] <= 0) {
            return std::nullopt;
        }
        if (op.dims[d] > 1) {
            out.push_back({&op.indices[d], op.dims[d], op.strides[d]});
        }
    }
    return out;
}

SkinnyAxis const *find_axis(std::vector<SkinnyAxis> const &axes, std::string const &name) {
    for (auto const &ax : axes) {
        if (*ax.name == name) {
            return &ax;
        }
    }
    return nullptr;
}

// Sort @p group by its own strides, then check it is one run there and, in the same order, in
// @p also. Returns the run's extent, or zero when it is not one run.
int64_t one_run(std::vector<SkinnyAxis> &group, std::vector<SkinnyAxis> const &also) {
    std::ranges::sort(group, [](SkinnyAxis const &l, SkinnyAxis const &r) { return l.stride < r.stride; });
    int64_t extent = 1;
    for (size_t g = 0; g < group.size(); ++g) {
        if (g > 0 && group[g].stride != group[g - 1].stride * group[g - 1].dim) {
            return 0;
        }
        if (g > 0 && find_axis(also, *group[g].name)->stride != find_axis(also, *group[g - 1].name)->stride * group[g - 1].dim) {
            return 0;
        }
        extent *= group[g].dim;
    }
    return extent;
}

// The plan with @p x as the large operand and @p y as the small one.
std::optional<SkinnyPlan> plan_oriented(std::vector<SkinnyAxis> const &c, std::vector<SkinnyAxis> const &x,
                                        std::vector<SkinnyAxis> const &y) {
    std::vector<SkinnyAxis> free_x, free_y, k_x;
    for (auto const &ax : c) {
        bool const in_x = find_axis(x, *ax.name) != nullptr, in_y = find_axis(y, *ax.name) != nullptr;
        if (in_x == in_y) {
            return std::nullopt; // a batch index, or one in neither operand
        }
        (in_x ? free_x : free_y).push_back(*(in_x ? find_axis(x, *ax.name) : find_axis(y, *ax.name)));
    }
    for (auto const &ax : x) {
        if (find_axis(c, *ax.name) == nullptr) {
            if (find_axis(y, *ax.name) == nullptr) {
                return std::nullopt; // summed over one operand alone
            }
            k_x.push_back(ax);
        }
    }
    for (auto const &ax : y) {
        if (find_axis(c, *ax.name) == nullptr && find_axis(x, *ax.name) == nullptr) {
            return std::nullopt;
        }
    }
    if (free_x.empty() || free_y.empty() || k_x.empty()) {
        return std::nullopt;
    }

    SkinnyPlan    plan;
    SkinnyLayout &l = plan.layout;

    // The columns: one run in the small operand, and in C in the same order.
    l.n = one_run(free_y, c);
    if (l.n == 0) {
        return std::nullopt;
    }
    l.b_cs = free_y.front().stride;
    l.c_cs = find_axis(c, *free_y.front().name)->stride;

    // The sum: one run in the large operand, and in the small one in the same order.
    l.k = one_run(k_x, y);
    if (l.k == 0) {
        return std::nullopt;
    }
    l.a_cs = k_x.front().stride;
    l.b_rs = find_axis(y, *k_x.front().name)->stride;

    // The rows: the run of the large operand's free axes from its smallest stride, as far as it
    // stays one run in both it and C; the rest are outer axes.
    std::ranges::sort(free_x, [](SkinnyAxis const &lhs, SkinnyAxis const &rhs) { return lhs.stride < rhs.stride; });
    bool const m_contig = free_x.front().stride == 1;
    if (!m_contig && l.a_cs != 1) {
        return std::nullopt;
    }
    size_t run = 1;
    while (run < free_x.size() && free_x[run].stride == free_x[run - 1].stride * free_x[run - 1].dim &&
           find_axis(c, *free_x[run].name)->stride == find_axis(c, *free_x[run - 1].name)->stride * free_x[run - 1].dim) {
        ++run;
    }
    l.m    = 1;
    l.a_rs = free_x.front().stride;
    l.c_rs = find_axis(c, *free_x.front().name)->stride;
    for (size_t r = 0; r < run; ++r) {
        l.m *= free_x[r].dim;
    }
    for (size_t r = run; r < free_x.size(); ++r) {
        l.outer_dims.push_back(free_x[r].dim);
        l.outer_a.push_back(free_x[r].stride);
        l.outer_c.push_back(find_axis(c, *free_x[r].name)->stride);
    }

    plan.k_contiguous = !m_contig;
    plan.large_elems  = 1;
    for (auto const &ax : x) {
        plan.large_elems *= ax.dim;
    }
    return plan;
}

} // namespace

std::optional<SkinnyPlan> plan_skinny_gemm(OperandLayout const &C, OperandLayout const &A, OperandLayout const &B) {
    auto const c = skinny_axes(C), a = skinny_axes(A), b = skinny_axes(B);
    if (!c || !a || !b) {
        return std::nullopt;
    }
    // Columns each operand would contribute as the small one.
    auto const columns = [&](std::vector<SkinnyAxis> const &y, std::vector<SkinnyAxis> const &x) {
        int64_t n = 1;
        for (auto const &ax : *c) {
            if (find_axis(y, *ax.name) != nullptr && find_axis(x, *ax.name) == nullptr) {
                n *= ax.dim;
            }
        }
        return n;
    };
    bool const a_small = columns(*a, *b) < columns(*b, *a);
    auto       plan    = a_small ? plan_oriented(*c, *b, *a) : plan_oriented(*c, *a, *b);
    if (plan) {
        plan->swap_ab = a_small;
    }
    return plan;
}

#define EINSUMS_SKINNY_GEMM_INSTANTIATE(T)                                                                                                 \
    template EINSUMS_EXPORT void skinny_gemm<T>(SkinnyLayout const &, T, T *, T, T const *, T const *);

EINSUMS_SKINNY_GEMM_INSTANTIATE(float)
EINSUMS_SKINNY_GEMM_INSTANTIATE(double)
EINSUMS_SKINNY_GEMM_INSTANTIATE(std::complex<float>)
EINSUMS_SKINNY_GEMM_INSTANTIATE(std::complex<double>)

#undef EINSUMS_SKINNY_GEMM_INSTANTIATE

EINSUMS_NAMESPACE_END(packed_gemm)
