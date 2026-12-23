//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/BLAS.hpp>
#include <Einsums/ComputeGraph/Detail/BatchedGemm.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraphTypes/Descriptors.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Profile.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief Shared executor for @ref OpKind::GroupedBatchedGemm nodes.
 *
 * The same contract as @ref make_batched_gemm_executor and for the same
 * reason: more than one producer builds these nodes (`cg::grouped_batched_gemm`
 * today, the GEMMBatching pass later), and two copies of the dispatch would
 * drift. Pointers are re-extracted on every call rather than baked in, because
 * `Graph::rebind` and the MemoryPlanning arena can both move a tensor's storage
 * between executions.
 *
 * What it adds over the uniform node is that the shape parameters are per
 * group. The product each group computes is fixed at capture; the pointers,
 * storage orders and leading dimensions are read from the live operands at
 * every execution.
 */

/// Whether to time each group separately instead of issuing one grouped call.
///
/// Reading it costs a config lookup, so the executor asks once at capture.
EINSUMS_EXPORT bool grouped_gemm_group_profiling();

/// The products a grouped batch computes, one per shape group, typed.
///
/// Built once when the node is captured. Nothing here depends on where or how the operands are
/// stored, which is exactly why it can outlive a `rebind`: the leading dimensions of the
/// descriptor are deliberately not carried over.
template <typename T>
struct GroupedGemmPlan {
    std::vector<GemmGroup>   groups; ///< The extents, flags and member range of each group.
    std::vector<T>           alpha, beta;
    std::vector<std::string> labels;
    std::vector<int>         group_of; ///< The group of each flattened member.
};

template <typename T>
GroupedGemmPlan<T> make_grouped_gemm_plan(GroupedBatchedGemmDescriptor const &d) {
    GroupedGemmPlan<T> p;
    p.groups = d.groups;
    p.labels = d.labels;
    p.alpha.reserve(d.groups.size());
    p.beta.reserve(d.groups.size());
    p.group_of.resize(static_cast<std::size_t>(d.total));
    for (std::size_t g = 0; g < d.groups.size(); ++g) {
        // The descriptor carries the full complex prefactor; preserve both
        // parts, a phase factor must not be truncated to its real part.
        p.alpha.push_back(narrow_prefactor<T>(d.groups[g].alpha));
        p.beta.push_back(narrow_prefactor<T>(d.groups[g].beta));
        std::fill_n(p.group_of.begin() + d.groups[g].first, d.groups[g].count, static_cast<int>(g));
    }
    return p;
}

/**
 * @brief Resolve every member from its live operands and issue the call, in one pass.
 *
 * The walk is threaded for the same reason the uniform node's is: each pointer
 * is three dependent loads over separate allocations, so a few thousand members
 * walk a few thousand cache misses with nothing to prefetch. Guarded on
 * @c omp_in_parallel because the OpenMP executor already replays whole graphs as
 * a team, and nesting a second one inside a node is how the OpenMP-built
 * OpenBLAS gets miscomputed.
 *
 * A BLAS group carries one set of flags and leading dimensions. A rebind can
 * leave the members of a shape group with different ones, and that group is then
 * passed as several, still inside the one call.
 *
 * @param a_of,b_of,c_of Callables from a flattened member's index to its @ref MatrixRef.
 */
template <typename T, typename AOf, typename BOf, typename COf>
void run_grouped_batched_gemm(GroupedGemmPlan<T> const &p, AOf const &a_of, BOf const &b_of, COf const &c_of, bool profile_groups) {
    int const total = static_cast<int>(p.group_of.size());

    std::vector<T const *>       a_arr(total);
    std::vector<T const *>       b_arr(total);
    std::vector<T *>             c_arr(total);
    std::vector<ColumnMajorGemm> calls(total);
    int                          refused = total; // the first member BLAS cannot express

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) reduction(min : refused) if (!omp_in_parallel())
#endif
    for (int i = 0; i < total; ++i) {
        GemmGroup const         &g    = p.groups[p.group_of[i]];
        MatrixRef<T const> const a    = a_of(i);
        MatrixRef<T const> const b    = b_of(i);
        MatrixRef<T> const       c    = c_of(i);
        auto const               call = normalize_gemm<T>(g.trans_a, g.trans_b, g.m, g.n, g.k, a, b, c);
        if (!call) {
            refused = std::min(refused, i);
            continue;
        }
        calls[i] = *call;
        a_arr[i] = call->swap_ab ? b.data : a.data;
        b_arr[i] = call->swap_ab ? a.data : b.data;
        c_arr[i] = c.data;
    }
    if (refused < total) {
        throw_member_not_addressable(refused);
    }

    // Consecutive members of one shape group that need the same call form one BLAS group.
    std::vector<char>        transa, transb;
    std::vector<blas::int_t> m, n, k, lda, ldb, ldc, size;
    std::vector<T>           alpha, beta;
    std::vector<int>         first;
    for (int i = 0; i < total; ++i) {
        int const g = p.group_of[i];
        if (i > 0 && g == p.group_of[i - 1] && calls[i] == calls[i - 1]) {
            ++size.back();
            continue;
        }
        ColumnMajorGemm const &call = calls[i];
        transa.push_back(call.trans_a);
        transb.push_back(call.trans_b);
        m.push_back(call.m);
        n.push_back(call.n);
        k.push_back(call.k);
        lda.push_back(call.lda);
        ldb.push_back(call.ldb);
        ldc.push_back(call.ldc);
        size.push_back(1);
        alpha.push_back(p.alpha[g]);
        beta.push_back(p.beta[g]);
        first.push_back(i);
    }

    if (!profile_groups) {
        blas::gemm_batch_grouped<T>(transa.data(), transb.data(), m.data(), n.data(), k.data(), alpha.data(), a_arr.data(), lda.data(),
                                    b_arr.data(), ldb.data(), beta.data(), c_arr.data(), ldc.data(), static_cast<blas::int_t>(size.size()),
                                    size.data());
        return;
    }

    // Group profiling deliberately does NOT time the grouped call: there is no
    // way to attribute one parallel loop's wall time to the groups inside it
    // without a clock read per member. It runs the batch the way this node's
    // ancestors did instead, one uniform call per group under its own zone, so
    // the per-shape breakdown that made these investigations possible is one
    // flag away.
    //
    // The consequence is that a profiled run measures a DIFFERENT execution:
    // the whole point of the grouped node is that the looped form is slower.
    // Read the breakdown for where the arithmetic is, never for what the node
    // costs.
    for (std::size_t r = 0; r < size.size(); ++r) {
        int const  off = first[r];
        auto const g   = static_cast<std::size_t>(p.group_of[off]);
        WAGGLE_ZONE_DYNAMIC(g < p.labels.size() ? p.labels[g] : fmt::format("group {}", g));
        blas::gemm_batch<T>(transa[r], transb[r], m[r], n[r], k[r], alpha[r], a_arr.data() + off, lda[r], b_arr.data() + off, ldb[r],
                            beta[r], c_arr.data() + off, ldc[r], size[r]);
    }
}

/**
 * @brief Build the node executor for a @ref GroupedBatchedGemmDescriptor.
 *
 * @param d The product each group computes, and the element type.
 * @param a_ops,b_ops,c_ops Per-member operands, flattened in group order so
 *          that @ref GemmGroup::first indexes them.
 */
inline std::function<void()> make_grouped_batched_gemm_executor(GroupedBatchedGemmDescriptor const &d, BatchedGemmOperands a_ops,
                                                                BatchedGemmOperands b_ops, BatchedGemmOperands c_ops) {
    bool const profile = grouped_gemm_group_profiling();

    // The plan is typed, so it is built here, once, under the same dispatch the
    // uniform node uses. Only what the live operands say moves afterwards.
    return dispatch_blas_scalar(d.scalar, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [p = make_grouped_gemm_plan<T>(d), a_ops = std::move(a_ops), b_ops = std::move(b_ops), c_ops = std::move(c_ops), profile]() {
            run_grouped_batched_gemm<T>(
                p, [&](int i) { return as_const_ref(a_ops[i].matrix<T>()); }, [&](int i) { return as_const_ref(b_ops[i].matrix<T>()); },
                [&](int i) { return c_ops[i].matrix<T>(); }, profile);
        };
    });
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
