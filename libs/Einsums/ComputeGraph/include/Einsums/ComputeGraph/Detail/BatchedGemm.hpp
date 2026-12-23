//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/BLAS.hpp>
#include <Einsums/ComputeGraph/Detail/BlasAddressable.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraphTypes/Descriptors.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <complex>
#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief Shared executor for @ref OpKind::BatchedGemm nodes.
 *
 * Two producers build these nodes and must agree exactly on how they run: the
 * GEMMBatching pass, which fuses independent 2D einsums after the fact, and
 * ``cg::batched_gemm``, which lets a caller emit the fused form directly. The
 * dispatch lives here so the two cannot drift.
 *
 * Pointers are re-extracted on every call rather than baked in, because
 * ``Graph::rebind`` and the MemoryPlanning arena can both move a tensor's
 * storage between executions.
 */

/**
 * @brief One batch member's operand: where to read it from, and how far in.
 *
 * Data, not a closure. The accessor reaches the operand's live geometry through
 * the graph's slot, so ``Graph::rebind``, ``Graph::redirect_slot`` and the
 * MemoryPlanning arena are all honored without the producer of the node having
 * baked a pointer; @ref offset is how the *blocked* forms address one block of
 * a shared destination without materializing a view per member.
 *
 * @see OperandAccessor
 */
struct BatchedGemmOperand {
    OperandAccessor accessor;  ///< Resolves the operand's live @c TensorImpl.
    std::ptrdiff_t  offset{0}; ///< Element offset into that impl's buffer; nonzero only for the blocked forms.

    /// This member's live first element, storage order and leading dimension.
    template <typename T>
    [[nodiscard]] MatrixRef<T> matrix() const {
        return matrix_ref(*accessor.impl<T>(), offset);
    }
};

/// Per-slice operands, one entry per batch member.
using BatchedGemmOperands = std::vector<BatchedGemmOperand>;

/// Refuse a batch member that stopped being expressible as a BLAS call after the batch was formed.
[[noreturn]] inline void throw_member_not_addressable(int member) {
    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                            "batched gemm: member {} has an operand that BLAS cannot address as a matrix, or a conjugated operand stored "
                            "in the other order than its destination. A rebind changed the layout after the batch was formed; rebind "
                            "before the optimization passes run",
                            member);
}

/**
 * @brief Resolve every member of a uniform batch from its live operands and issue the call.
 *
 * Each member's pointer is three dependent loads - slot, tensor, impl - over
 * tensors that are separate allocations, so a batch of a few thousand walks a
 * few thousand cache misses with nothing to prefetch. On a 2048-member 8x8x8
 * double batch that is around 10% of the node, which is small but is also
 * entirely serial work sitting under a call whose whole point is to be
 * parallel, so it is worth not paying.
 *
 * The members are independent, so the walk runs on an OpenMP team when there is
 * one to be had. Guarded on @c omp_in_parallel because the OpenMP executor
 * already replays whole graphs as a team, and nesting a second one inside a node
 * is how the OpenMP-built OpenBLAS gets miscomputed.
 *
 * @par Storage order and leading dimensions come from the live operands
 * The descriptor holds the product as it was written, and its leading dimensions
 * are a planning record. ``Graph::rebind`` accepts any tensor of matching rank
 * and dims, so a column slice of a larger store, or a row-major tensor, can take
 * a member's place. Reading the layout here is what makes that compute the right
 * answer, and @ref normalize_gemm is what turns it into a column-major call.
 *
 * One call carries one set of flags and leading dimensions. A rebind that moves
 * only SOME members to another layout leaves no such call, and this throws.
 *
 * @param a_of,b_of,c_of Callables from a member's index to its @ref MatrixRef.
 */
template <typename T, typename AOf, typename BOf, typename COf>
void run_batched_gemm(BatchedGemmDescriptor const &d, AOf const &a_of, BOf const &b_of, COf const &c_of) {
    int const count = d.batch_count;
    if (count <= 0) {
        return;
    }
    auto const call_for = [&d](MatrixRef<T const> const &a, MatrixRef<T const> const &b, MatrixRef<T> const &c) {
        return normalize_gemm<T>(d.trans_a, d.trans_b, d.m, d.n, d.k, a, b, c);
    };
    std::optional<ColumnMajorGemm> const call = call_for(a_of(0), b_of(0), c_of(0));
    if (!call) {
        throw_member_not_addressable(0);
    }

    std::vector<T const *> a_arr(count);
    std::vector<T const *> b_arr(count);
    std::vector<T *>       c_arr(count);
    int                    differs = count; // the first member that needs another call

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) reduction(min : differs) if (!omp_in_parallel())
#endif
    for (int i = 0; i < count; ++i) {
        MatrixRef<T const> const a = a_of(i);
        MatrixRef<T const> const b = b_of(i);
        MatrixRef<T> const       c = c_of(i);
        a_arr[i]                   = a.data;
        b_arr[i]                   = b.data;
        c_arr[i]                   = c.data;
        if (call_for(a, b, c) != call && i < differs) {
            differs = i;
        }
    }
    if (differs < count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "batched gemm: member {} does not share the storage order and leading dimensions of member 0, and one "
                                "batched call takes one of each. A rebind changed them after the batch was formed: rebind before the "
                                "optimization passes run so that GEMMBatching groups the new layouts, rebind every member alike, or use "
                                "cg::grouped_batched_gemm, whose members may differ",
                                differs);
    }

    if (call->swap_ab) {
        std::swap(a_arr, b_arr);
    }
    blas::gemm_batch<T>(call->trans_a, call->trans_b, call->m, call->n, call->k, narrow_prefactor<T>(d.alpha), a_arr.data(), call->lda,
                        b_arr.data(), call->ldb, narrow_prefactor<T>(d.beta), c_arr.data(), call->ldc, count);
}

/**
 * @brief Build the node executor for a @ref BatchedGemmDescriptor.
 *
 * @param d Shared BLAS parameters (m/n/k, leading dims, trans flags, prefactors,
 *          batch count, element type).
 * @param a_ops,b_ops,c_ops Per-member operands, ordered so index @c i of each
 *          refers to the same contraction.
 */
inline std::function<void()> make_batched_gemm_executor(BatchedGemmDescriptor d, BatchedGemmOperands a_ops, BatchedGemmOperands b_ops,
                                                        BatchedGemmOperands c_ops) {
    return [d, a_ops = std::move(a_ops), b_ops = std::move(b_ops), c_ops = std::move(c_ops)]() {
        dispatch_blas_scalar(d.scalar, [&]<typename T>(T /*tag*/) {
            run_batched_gemm<T>(
                d, [&](int i) { return as_const_ref(a_ops[i].matrix<T>()); }, [&](int i) { return as_const_ref(b_ops[i].matrix<T>()); },
                [&](int i) { return c_ops[i].matrix<T>(); });
        });
    };
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
