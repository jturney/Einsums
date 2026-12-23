//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/BLAS.hpp>
#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Detail/BlasAddressable.hpp>
#include <Einsums/ComputeGraph/Detail/DenseElementTransform.hpp>
#include <Einsums/ComputeGraph/Detail/ErasedEinsum.hpp>
#include <Einsums/ComputeGraph/Detail/ErasedOperations.hpp>
#include <Einsums/ComputeGraph/Detail/OperandOverlap.hpp>
#include <Einsums/ComputeGraph/Detail/TiledRuntimeEinsum.hpp>
#include <Einsums/ComputeGraph/Detail/TiledRuntimeElementwise.hpp>
#include <Einsums/ComputeGraph/Diis.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/ElementExpr.hpp>
#include <Einsums/ComputeGraph/ElementOps.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/LuPivots.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/TensorRank.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/Python/Annotations.hpp>
#include <Einsums/TaskPool/TaskPool.hpp>

#include <fmt/format.h>

// When this header is compiled into the Python bindings (PyEinsums target),
// pull in the binding library so element_transform_python can translate a
// Python callback's exception under the GIL. The generated binding TU includes
// that library only after this header, so we can't rely on its version macros
// being defined here.
#if defined(PyEinsums_EXPORTS)
#    include <apiary/Python.hpp>
#endif

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

namespace detail {

/// Refuses @p operand when it is a graph's intermediate and no replay of that graph is running.
/// Takes a tensor, a pointer to one, or a list of either. A view shares its parent's storage
/// block, so a view of an intermediate is refused with it. A tiled tensor has no block of its
/// own and a graph never leases one, so it passes.
template <typename Operand>
void refuse_scratch_operand(Operand const &operand, char const *op) {
    if constexpr (std::is_pointer_v<Operand>) {
        if (operand != nullptr) {
            refuse_scratch_operand(*operand, op);
        }
    } else if constexpr (requires { operand.storage(); }) {
        einsums::detail::refuse_if_scratch(operand, op);
    } else if constexpr (TiledTensorConcept<Operand>) {
        return;
    } else if constexpr (std::ranges::range<Operand>) {
        for (auto const &element : operand) {
            refuse_scratch_operand(element, op);
        }
    } else if constexpr (requires { std::tuple_size<Operand>::value; }) {
        std::apply([op](auto const &...elements) { (refuse_scratch_operand(elements, op), ...); }, operand);
    } else {
        static_assert(sizeof(Operand) == 0, "refuse_scratch_operand: not a tensor, a pointer to one, or a list or tuple of them");
    }
}

/// Whether an operation runs now rather than being recorded: true outside a capture, after
/// refusing any of @p operands that is a graph's intermediate outside that graph's replay.
///
/// Every eager branch goes through this, so an eager call reads and writes only values that
/// outlive execute(). Inside a replay (a custom node's body) the lease is live and nothing is
/// refused.
template <typename... Operands>
[[nodiscard]] bool runs_eagerly(CaptureContext const &ctx, char const *op, Operands const &...operands) {
    if (ctx.is_capturing()) {
        return false;
    }
    (refuse_scratch_operand(operands, op), ...);
    return true;
}

/// Guard for the returning-form ops (dot/svd/syev/qr/det/...), which build and
/// return a fresh result tensor and therefore cannot run inside graph capture.
/// Throws std::logic_error carrying @p message when a capture is active. Outside
/// one the op runs now, so @p operands are refused as @ref runs_eagerly refuses
/// them. Centralizes the identical `if (is_capturing()) throw ...` guard
/// that each returning-form overload would otherwise open-code.
template <typename... Operands>
void reject_if_capturing(char const *message, char const *op, Operands const &...operands) {
    if (CaptureContext::current().is_capturing()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error, "{}", message);
    }
    (refuse_scratch_operand(operands, op), ...);
}

/// A dense rank-2 copy of @p A, which the returning-form LAPACK wrappers need
/// because they run against the compile-time-rank kernels while their own
/// operand is runtime-rank. Copied through @p A's strides, since a view may be
/// a transpose or a slice; a flat copy of its bytes read the wrong elements.
template <typename AType>
auto to_static_matrix(AType const &A) -> Tensor<typename AType::ValueType, 2> {
    using T                = typename AType::ValueType;
    std::size_t const rows = A.dim(0);
    std::size_t const cols = A.dim(1);
    Tensor<T, 2>      out{A.name(), rows, cols};
    T const          *src = A.data();
    std::size_t const s0  = A.stride(0);
    std::size_t const s1  = A.stride(1);
    for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            out(i, j) = src[i * s0 + j * s1];
        }
    }
    return out;
}

/// The sum of a square matrix's diagonal, the one arithmetic every spelling of
/// the trace shares.
template <typename AType>
auto diagonal_sum(AType const &a) -> typename AType::ValueType {
    typename AType::ValueType sum{};
    for (size_t i = 0; i < a.dim(0); ++i) {
        sum += a(i, i);
    }
    return sum;
}

/// Record a one-in one-out Custom node whose executor is just a call to @p apply.
///
/// A dozen ops below share this shape exactly: take the slots for source and
/// destination, build an executor that types both back and calls the kernel,
/// record it. The executor re-reads both pointers from their slots on every run
/// rather than baking them in, because Graph::rebind and the MemoryPlanning
/// arena can each move a tensor's storage between executions.
///
/// @p apply is called as ``apply(dst, src)``, the same way each call site's
/// eager branch calls it, so the two paths run one kernel and cannot drift.
/// @p reads_dst lists the destination as an input as well, for the ops that
/// read it before writing.
///
/// @p execute_label names the executor's profiling zone. The zone site it
/// interns is a function-local static of THIS instantiation, and @p apply's
/// closure type is unique to its call site, so each op keeps a site of its own
/// under its own name, exactly as it did when the zone was written out inline.
template <typename DstType, typename SrcType, typename Fn>
void record_unary_custom(char const *name, char const *execute_label, DstType *dst, SrcType const &src, Fn apply, bool reads_dst = false) {
    auto &ctx           = CaptureContext::current();
    auto [s_id, s_slot] = ctx.get_slot(src);
    auto [d_id, d_slot] = ctx.get_slot(*dst);

    auto executor = [s_slot, d_slot, apply, execute_label]() {
        WAGGLE_ZONE(execute_label);
        apply(static_cast<DstType *>(d_slot->ptr), static_cast<SrcType const *>(s_slot->ptr));
    };

    std::vector<TensorId> inputs{s_id};
    if (reads_dst) {
        inputs.push_back(d_id);
    }
    ctx.record(OpKind::Custom, name, std::move(inputs), {d_id}, std::move(executor));
}

/// The live impl of every tensor in @p list, in order: const for a list of const tensors.
template <typename List>
auto impls_of(List const &list) {
    using ImplType = std::remove_reference_t<decltype(list[0]->impl())>;
    std::vector<ImplType *> out;
    out.reserve(list.size());
    for (auto *tensor : list) {
        out.push_back(&tensor->impl());
    }
    return out;
}

/// The slot of every tensor in @p lists, member by member: for each member, one slot per list, in
/// argument order. The interleaving is the registration order (and so the id numbering) the capture
/// sites always had. @p order, when not empty, permutes which member comes next.
template <typename... Lists>
auto slot_lists(CaptureContext &ctx, std::size_t count, std::span<std::size_t const> order, Lists const &...lists)
    -> std::array<std::vector<SlotRef>, sizeof...(Lists)> {
    std::array<std::vector<SlotRef>, sizeof...(Lists)> out;
    for (auto &refs : out) {
        refs.reserve(count);
    }
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t const member = order.empty() ? i : order[i];
        std::size_t       list   = 0;
        ((out[list++].push_back(ctx.get_slot(*lists[member]))), ...);
    }
    return out;
}
} // namespace detail

/// A rank-2 operand of the BLAS and LAPACK wrappers below: either a tensor that
/// fixes rank 2 in its type, or a runtime-rank tensor whose rank the wrapper
/// checks at the call. One body serves both families, so one constraint names
/// both.
template <typename T>
concept MatrixOperand = MatrixConcept<T> || RuntimeRankTensorConcept<T>;

/// The rank-1 counterpart of @ref MatrixOperand.
template <typename T>
concept VectorOperand = VectorConcept<T> || RuntimeRankTensorConcept<T>;

/// An operand a wrapper takes at either rank, such as the right-hand side of a
/// linear solve: one column vector or a matrix of them.
template <typename T>
concept MatrixOrVectorOperand = MatrixOperand<T> || VectorOperand<T>;

// ─────────────────────────────────────────────────────────────────────────────
// scale
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware scale: multiplies @p A in place by the scalar @p factor.
template <TensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("scale", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("scale", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("scale", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("scale", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("scale", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("scale", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("scale", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("scale", einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("scale", einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("scale", einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("scale", einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("scale", einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void scale(typename AType::ValueType factor, AType *A) {
    if constexpr (TiledTensorConcept<AType>) {
        // Tiled: scale every populated tile. Eager, or an opaque Custom node
        // (the einsum-rewriting passes don't apply to a tiled per-tile op).
        using T   = typename AType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::scale", A)) {
            WAGGLE_ZONE("scale eager");
            detail::tiled_scale<T>(factor, A);
            return;
        }
        WAGGLE_ZONE("scale capture");
        auto [a_id, a_slot]         = ctx.get_slot(*A);
        auto                  label = fmt::format("tiled scale({})", A->name());
        PrefactorScalar const alpha_pf{factor};
        auto                  executor = [alpha_pf, a_slot]() {
            WAGGLE_ZONE("scale execute");
            detail::tiled_scale<T>(as<T>(alpha_pf), static_cast<AType *>(a_slot->ptr));
        };
        // Carries a descriptor so TiledExpansion can lower it per tile. The executor holds its own
        // copy of the scalar, so a pass that changes the descriptor must give it a new executor.
        TiledElementwiseDescriptor edesc;
        edesc.op           = TiledElementwiseOp::Scale;
        edesc.params.alpha = alpha_pf;
        ctx.record(OpKind::Custom, std::move(label), {a_id}, {a_id}, std::move(executor), std::move(edesc));
    } else {
        // get_slot admits only in-core dense tensors here, all of which are one TensorImpl.
        static_assert(detail::ImplBackedTensor<AType>, "cg::scale: a non-tiled operand must be a dense tensor, view or runtime tensor");
        using T   = typename AType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::scale", A)) {
            detail::eager_scale<T>(factor, A->impl());
            return;
        }
        // The slot is created for its side effect: the executor the builder
        // returns resolves this operand through it, which is what makes the
        // node follow rebind() and redirect_slot().
        detail::capture_scale<T>(ctx, factor, ctx.get_slot(*A).first, A->name(), detail::tensor_rank(*A));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// conj / real / imag / abs: complex-conjugation primitives
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware in-place complex conjugate: ``A := conj(A)``. A no-op for real
/// dtypes, matching ``numpy.conj`` on a real array. Captured as an opaque Custom
/// node, since the einsum-rewriting passes do not reason about conjugation.
template <TensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("conj", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("conj", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("conj", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("conj", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("conj", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("conj", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("conj", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("conj", einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("conj", einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("conj", einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("conj", einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("conj", einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void conj(AType *A) {
    if constexpr (TiledTensorConcept<AType>) {
        using T   = typename AType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::conj", A)) {
            WAGGLE_ZONE("conj eager");
            detail::tiled_conj<T>(A);
            return;
        }
        WAGGLE_ZONE("conj capture");
        auto [a_id, a_slot] = ctx.get_slot(*A);
        auto label          = fmt::format("tiled conj({})", A->name());
        auto executor       = [a_slot]() {
            WAGGLE_ZONE("conj execute");
            detail::tiled_conj<T>(static_cast<AType *>(a_slot->ptr));
        };
        ctx.record(OpKind::Custom, std::move(label), {a_id}, {a_id}, std::move(executor));
    } else {
        static_assert(detail::ImplBackedTensor<AType>, "cg::conj: a non-tiled operand must be a dense tensor, view or runtime tensor");
        using T   = typename AType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::conj", A)) {
            detail::eager_conj<T>(A->impl());
            return;
        }
        detail::capture_conj<T>(ctx, ctx.get_slot(*A), A->name());
    }
}

namespace detail {

/// ``out := Re(A)``, ``Im(A)`` or ``|A|``: the one body behind cg::real, cg::imag and cg::abs,
/// which differ only in @p Part. Tiled operands run the tiled kernel; dense operands of one element
/// type go through the library entry; the rest (a real output of a real input) run the TensorImpl
/// kernel directly.
template <ComplexPart Part, typename ResultType, typename AType>
void complex_part_op(ResultType *out, AType const &A) {
    constexpr auto index = static_cast<std::size_t>(Part);
    // Per part, so each instantiation keeps a profiling zone of its own under its own name.
    constexpr std::array<char const *, 3> name{"real", "imag", "abs"};
    constexpr std::array<char const *, 3> eager{"real eager", "imag eager", "abs eager"};
    constexpr std::array<char const *, 3> capture{"real capture", "imag capture", "abs capture"};
    constexpr std::array<char const *, 3> execute{"real execute", "imag execute", "abs execute"};

    auto &ctx = CaptureContext::current();
    if constexpr (TiledTensorConcept<AType>) {
        auto const kernel = [](AType const &a, ResultType *o) {
            if constexpr (Part == ComplexPart::Real) {
                tiled_real(a, o);
            } else if constexpr (Part == ComplexPart::Imag) {
                tiled_imag(a, o);
            } else {
                tiled_abs(a, o);
            }
        };
        if (detail::runs_eagerly(ctx, name[index], out, A)) {
            WAGGLE_ZONE(eager[index]);
            kernel(A, out);
            return;
        }
        WAGGLE_ZONE(capture[index]);
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [r_id, r_slot] = ctx.get_slot(*out);
        auto executor       = [a_slot, r_slot, kernel]() {
            kernel(*static_cast<AType const *>(a_slot->ptr), static_cast<ResultType *>(r_slot->ptr));
        };
        ctx.record(OpKind::Custom, name[index], {a_id}, {r_id}, std::move(executor));
    } else if constexpr (std::is_same_v<typename ResultType::ValueType, RemoveComplexT<typename AType::ValueType>>) {
        using T = typename AType::ValueType;
        if (detail::runs_eagerly(ctx, name[index], out, A)) {
            eager_complex_part<T>(Part, A.impl(), out->impl());
            return;
        }
        auto const a_ref = ctx.get_slot(A);
        auto const r_ref = ctx.get_slot(*out);
        capture_complex_part<T>(ctx, Part, r_ref, a_ref);
    } else {
        auto compute = [](ResultType *o, AType const *a) {
            if constexpr (Part == ComplexPart::Abs) {
                einsums::detail::impl_abs(a->impl(), o->impl());
            } else if constexpr (IsComplexV<typename AType::ValueType>) {
                if constexpr (Part == ComplexPart::Real) {
                    einsums::detail::impl_real(a->impl(), o->impl());
                } else {
                    einsums::detail::impl_imag(a->impl(), o->impl());
                }
            } else if constexpr (Part == ComplexPart::Real) {
                einsums::detail::impl_copy(a->impl(), o->impl()); // Re(x) == x for real x
            } else {
                // Im(x) == 0 for real x: copy then scale by zero, which assigns zero rather than
                // reading the uninitialized output.
                einsums::detail::impl_copy(a->impl(), o->impl());
                einsums::detail::impl_scal(typename ResultType::ValueType{0}, o->impl());
            }
        };
        if (detail::runs_eagerly(ctx, name[index], out, A)) {
            WAGGLE_ZONE(eager[index]);
            compute(out, &A);
            return;
        }
        WAGGLE_ZONE(capture[index]);
        record_unary_custom(name[index], execute[index], out, A, compute);
    }
}

} // namespace detail

/// Graph-aware real part: ``out := Re(A)``. Complex ``A`` produces real ``out``.
/// For real ``A`` it is a copy, since Re(x) == x, matching numpy ``.real``. Dense
/// or tiled.
template <typename ResultType, typename AType>
    requires DenseOrTiled<ResultType> && DenseOrTiled<AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("real", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("real", einsums::TiledRuntimeTensor<float>,  einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("real", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void real(ResultType *out, AType const &A) {
    detail::complex_part_op<detail::ComplexPart::Real>(out, A);
}

/// Graph-aware imaginary part: ``out := Im(A)``. Complex ``A`` produces real
/// ``out``. For real ``A`` it is zeros, since Im(x) == 0, matching numpy
/// ``.imag``. Dense or tiled.
template <typename ResultType, typename AType>
    requires DenseOrTiled<ResultType> && DenseOrTiled<AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("imag", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("imag", einsums::TiledRuntimeTensor<float>,  einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("imag", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void imag(ResultType *out, AType const &A) {
    detail::complex_part_op<detail::ComplexPart::Imag>(out, A);
}

/// Graph-aware magnitude: ``out := |A|``. Real or complex ``A`` produces real
/// ``out``. Dense or tiled.
template <typename ResultType, typename AType>
    requires DenseOrTiled<ResultType> && DenseOrTiled<AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("abs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("abs", einsums::TiledRuntimeTensor<float>,  einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("abs", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("abs", einsums::TiledRuntimeTensor<float>,  einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("abs", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void abs(ResultType *out, AType const &A) {
    detail::complex_part_op<detail::ComplexPart::Abs>(out, A);
}

// ─────────────────────────────────────────────────────────────────────────────
// permute
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// @p spec parsed, or std::invalid_argument carrying the parser's message.
inline ParsedPermuteSpec parse_permute_or_throw(std::string_view spec) {
    auto parse_result = parse_permute_spec(spec);
    if (!parse_result) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}", parse_result.error().message);
    }
    return std::move(parse_result.value());
}

/// cg::permute on a spec already in index lists.
///
/// The string form parses its spec and comes here. A pass that holds a node's index lists comes
/// here directly, so the labels the algebra names axes with, which the parser refuses on purpose
/// ('#0', '~0', 'laplace_t'), are recorded as they are instead of being spelled out and read back.
template <typename AType, typename CType>
void permute_parsed(ParsedPermuteSpec parsed, typename CType::ValueType beta, CType *C, typename AType::ValueType alpha, AType const &A) {
    using T = typename AType::ValueType;

    // The spec must name every axis of both operands. A spec naming fewer ran over only the axes it
    // named and left the rest of C untouched: "i <- i" on two 3x4 tensors copied one column.
    if (detail::tensor_rank(A) != parsed.a_indices.size() || detail::tensor_rank(*C) != parsed.c_indices.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::permute: '{}' names {} axes of the output and {} of the input, whose ranks are {} and {}",
                                parsed.raw, parsed.c_indices.size(), parsed.a_indices.size(), detail::tensor_rank(*C),
                                detail::tensor_rank(A));
    }

    if constexpr (TiledTensorConcept<AType> || TiledTensorConcept<CType>) {
        static_assert(TiledTensorConcept<AType> && TiledTensorConcept<CType>,
                      "cg::permute with a tiled operand requires both A and C to be TiledRuntimeTensor");
        // A permutation operator is split here into one signed tiled permute per term of its
        // expansion, as the dense engine expands it: every term reads A, which the operation never
        // writes, so the terms accumulate into C directly, and beta belongs to the first term only.
        // Each recorded permute is one TiledExpansion lowers. With C and A one tensor, a later term
        // would read what an earlier one wrote, so that is refused.
        if (!parsed.operators.empty()) {
            if (static_cast<void const *>(C) == static_cast<void const *>(&A)) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                        "cg::permute '{}': with a permutation operator the output must not be the input", parsed.raw);
            }
            auto const        terms = expand_permutation_operators(parsed.c_indices, parsed.operators);
            ParsedPermuteSpec term_spec;
            term_spec.a_indices = parsed.a_indices;
            term_spec.raw       = parsed.raw;
            for (std::size_t t = 0; t < terms.size(); ++t) {
                term_spec.c_indices = terms[t].c_indices;
                permute_parsed(term_spec, t == 0 ? beta : T{1}, C, static_cast<T>(terms[t].sign) * alpha, A);
            }
            return;
        }
        auto &tctx = CaptureContext::current();
        if (detail::runs_eagerly(tctx, "cg::permute", C, A)) {
            WAGGLE_ZONE("permute eager");
            detail::tiled_permute(parsed, beta, C, alpha, A);
            return;
        }
        WAGGLE_ZONE("permute capture");
        auto [a_id, a_slot] = tctx.get_slot(A);
        auto [c_id, c_slot] = tctx.get_slot(*C);
        auto label    = fmt::format("tiled permute: C[{}] = A[{}]", fmt::join(parsed.c_indices, ","), fmt::join(parsed.a_indices, ","));
        auto executor = [parsed, beta, alpha, a_slot, c_slot]() {
            WAGGLE_ZONE("permute execute");
            detail::tiled_permute(parsed, static_cast<T>(beta), static_cast<CType *>(c_slot->ptr), static_cast<T>(alpha),
                                  *static_cast<AType const *>(a_slot->ptr));
        };
        // Recorded as Custom with a TiledPermuteDescriptor - NOT the dense
        // PermuteDescriptor, which passes probe without checking the node kind
        // and then reason about a single dense buffer. The tiled descriptor is
        // what lets TiledExpansion lower this node into per-tile dense
        // permutes instead of stranding every tensor it touches out of
        // expansion. RMW convention: beta != 0 reads C.
        TiledPermuteDescriptor tdesc;
        tdesc.c_indices                      = parsed.c_indices;
        tdesc.a_indices                      = parsed.a_indices;
        tdesc.alpha                          = PrefactorScalar{alpha};
        tdesc.beta                           = PrefactorScalar{beta};
        std::vector<TensorId> permute_inputs = (beta != T{0}) ? std::vector<TensorId>{a_id, c_id} : std::vector<TensorId>{a_id};
        tctx.record(OpKind::Custom, std::move(label), std::move(permute_inputs), {c_id}, std::move(executor), std::move(tdesc));
        return;
    } else {
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::permute", C, A)) {
            detail::eager_permute<T>(parsed, beta, C->impl(), alpha, A.impl());
            return;
        }
        // Capture mode with slots; the builder resolves both operands through them.
        TensorId const a_id = ctx.get_slot(A).first;
        TensorId const c_id = ctx.get_slot(*C).first;
        detail::capture_permute<T>(ctx, parsed, beta, alpha, a_id, c_id, detail::tensor_rank(*C));
    }
}

} // namespace detail

/// String-based graph-aware permute with prefactors.
///
/// @code
/// cg::permute("ji <- ij", 0.0, &C, 1.0, A);       // C = A^T
/// cg::permute("kji <- ijk", 0.0, &D, 1.0, T);      // rank-3 transpose
/// cg::permute("mu,nu <- nu,mu", 0.0, &C, 1.0, A);  // multi-char indices
/// @endcode
template <typename AType, typename CType>
    requires PermuteOperands<AType, CType>
void permute(PermuteFormatString spec, typename CType::ValueType beta, CType *C, typename AType::ValueType alpha, AType const &A) {
    detail::permute_parsed(detail::parse_permute_or_throw(spec), beta, C, alpha, A);
}

/// String-based permute with default prefactors (beta=0, alpha=1): C = permute(A).
template <typename AType, typename CType>
    requires PermuteOperands<AType, CType>
void permute(PermuteFormatString spec, CType *C, AType const &A) {
    using T = typename AType::ValueType;
    permute(spec, T{0}, C, T{1}, A);
}

/// Graph-aware permute with explicit prefactors.
///
/// ``spec`` is a permutation pattern such as ``"ji <- ij"`` (transpose)
/// or ``"kji <- ijk"`` (rank-3 reorder). Computes
/// ``C = c_pf * C + a_pf * permute(A)`` according to ``spec``. ``c_pf`` defaults to 0 and
/// ``a_pf`` to 1, i.e. ``C = permute(A)``.
template <typename AType, typename CType>
    requires PermuteOperands<AType, CType>
// clang-format off
APIARY_EXPOSE
// The 4 owning/view combinations per dtype, in (A, C) order: a slice or a permute_view is a view.
//
// float
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("permute", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("permute", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// tiled
APIARY_INSTANTIATE_AS("permute", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("permute", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("permute", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("permute", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void string_permute(std::string const &spec, CType *C, AType const &A, typename CType::ValueType c_pf = typename CType::ValueType{0},
                    typename AType::ValueType a_pf = typename AType::ValueType{1}) {
    permute(PermuteFormatString{spec}, c_pf, C, a_pf, A);
}

// ─────────────────────────────────────────────────────────────────────────────
// transpose
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware transpose.
template <TensorConcept CType, TensorConcept AType>
void transpose(CType *C, AType const &A) {
    static_assert(detail::ImplBackedTensor<AType> && detail::ImplBackedTensor<CType>,
                  "cg::transpose: operands must be dense tensors, views or runtime tensors");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::transpose", C, A)) {
        detail::eager_transpose<T>(C->impl(), A.impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const c_id = ctx.get_slot(*C).first;
    detail::capture_transpose<T>(ctx, a_id, c_id, detail::tensor_rank(A));
}

// ─────────────────────────────────────────────────────────────────────────────
// block_copy: slab copy between same-rank tensors
// ─────────────────────────────────────────────────────────────────────────────

/// Copy a contiguous N-dimensional sub-region of @p src into @p dst.
///
/// For each axis k, copies @p extents[k] elements starting at @p src_offsets[k]
/// in src into @p dst_offsets[k] in dst:
///
///   dst[dst_offsets + i] = src[src_offsets + i]   for all i in extents
///
/// Both tensors must have the same rank and dtype. Uses per-axis strides so
/// arbitrary memory layouts are handled correctly. Capture-aware: outside
/// capture, runs immediately; inside capture, records a node with src as an
/// input dependency and dst as an output.
///
/// Common patterns:
///   * Extract occupied MO block:  block_copy(&C_occ, C, {0,0}, {0,0}, {nbf, nocc})
///   * Extract (ia|jb) ERI block:  block_copy(&iajb, eri_mo, {0,0,0,0},
///                                             {0, nocc, 0, nocc},
///                                             {nocc, nvirt, nocc, nvirt})
template <CoreBasicTensorConcept DstType, CoreBasicTensorConcept SrcType>
    requires std::is_same_v<typename DstType::ValueType, typename SrcType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// dst is a view, src is an owning tensor, common when writing a tensor into a slab of a larger destination.
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<float>,                                                   einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<std::complex<float>>,                                     einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<std::complex<double>>,                                    einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// dst is an owning tensor, src is a view, common when extracting a slab into a freshly-allocated dst.
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// Both view, copying between two captured view slabs.
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<float>,                                                   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<std::complex<float>>,                                     einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("block_copy", einsums::RuntimeTensorView<std::complex<double>>,                                    einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void block_copy(DstType *dst, SrcType const &src, std::vector<size_t> dst_offsets, std::vector<size_t> src_offsets,
                std::vector<size_t> extents) {
    size_t const N = extents.size();
    if (N == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::block_copy: extents must be non-empty");
    }
    if (dst->rank() != N || src.rank() != N) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::block_copy: rank mismatch — dst rank={}, src rank={}, extents.size()={}", dst->rank(),
                                src.rank(), N);
    }
    if (dst_offsets.size() != N || src_offsets.size() != N) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::block_copy: dst_offsets ({}) and src_offsets ({}) must match extents ({})",
                                dst_offsets.size(), src_offsets.size(), N);
    }
    for (size_t k = 0; k < N; ++k) {
        if (dst_offsets[k] + extents[k] > dst->dim(k)) {
            EINSUMS_THROW_EXCEPTION(std::out_of_range, "cg::block_copy: dst axis {} — offset {} + extent {} exceeds dim {}", k,
                                    dst_offsets[k], extents[k], dst->dim(k));
        }
        if (src_offsets[k] + extents[k] > src.dim(k)) {
            EINSUMS_THROW_EXCEPTION(std::out_of_range, "cg::block_copy: src axis {} — offset {} + extent {} exceeds dim {}", k,
                                    src_offsets[k], extents[k], src.dim(k));
        }
    }

    using T   = typename DstType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::block_copy", dst, src)) {
        detail::eager_block_copy<T>(dst->impl(), src.impl(), dst_offsets, src_offsets, extents);
        return;
    }
    auto const s_ref = ctx.get_slot(src);
    auto const d_ref = ctx.get_slot(*dst);
    detail::capture_block_copy<T>(ctx, d_ref, s_ref, std::move(dst_offsets), std::move(src_offsets), std::move(extents));
}

// ─────────────────────────────────────────────────────────────────────────────
// gather: index-list extraction along any subset of axes
// ─────────────────────────────────────────────────────────────────────────────

/// Copy an arbitrary index selection out of @p src into @p dst.
///
/// For each axis k, @p indices[k] lists the positions of src to take along that
/// axis:
///
///   dst[i0, i1, ...] = src[indices[0][i0], indices[1][i1], ...]
///
/// This is the outer-product selection numpy spells `A[np.ix_(rows, cols)]`,
/// not the zipped selection `A[rows, cols]`.
///
/// Every axis needs an explicit list; there is deliberately no "whole axis"
/// wildcard. Spelling it as the empty list would be the natural choice and is
/// the wrong one: the callers are domain-restricted methods, an empty domain is
/// a legitimate (if degenerate) input there, and having it silently expand to
/// the entire axis would turn a screened-out domain into a full-rank one with
/// no error. An empty list therefore selects nothing, and a whole axis is
/// `std::iota` / `range(n)` at the call site.
///
/// @ref block_copy covers the contiguous case; this covers the case where the
/// wanted elements are scattered, which is what domain-restricted methods do
/// constantly: a local-correlation pair domain is a sorted list of orbital
/// indices, and every operand is `A[domain, domain]`. Doing that on the host
/// forces the extraction out of the graph, which is what this exists to avoid.
///
/// Both tensors must have the same rank and dtype, and dst's extent on each
/// axis must equal the number of indices selected there. Capture-aware: outside
/// capture it runs immediately; inside, it records a node with src as an input
/// and dst as an output, so a whole per-pair setup can be one graph.
///
/// @p axes optionally reorders the axes on the way out: source axis k lands on
/// destination axis `axes[k]`, so
///
///   dst[..., i_{axes[k]} = ik, ...] = src[..., indices[k][ik], ...]
///
/// Empty (the default) is the identity. This exists because the alternative is
/// a gather followed by a permute, and both are full passes over the result:
/// selecting and reordering together is one pass, and the traversal already
/// walks the destination through per-axis strides, so permuting is only a
/// different set of strides. Callers that need to reinterpret rather than move
/// axes want @ref RuntimeTensor::reshape_view, which does not copy at all.
template <CoreBasicTensorConcept DstType, CoreBasicTensorConcept SrcType>
    requires std::is_same_v<typename DstType::ValueType, typename SrcType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<float>,                                                   einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<std::complex<float>>,                                     einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<std::complex<double>>,                                    einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gather", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<float>,                                                   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<std::complex<float>>,                                     einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gather", einsums::RuntimeTensorView<std::complex<double>>,                                    einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
// The default is spelled out rather than `{}` because the binding generator
// copies the token through to py::arg, and pybind cannot deduce a type from
// an empty braced list.
void gather(DstType *dst, SrcType const &src, std::vector<std::vector<size_t>> const &indices,
            std::vector<size_t> const &axes = std::vector<size_t>{}) {
    size_t const N = indices.size();
    if (N == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::gather: indices must be non-empty");
    }
    // tensor_rank rather than .rank(): compile-time Tensor<T, N> has no rank()
    // member, and gather is useful on those too.
    size_t const dst_rank = detail::tensor_rank(*dst);
    size_t const src_rank = detail::tensor_rank(src);
    if (dst_rank != N || src_rank != N) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gather: rank mismatch - dst rank={}, src rank={}, indices.size()={}", dst_rank, src_rank,
                                N);
    }

    // axes[k] is the DESTINATION axis that source axis k lands on, so a gather
    // can reorder axes on its way out instead of needing a separate permute
    // pass over the whole result. Empty means the identity.
    std::vector<size_t> dst_axis(N);
    if (axes.empty()) {
        std::iota(dst_axis.begin(), dst_axis.end(), size_t{0});
    } else {
        if (axes.size() != N) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::gather: axes has {} entries but there are {} axes", axes.size(), N);
        }
        std::vector<bool> seen(N, false);
        for (size_t k = 0; k < N; ++k) {
            if (axes[k] >= N || seen[axes[k]]) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::gather: axes must be a permutation of [0, {}), got {}", N, axes);
            }
            seen[axes[k]] = true;
        }
        dst_axis = axes;
    }

    std::vector<size_t> extents(N);
    for (size_t k = 0; k < N; ++k) {
        extents[k] = indices[k].size();
        if (dst->dim(dst_axis[k]) != extents[k]) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::gather: dst axis {} has extent {}, but {} indices were given for source "
                                    "axis {}",
                                    dst_axis[k], dst->dim(dst_axis[k]), extents[k], k);
        }
        for (size_t p : indices[k]) {
            if (p >= src.dim(k)) {
                EINSUMS_THROW_EXCEPTION(std::out_of_range, "cg::gather: index {} on axis {} is out of range for src dim {}", p, k,
                                        src.dim(k));
            }
        }
    }

    using T   = typename DstType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gather", dst, src)) {
        detail::eager_gather<T>(dst->impl(), src.impl(), indices, extents, dst_axis);
        return;
    }
    auto const s_ref = ctx.get_slot(src);
    auto const d_ref = ctx.get_slot(*dst);
    detail::capture_gather<T>(ctx, d_ref, s_ref, indices, std::move(extents), std::move(dst_axis));
}

// ─────────────────────────────────────────────────────────────────────────────
// scatter: index-list placement, the inverse of gather
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// The one body behind cg::scatter and cg::scatter_add: ``dst[indices] = src`` (or ``+=`` when
/// @p Accumulate). A plain scatter rejects a repeated index, because two writes to one element make
/// the result depend on iteration order; an accumulating one sums them, which is what it is for.
template <bool Accumulate, typename DstType, typename SrcType>
void scatter_into(DstType *dst, SrcType const &src, std::vector<std::vector<size_t>> const &indices) {
    constexpr char const *who = Accumulate ? "cg::scatter_add" : "cg::scatter";
    size_t const          N   = indices.size();
    if (N == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: indices must be non-empty", who);
    }
    size_t const dst_rank = tensor_rank(*dst);
    size_t const src_rank = tensor_rank(src);
    if (dst_rank != N || src_rank != N) {
        EINSUMS_THROW_EXCEPTION(RankError, "{}: rank mismatch - dst rank={}, src rank={}, indices.size()={}", who, dst_rank, src_rank, N);
    }

    std::vector<size_t> extents(N);
    for (size_t k = 0; k < N; ++k) {
        extents[k] = indices[k].size();
        if (src.dim(k) != extents[k]) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: src axis {} has extent {}, but {} indices were given", who, k, src.dim(k),
                                    extents[k]);
        }
        for (size_t p : indices[k]) {
            if (p >= dst->dim(k)) {
                EINSUMS_THROW_EXCEPTION(std::out_of_range, "{}: index {} on axis {} is out of range for dst dim {}", who, p, k,
                                        dst->dim(k));
            }
        }
        if constexpr (!Accumulate) {
            // O(n log n) once at record time, not per element.
            std::vector<size_t> sorted(indices[k]);
            std::ranges::sort(sorted);
            if (auto const dup = std::ranges::adjacent_find(sorted); dup != sorted.end()) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                        "{}: index {} is repeated on axis {}; two writes would target the same element and the "
                                        "result would depend on iteration order",
                                        who, *dup, k);
            }
        }
    }

    using T   = typename DstType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, who, dst, src)) {
        eager_scatter<T>(Accumulate, dst->impl(), src.impl(), indices, extents);
        return;
    }
    auto const s_ref = ctx.get_slot(src);
    auto const d_ref = ctx.get_slot(*dst);
    capture_scatter<T>(ctx, Accumulate, d_ref, s_ref, indices, std::move(extents));
}

} // namespace detail

/// Write @p src into an arbitrary index selection of @p dst.
///
/// The inverse of @ref gather, with the index lists naming positions in the
/// DESTINATION rather than the source:
///
///   dst[indices[0][i0], indices[1][i1], ...] = src[i0, i1, ...]
///
/// which is numpy's `A[np.ix_(rows, cols)] = B`. Elements of dst outside the
/// selection are left alone, so this is a placement, not an assignment of the
/// whole tensor. That is what a domain-restricted result needs: a pair's block
/// is computed in its own small domain basis and then dropped into its slot in
/// the full-length container.
///
/// As with gather, an empty index list selects nothing rather than acting as a
/// whole-axis wildcard, and a whole axis is an explicit range at the call site.
///
/// **Repeated indices are rejected.** In a gather a repeat is harmless - the
/// same element is read twice - but in a scatter it means two writes to one
/// destination element, and which one survives depends on iteration order. The
/// callers here build index lists from orbital domains, where a repeat is a
/// bug rather than an intent, so it is diagnosed instead of silently resolved.
/// An accumulating scatter would be a different operation, and is not this one.
template <CoreBasicTensorConcept DstType, CoreBasicTensorConcept SrcType>
    requires std::is_same_v<typename DstType::ValueType, typename SrcType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<float>,                                                   einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<std::complex<float>>,                                     einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<std::complex<double>>,                                    einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("scatter", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<float>,                                                   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<std::complex<float>>,                                     einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("scatter", einsums::RuntimeTensorView<std::complex<double>>,                                    einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void scatter(DstType *dst, SrcType const &src, std::vector<std::vector<size_t>> const &indices) {
    detail::scatter_into<false>(dst, src, indices);
}

// ─────────────────────────────────────────────────────────────────────────────
// sqrt: element-wise square root
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware element-wise square root: ``out := sqrt(A)``.
///
/// Distinct from @ref pow, which is a MATRIX power computed by
/// eigendecomposition (that is what its cutoff argument discards) and is a
/// returning form that rejects capture. This is the element-wise partner to
/// @ref abs, and the two together are what a numerical `sqrt(abs(X))` needs
/// without dropping to the host between them.
///
/// Real dtypes only: the square root of a negative real is where a caller
/// wants to decide, not have the library pick a branch. Negative inputs throw.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("sqrt", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sqrt", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("sqrt", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("sqrt", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
// clang-format on
void sqrt(ResultType *out, AType const &A) {
    using T = typename ResultType::ValueType;
    static_assert(!IsComplexV<T>, "cg::sqrt is real-only; complex needs a branch choice the caller must make");
    if (detail::tensor_rank(*out) != detail::tensor_rank(A)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::sqrt: rank mismatch - out rank={}, A rank={}", detail::tensor_rank(*out),
                                detail::tensor_rank(A));
    }
    for (size_t k = 0; k < detail::tensor_rank(A); ++k) {
        if (out->dim(k) != A.dim(k)) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "cg::sqrt: axis {} - out dim {} does not match A dim {}", k, out->dim(k), A.dim(k));
        }
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::sqrt", out, A)) {
        detail::eager_sqrt<T>(A.impl(), out->impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const r_ref = ctx.get_slot(*out);
    detail::capture_sqrt<T>(ctx, r_ref, a_ref);
}

// ─────────────────────────────────────────────────────────────────────────────
// sum_axes: reduction over a subset of axes
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// @brief Validate an axis reduction and return the axes of @p A that survive it.
///
/// The one contract of sum_axes, max_axes and min_axes: the reduced axes may come in any order
/// but not twice, each must exist, and @p out has the surviving axes' extents in their original
/// order.
///
/// @param[in] op   The op's name, for the messages.
/// @param[in] verb What the op does to an axis ("summing"), for the messages.
/// @param[in] out  The destination.
/// @param[in] A    The tensor being reduced.
/// @param[in] axes The axes to reduce.
/// @return The kept axes of @p A, ascending.
/// @throws std::invalid_argument When an axis is listed twice.
/// @throws std::out_of_range When an axis does not exist.
/// @throws RankError When @p out 's rank is not the number of kept axes.
/// @throws DimensionError When an axis of @p out does not match the kept axis of @p A.
template <typename ResultType, typename AType>
std::vector<size_t> kept_axes(char const *op, char const *verb, ResultType const &out, AType const &A, std::vector<size_t> axes) {
    size_t const N = tensor_rank(A);
    std::sort(axes.begin(), axes.end());
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: an axis is listed twice", op);
    }
    for (size_t ax : axes) {
        if (ax >= N) {
            EINSUMS_THROW_EXCEPTION(std::out_of_range, "{}: axis {} is out of range for a rank-{} tensor", op, ax, N);
        }
    }
    std::vector<bool> reduced(N, false);
    for (size_t const ax : axes)
        reduced[ax] = true;
    std::vector<size_t> kept;
    for (size_t k = 0; k < N; ++k)
        if (!reduced[k])
            kept.push_back(k);
    if (tensor_rank(out) != kept.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "{}: out rank {} should be {} after {} {} of {} axes", op, tensor_rank(out), kept.size(), verb,
                                axes.size(), N);
    }
    for (size_t k = 0; k < kept.size(); ++k) {
        if (out.dim(k) != A.dim(kept[k])) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "{}: out axis {} has extent {}, expected {}", op, k, out.dim(k), A.dim(kept[k]));
        }
    }
    return kept;
}

/// @brief Require @p other to have @p ref 's rank and extents.
/// @param[in] op    The op's name, for the messages.
/// @param[in] role  Which operand @p other is, for the messages.
/// @param[in] ref   The operand whose shape is the contract.
/// @param[in] other The operand being checked.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
template <typename RefType, typename OtherType>
void require_same_shape(char const *op, char const *role, RefType const &ref, OtherType const &other) {
    if (tensor_rank(other) != tensor_rank(ref)) {
        EINSUMS_THROW_EXCEPTION(RankError, "{}: {} has rank {}, expected {}", op, role, tensor_rank(other), tensor_rank(ref));
    }
    for (size_t d = 0; d < tensor_rank(ref); ++d) {
        if (other.dim(d) != ref.dim(d)) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "{}: {} axis {} has extent {}, expected {}", op, role, d, other.dim(d), ref.dim(d));
        }
    }
}

/// @brief Refuse a destination that partly overlaps an operand.
/// @param[in] op   The op's name, for the message.
/// @param[in] role Which operand, for the message.
/// @param[in] out  The destination.
/// @param[in] in   The operand.
/// @throws std::invalid_argument When they provably share elements without being the same layout.
template <typename Out, typename In>
void reject_partial_alias(char const *op, char const *role, Out const &out, In const &in) {
    if (unsafe_elementwise_alias(out, in)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: the destination overlaps {} without being the same tensor; an in-place call must pass the very "
                                "same tensor or view, and anything else needs a separate destination",
                                op, role);
    }
}

} // namespace detail

/// Graph-aware reduction: sum @p A over @p axes, writing the surviving axes to
/// @p out in their original order.
///
/// @ref sum already reduces a whole tensor to a scalar; this is the axis-wise
/// form, numpy's ``A.sum(axis=...)``. ``out`` must have rank
/// ``rank(A) - axes.size()`` with the extents of the axes not being summed.
/// ``out`` is zeroed first, so this assigns rather than accumulates.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("sum_axes", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void sum_axes(ResultType *out, AType const &A, std::vector<size_t> axes) {
    using T                  = typename ResultType::ValueType;
    std::vector<size_t> kept = detail::kept_axes("cg::sum_axes", "summing", *out, A, std::move(axes));

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::sum_axes", out, A)) {
        detail::eager_sum_axes<T>(out->impl(), A.impl(), kept);
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const o_ref = ctx.get_slot(*out);
    detail::capture_sum_axes<T>(ctx, o_ref, a_ref, std::move(kept));
}

// ─────────────────────────────────────────────────────────────────────────────
// reshape: same elements, different shape
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware reshape: copy @p A into @p out, which has the same number of
/// elements in a different shape.
///
/// @p row_major picks which linear order the elements are walked in, and it is
/// NOT a formality. Einsums tensors are column major, so the natural order here
/// is column major (``row_major = false``); numpy's ``reshape`` defaults to row
/// major, and code ported from it means the other one. Getting it wrong
/// silently transposes blocks rather than failing, so the argument is required
/// and has no default.
///
/// This copies. It is not a view: a reshape that could alias would have to
/// reason about strides, and the callers here are assembling operands for BLAS
/// which wants a fresh contiguous buffer anyway.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("reshape", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void reshape(ResultType *out, AType const &A, bool row_major) {
    using T              = typename ResultType::ValueType;
    size_t const a_rank  = detail::tensor_rank(A);
    size_t const o_rank  = detail::tensor_rank(*out);
    size_t       a_total = 1, o_total = 1;
    for (size_t k = 0; k < a_rank; ++k)
        a_total *= A.dim(k);
    for (size_t k = 0; k < o_rank; ++k)
        o_total *= out->dim(k);
    if (a_total != o_total) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "cg::reshape: {} elements cannot be reshaped into {}", a_total, o_total);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::reshape", out, A)) {
        detail::eager_reshape<T>(out->impl(), A.impl(), row_major);
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const o_ref = ctx.get_slot(*out);
    detail::capture_reshape<T>(ctx, o_ref, a_ref, row_major);
}

// ─────────────────────────────────────────────────────────────────────────────
// diagonal: extract the diagonal of a rank-2 tensor
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware diagonal extraction: ``out[i] := A[i, i]``.
///
/// @p out is rank-1 with extent ``min(A.dim(0), A.dim(1))``, matching numpy's
/// ``np.diag`` on a matrix. A rectangular @p A is fine; the shorter axis wins.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("diagonal", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void diagonal(ResultType *out, AType const &A) {
    if (detail::tensor_rank(A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::diagonal: A must be rank 2, got rank {}", detail::tensor_rank(A));
    }
    if (detail::tensor_rank(*out) != 1) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::diagonal: out must be rank 1, got rank {}", detail::tensor_rank(*out));
    }
    if (size_t const n = std::min(A.dim(0), A.dim(1)); out->dim(0) != n) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "cg::diagonal: out has extent {}, expected {}", out->dim(0), n);
    }

    using T   = typename ResultType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::diagonal", out, A)) {
        detail::eager_diagonal<T>(A.impl(), out->impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const r_ref = ctx.get_slot(*out);
    detail::capture_diagonal<T>(ctx, r_ref, a_ref);
}

// ─────────────────────────────────────────────────────────────────────────────
// scatter_add: accumulating placement
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware accumulating scatter: ``dst[indices...] += src[...]``.
///
/// numpy's ``np.add.at``. The companion to @ref scatter rather than a
/// relaxation of it: scatter REJECTS repeated indices, because a plain write
/// twice to one element leaves the result depending on loop order. Under an
/// accumulation that ambiguity disappears - addition is commutative - so
/// repeats are meaningful here and are allowed.
template <CoreBasicTensorConcept DstType, CoreBasicTensorConcept SrcType>
    requires std::is_same_v<typename DstType::ValueType, typename SrcType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("scatter_add", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void scatter_add(DstType *dst, SrcType const &src, std::vector<std::vector<size_t>> const &indices) {
    detail::scatter_into<true>(dst, src, indices);
}

// ─────────────────────────────────────────────────────────────────────────────
// element_transform
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware element_transform: apply unary operator element-wise.
///
/// The kernel is a closure, so a node this records carries NO descriptor and
/// cannot be written to a file; @ref Graph::serializability_report names it
/// with the fix. That is deliberate rather than a gap -- an anonymous lambda
/// stays fully legal on every non-serialized path. The string-taking overload
/// below is the saveable spelling, and the constraint here is what keeps a
/// string from being deduced as a "unary operator".
template <CoreTensorConcept CType, typename UnaryOperator>
    requires BasicTensorConcept<CType> && RankTensorConcept<CType> && (!std::convertible_to<UnaryOperator, std::string_view>)
void element_transform(CType *C, UnaryOperator unary_op) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::element_transform", C)) {
        WAGGLE_ZONE("element_transform eager");
        detail::dense_element_transform(C, unary_op);
        return;
    }

    WAGGLE_ZONE("element_transform capture");
    auto [c_id, c_slot] = ctx.get_slot(*C);

    auto executor = [c_slot, unary_op]() {
        WAGGLE_ZONE("element_transform execute");
        detail::dense_element_transform(static_cast<CType *>(c_slot->ptr), unary_op);
    };

    ctx.record(OpKind::ElementTransform, "element_transform", {c_id}, {c_id}, std::move(executor));
}

/// Tiled element_transform: apply @p unary_op to every stored tile. (The generic
/// overload requires BasicTensorConcept, which a tiled tensor does not satisfy.)
template <TiledTensorConcept CType, typename UnaryOperator>
    requires(!std::convertible_to<UnaryOperator, std::string_view>)
void element_transform(CType *C, UnaryOperator unary_op) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::element_transform", C)) {
        WAGGLE_ZONE("element_transform eager");
        detail::tiled_element_transform(C, unary_op);
        return;
    }
    WAGGLE_ZONE("element_transform capture");
    auto [c_id, c_slot] = ctx.get_slot(*C);
    auto executor       = [c_slot, unary_op]() {
        WAGGLE_ZONE("element_transform execute");
        detail::tiled_element_transform(static_cast<CType *>(c_slot->ptr), unary_op);
    };
    ctx.record(OpKind::Custom, "tiled element_transform", {c_id}, {c_id}, std::move(executor));
}

/// Graph-aware element_transform whose kernel is looked up by NAME.
///
/// The saveable spelling of the overload above: the node records the name and
/// @ref build_executor resolves it, so an @ref OpKind::ElementTransform node is
/// data all the way down and a rebuilt executor runs the same kernel a capture
/// did.
///
/// The lookup happens HERE, at capture, not at replay: an op this process has
/// not registered is a caller error and the message names the op, rather than a
/// surprise part-way through an execute(). Eager and captured runs go through
/// the same rank-erased walk, so the two cannot diverge.
///
/// Accepts the runtime-rank tensors too, which the closure overload cannot: the
/// walk is over the operand's ``TensorImpl``, so compile-time rank is not needed.
/// A TILED destination is not accepted; a tiled transform stays anonymous, and
/// it records under @ref OpKind::Custom in any case.
///
/// A PARAMETERIZED op takes its policy number here, and the node carries it, so
/// a drop threshold is part of what a saved graph says it computes rather than
/// something the process that replays it has to remember. Passing nothing runs
/// the op at the default its registration documents, or is an error for an op
/// that has none, such as ``power``; so is passing a number to an op that takes
/// none.
///
/// @param[in,out] C       The tensor to transform in place.
/// @param[in]     op_name Name of the kernel in the process's element-op registry.
/// @param[in]     param   The policy number for a parameterized op.
/// @throws std::invalid_argument When no op of that name is registered, when it
///         is not defined for @p C 's element type, when @p param is supplied
///         for an op that takes none, or when it is missing for one that
///         requires it.
template <CoreBasicTensorConcept CType>
void element_transform(CType *C, std::string_view op_name, std::optional<double> param = std::nullopt) {
    using T   = typename CType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::element_transform", C)) {
        detail::eager_element_transform<T>(C->impl(), op_name, param);
        return;
    }
    detail::capture_element_transform<T>(ctx, ctx.get_slot(*C).first, C->impl().rank(), op_name, param);
}

/// Python-friendly NAMED element_transform: the registry's kernel, chosen by name.
///
/// The same operation the ``string_view`` overload above records, reachable from
/// Python. Worth having as more than a convenience: a node built from a
/// registered name says WHAT it computes, where a node holding a Python callable
/// says only that something is applied to every element. A pass that has to
/// recognize a reciprocal can read the first and not the second, and
/// `LaplaceTransform` is one, so a caller who wants their denominator
/// recognized needs this spelling rather than a lambda.
///
/// The library registers ``recip``, ``square``, ``negate``, ``sqrt``, ``exp``,
/// ``log``, ``sin``, ``cos``, ``tanh`` and ``power`` for every dtype, and
/// ``sqrt_or_zero``, ``inv_sqrt_or_zero``, ``is_zero``, ``abs``, ``log1p``,
/// ``expm1``, ``sign``, ``erf``, ``erfc``, ``clip_min`` and ``clip_max`` for real
/// dtypes only. ``sqrt`` and ``log`` are unguarded (a negative real gives NaN, and
/// the log of zero is ``-inf``), and ``sign`` follows NumPy: both zeros give +0 and NaN stays NaN.
///
/// ``power``, ``clip_min`` and ``clip_max`` need ``param``: the real exponent or
/// the bound. ``inv_sqrt_or_zero`` takes the threshold at or below which it gives
/// zero, 0 unless given. The others take none.
///
/// @param[in,out] C       The tensor to transform in place.
/// @param[in]     op_name Name of the kernel in the process's element-op registry.
/// @param[in]     param   The number a parameterized op is applied with.
template <CoreBasicTensorConcept TensorType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void element_transform_named_python(TensorType *C, std::string const &op_name, std::optional<double> param = std::nullopt) {
    element_transform(C, op_name, param);
}

/// Limit every element of ``C`` to the range from ``low`` to ``high``, in place.
///
/// Either bound may be left out, but not both. As in NumPy's ``clip``, NaN stays
/// NaN, and ``high`` wins where the bounds cross. Real dtypes only.
///
/// A capture records one ``clip_min`` and one ``clip_max`` element transform, or
/// the one that was asked for.
///
/// @param[in,out] C    The tensor to limit.
/// @param[in]     low  The smallest value to keep.
/// @param[in]     high The largest value to keep.
/// @throws std::invalid_argument When neither bound is given or the element type is complex.
template <CoreBasicTensorConcept TensorType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("clip", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("clip", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("clip", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("clip", einsums::RuntimeTensorView<double>)
// clang-format on
void clip(TensorType *C, std::optional<double> low = std::nullopt, std::optional<double> high = std::nullopt) {
    if (!low.has_value() && !high.has_value()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::clip: give a lower bound, an upper bound or both");
    }
    if (low.has_value()) {
        element_transform(C, "clip_min", low);
    }
    if (high.has_value()) {
        element_transform(C, "clip_max", high);
    }
}

/// Python-friendly element_transform wrapper.
///
/// The generic ``element_transform`` template requires ``RankTensorConcept``
/// (compile-time rank), which ``GeneralRuntimeTensor`` doesn't satisfy, so it
/// can't be reused here. This overload walks the contiguous underlying storage
/// directly and accepts ``std::function<T(T)>`` so pybind11's caster can wrap a
/// Python callable. A serial loop (rather than the OMP-parallel path used by
/// ``detail::dense_element_transform``) keeps the per-call GIL acquire from
/// causing thread contention, which is fine for the small unary maps typical of
/// SCF/MP2 (eigenvalues, denominators).
template <typename TensorType>
    requires DenseOrTiled<TensorType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("element_transform", einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("element_transform", einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("element_transform", einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void element_transform_python(TensorType *C, std::function<typename TensorType::ValueType(typename TensorType::ValueType)> unary_op) {
    using T = typename TensorType::ValueType;

    // Operate on one data-bearing unit (the whole dense tensor, or a single
    // tile). Generic so it accepts both TensorType* and RuntimeTensor<T>*.
    auto apply = [unary_op](auto *target) {
        T           *data = target->data();
        size_t const n    = target->size();
#if defined(PyEinsums_EXPORTS)
        // The callback is a Python callable. Hold the GIL across the whole loop
        // (cheaper than the binding's per-call acquire) and, crucially, translate
        // any Python exception to a plain C++ exception *while the GIL is held*. If
        // a python::PythonError were allowed to escape onto a parallel
        // executor's worker thread, its later off-GIL destruction corrupts the
        // CPython thread state and crashes at interpreter finalization. A
        // std::runtime_error carries safely across threads (the executors then
        // propagate it to the waiter, which re-raises it as a Python RuntimeError).
        ::apiary::python::py::gil_scoped_acquire const gil;
        try {
            for (size_t i = 0; i < n; ++i) {
                data[i] = unary_op(data[i]);
            }
        } catch (::apiary::python::PythonError const &e) {
            throw std::runtime_error(std::string("element_transform callback raised: ") + e.what());
        }
#else
        for (size_t i = 0; i < n; ++i) {
            data[i] = unary_op(data[i]);
        }
#endif
    };

    // Apply across the whole tensor: one call for dense, once per (materialized)
    // tile for tiled. Absent tiles are zero and left untouched.
    auto run = [apply](TensorType *target) {
        if constexpr (TiledTensorConcept<TensorType>) {
            for (auto &kv : target->tiles()) {
                kv.second.materialize();
                apply(&kv.second);
            }
        } else {
            apply(target);
        }
    };

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::element_transform", C)) {
        WAGGLE_ZONE("element_transform_python eager");
        run(C);
        return;
    }

    WAGGLE_ZONE("element_transform_python capture");
    auto [c_id, c_slot] = ctx.get_slot(*C);
    auto executor       = [c_slot, run]() {
        WAGGLE_ZONE("element_transform_python execute");
        run(static_cast<TensorType *>(c_slot->ptr));
    };
    ctx.record(OpKind::ElementTransform, "element_transform", {c_id}, {c_id}, std::move(executor));
}

// ─────────────────────────────────────────────────────────────────────────────
// shift: A += beta (add a scalar to every element)
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware in-place scalar shift: ``A += beta``.
///
/// The additive complement of @ref scale. Unlike the Python-callable
/// @ref element_transform_python (a Python call per element), this is a tight
/// compiled loop, so it's the fast backing for the numpy-style scalar ``+`` /
/// ``-`` operators (e.g. ``A + 1.0``, ``A += c``). It works in place with no
/// allocation, which is what lets a denominator scratch be reused across a loop
/// instead of allocating a fresh tensor per iteration. Records an opaque @ref
/// OpKind::Custom node when capturing (no einsum pass rewrites it), or runs
/// eagerly otherwise.
///
/// Walks the contiguous backing storage (``data()[0..size())``), matching
/// @ref element_transform_python's convention. This is correct for dense tensors
/// and the contiguous views the operators produce.
template <CoreBasicTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("shift", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("shift", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("shift", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("shift", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("shift", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("shift", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("shift", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("shift", einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void shift(typename AType::ValueType beta, AType *A) {
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::shift", A)) {
        detail::eager_shift<T>(beta, A->impl());
        return;
    }
    detail::capture_shift<T>(ctx, beta, ctx.get_slot(*A), A->name());
}

// ─────────────────────────────────────────────────────────────────────────────
// axpy: Y += alpha * X
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware AXPY: ``Y += alpha * X`` (BLAS level-1).
///
/// X and Y must have the same dtype and shape; the operation is
/// element-wise. Eager outside graph capture; recorded as a node when
/// inside a capture context.
template <TensorConcept XType, TensorConcept YType>
    requires SameUnderlying<XType, YType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 4 combinations of (X, Y) x (owning, view), per dtype. Same-dtype
// across operands is enforced by SameUnderlying above.
//
// float
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("axpy", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("axpy", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("axpy", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("axpy", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("axpy", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("axpy", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void axpy(typename XType::ValueType alpha, XType const &X, YType *Y) {
    if constexpr (TiledTensorConcept<XType> || TiledTensorConcept<YType>) {
        static_assert(TiledTensorConcept<XType> && TiledTensorConcept<YType>,
                      "cg::axpy with a tiled operand requires both X and Y to be TiledRuntimeTensor");
        using T   = typename XType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::axpy", X, Y)) {
            WAGGLE_ZONE("axpy eager");
            detail::tiled_axpy<T>(alpha, X, Y);
            return;
        }
        WAGGLE_ZONE("axpy capture");
        auto [x_id, x_slot]         = ctx.get_slot(X);
        auto [y_id, y_slot]         = ctx.get_slot(*Y);
        auto                  label = fmt::format("tiled axpy({}, {})", X.name(), Y->name());
        PrefactorScalar const alpha_pf{alpha};
        auto                  executor = [alpha_pf, x_slot, y_slot]() {
            WAGGLE_ZONE("axpy execute");
            detail::tiled_axpy<T>(as<T>(alpha_pf), *static_cast<XType const *>(x_slot->ptr), static_cast<YType *>(y_slot->ptr));
        };
        TiledElementwiseDescriptor edesc;
        edesc.op           = TiledElementwiseOp::Axpy;
        edesc.params.alpha = alpha_pf;
        // Y is listed as an INPUT as well as an output: tiled_axpy computes
        // Y += alpha*X, so it reads its destination. Omitting it hides the
        // accumulation from the scheduler and the liveness passes -- Reorder could
        // move this past another writer of Y, and DeadNodeElimination could treat
        // the value being accumulated onto as dead. Same convention as dense axpy.
        ctx.record(OpKind::Custom, std::move(label), {x_id, y_id}, {y_id}, std::move(executor), std::move(edesc));
    } else {
        static_assert(detail::ImplBackedTensor<XType> && detail::ImplBackedTensor<YType>,
                      "cg::axpy: non-tiled operands must be dense tensors, views or runtime tensors");
        using T   = typename XType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::axpy", X, Y)) {
            detail::eager_axpy<T>(alpha, X.impl(), Y->impl());
            return;
        }
        TensorId const x_id = ctx.get_slot(X).first;
        TensorId const y_id = ctx.get_slot(*Y).first;
        detail::capture_axpy<T>(ctx, alpha, x_id, y_id, X.name(), Y->name(), detail::tensor_rank(*Y));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// axpby: Y = alpha * X + beta * Y
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware AXPBY: ``Y = alpha * X + beta * Y`` (extended BLAS level-1).
///
/// Like ``axpy`` but also scales the destination by ``beta`` first.
/// X and Y must have the same dtype and shape.
template <TensorConcept XType, TensorConcept YType>
    requires SameUnderlying<XType, YType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 4 combinations of (X, Y) x (owning, view), per dtype.
//
// float
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("axpby", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("axpby", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("axpby", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("axpby", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("axpby", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("axpby", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void axpby(typename XType::ValueType alpha, XType const &X, typename XType::ValueType beta, YType *Y) {
    if constexpr (TiledTensorConcept<XType> || TiledTensorConcept<YType>) {
        static_assert(TiledTensorConcept<XType> && TiledTensorConcept<YType>,
                      "cg::axpby with a tiled operand requires both X and Y to be TiledRuntimeTensor");
        // Y = alpha*X + beta*Y decomposes into the two tiled primitives the
        // graph already executes, captures, and lowers (TiledExpansion):
        // scale the destination, then accumulate. Grid agreement and
        // absent-tile semantics are those ops' own rules: a tile absent from
        // Y stays absent under the scale (it is a rigorous zero), and a tile
        // present only in X is created zeroed by the accumulate.
        scale(beta, Y);
        axpy(alpha, X, Y);
        return;
    } else {
        static_assert(detail::ImplBackedTensor<XType> && detail::ImplBackedTensor<YType>,
                      "cg::axpby: non-tiled operands must be dense tensors, views or runtime tensors");
        using T   = typename XType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::axpby", X, Y)) {
            detail::eager_axpby<T>(alpha, X.impl(), beta, Y->impl());
            return;
        }
        TensorId const x_id = ctx.get_slot(X).first;
        TensorId const y_id = ctx.get_slot(*Y).first;
        detail::capture_axpby<T>(ctx, alpha, beta, x_id, y_id, detail::tensor_rank(*Y));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// gemm: C = alpha * op(A) * op(B) + beta * C
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware GEMM: ``C = alpha * op(A) * op(B) + beta * C``.
///
/// ``trans_a`` and ``trans_b`` (Python kwargs, default ``False``) request
/// the transpose of the corresponding matrix. All three tensors must be
/// rank 2; a clear ``RankError`` is raised up front otherwise rather
/// than letting the BLAS kernel fail mid-pipeline.
///
/// A, B, C may be any combination of owning tensor and view, and of the
/// compile-time-rank (``Tensor``) and runtime-rank (``RuntimeTensor``)
/// families, so long as they share an underlying element type. Views alias
/// their parents so writes through C-view land in the parent and the
/// optimization passes see the dependency via ``TensorHandle::aliases``.
template <bool TransA, bool TransB, MatrixOperand AType, MatrixOperand BType, MatrixOperand CType, typename U>
    requires std::convertible_to<U, typename AType::ValueType> && SameUnderlying<AType, BType, CType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_TEMPLATE_KWARGS("trans_a", "trans_b")
// All 8 combinations of (A, B, C) x (owning, view), per dtype, per (TransA, TransB)
// bool pair. INSTANTIATE_BOOLS expands each line to 4 entries (T/F)x(T/F).
//
// float: AAA/AAV/AVA/AVV/VAA/VAV/VVA/VVV (A = owning, V = view)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
// double
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
// complex<float>
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
// complex<double>
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
// clang-format on
void gemm(U const alpha, AType const &A, BType const &B, U const beta, CType *C) {
    // Folds away for an operand whose type fixes rank 2; a runtime-rank one
    // pays three comparisons and gets a clear error instead of a BLAS failure.
    if (detail::tensor_rank(A) != 2 || detail::tensor_rank(B) != 2 || detail::tensor_rank(*C) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gemm requires rank-2 tensors; got ranks {}, {}, {}.", detail::tensor_rank(A),
                                detail::tensor_rank(B), detail::tensor_rank(*C));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType> && CoreBasicTensorConcept<CType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T       = typename AType::ValueType;
    char const ta = TransA ? 't' : 'n', tb = TransB ? 't' : 'n';
    auto      &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gemm", A, B, C)) {
        detail::eager_gemm<T>(ta, tb, static_cast<T>(alpha), A.impl(), nullptr, B.impl(), nullptr, static_cast<T>(beta), C->impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const b_id = ctx.get_slot(B).first;
    TensorId const c_id = ctx.get_slot(*C).first;
    detail::capture_gemm<T>(ctx, ta, tb, true, static_cast<T>(alpha), static_cast<T>(beta), beta != U{}, a_id, b_id, c_id);
}

/// Graph-aware GEMM with runtime ``Transpose`` op flags (N / T / C).
///
/// The companion of the bool ``trans_a``/``trans_b`` overload above; this one
/// adds conjugate-transpose (``Transpose::C``) for complex operands by routing
/// through the runtime-char ``linear_algebra::gemm`` (BLAS 'c'). The bool
/// overload still resolves ``trans_a=True/False``; pass ``trans_a=Transpose.C``
/// to reach this one. Defaults are ``Transpose::N`` so an untransposed call is
/// unambiguous.
template <RuntimeRankTensorConcept AType, RuntimeRankTensorConcept BType, RuntimeRankTensorConcept CType, typename U>
    requires std::convertible_to<U, typename AType::ValueType> && SameUnderlying<AType, BType, CType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// float: AAA/AAV/AVA/AVV/VAA/VAV/VVA/VVV, where A = owning and V = view
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
// double
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
// complex<float>
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
// complex<double>
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
// clang-format on
void gemm(U const alpha, AType const &A, BType const &B, U const beta, CType *C,
          linear_algebra::Transpose trans_a = linear_algebra::Transpose::N,
          linear_algebra::Transpose trans_b = linear_algebra::Transpose::N) {
    if (A.rank() != 2 || B.rank() != 2 || C->rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gemm requires rank-2 tensors; got ranks {}, {}, {}.", A.rank(), B.rank(), C->rank());
    }
    char const ta = static_cast<char>(trans_a), tb = static_cast<char>(trans_b);

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType> && CoreBasicTensorConcept<CType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gemm", A, B, C)) {
        detail::eager_gemm<T>(ta, tb, static_cast<T>(alpha), A.impl(), detail::symmetry_of(A), B.impl(), detail::symmetry_of(B),
                              static_cast<T>(beta), C->impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const b_id = ctx.get_slot(B).first;
    TensorId const c_id = ctx.get_slot(*C).first;
    detail::capture_gemm<T>(ctx, ta, tb, false, static_cast<T>(alpha), static_cast<T>(beta), beta != U{}, a_id, b_id, c_id);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemv: y = alpha * op(A) * z + beta * y
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware GEMV: ``y = alpha * op(A) * z + beta * y``.
///
/// ``trans_a`` (Python kwarg, default ``False``) transposes A. A must be
/// rank 2 and z, y must be rank 1; a ``RankError`` is raised otherwise.
template <bool TransA, MatrixOperand AType, VectorOperand XType, VectorOperand YType, typename U>
    requires(SameUnderlying<AType, XType, YType> && std::convertible_to<U, typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_TEMPLATE_KWARGS("trans_a")
// All 8 combinations of (A, X, Y) x (owning, view), per dtype. Same-dtype
// across operands is enforced by SameUnderlying above.
//
// float
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
// double
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
// complex<float>
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
// complex<double>
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_BOOLS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
// clang-format on
void gemv(U const alpha, AType const &A, XType const &z, U const beta, YType *y) {
    if (detail::tensor_rank(A) != 2 || detail::tensor_rank(z) != 1 || detail::tensor_rank(*y) != 1) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gemv requires A rank-2 and x/y rank-1; got {}, {}, {}.", detail::tensor_rank(A),
                                detail::tensor_rank(z), detail::tensor_rank(*y));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<XType> && CoreBasicTensorConcept<YType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T        = typename AType::ValueType;
    char const ta  = TransA ? 't' : 'n';
    auto      &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gemv", A, z, y)) {
        detail::eager_gemv<T>(ta, static_cast<T>(alpha), A.impl(), z.impl(), static_cast<T>(beta), y->impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const z_ref = ctx.get_slot(z);
    auto const y_ref = ctx.get_slot(*y);
    detail::capture_gemv<T>(ctx, ta, true, static_cast<T>(alpha), static_cast<T>(beta), beta != U{}, a_ref, z_ref, y_ref);
}

/// Graph-aware GEMV with a runtime ``Transpose`` op flag (N / T / C).
///
/// The companion of the bool ``trans_a`` overload above; adds conjugate-transpose
/// (``Transpose::C``) for complex A via the runtime-char ``linear_algebra::gemv``.
/// The bool overload still resolves ``trans_a=True/False``; pass
/// ``trans_a=Transpose.C`` to reach this one. Default ``Transpose::N``.
template <RuntimeRankTensorConcept AType, RuntimeRankTensorConcept XType, RuntimeRankTensorConcept YType, typename U>
    requires(SameUnderlying<AType, XType, YType> && std::convertible_to<U, typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// float
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          float)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, float)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          float)
// double
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          double)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, double)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          double)
// complex<float>
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, std::complex<float>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            std::complex<float>)
// complex<double>
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, std::complex<double>)
APIARY_INSTANTIATE_AS("gemv", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          std::complex<double>)
// clang-format on
void gemv(U const alpha, AType const &A, XType const &z, U const beta, YType *y,
          linear_algebra::Transpose trans_a = linear_algebra::Transpose::N) {
    if (A.rank() != 2 || z.rank() != 1 || y->rank() != 1) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gemv requires A rank-2 and x/y rank-1; got {}, {}, {}.", A.rank(), z.rank(), y->rank());
    }
    char const ta = static_cast<char>(trans_a);

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gemv", A, z, y)) {
        detail::eager_gemv<T>(ta, static_cast<T>(alpha), A.impl(), z.impl(), static_cast<T>(beta), y->impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const z_ref = ctx.get_slot(z);
    auto const y_ref = ctx.get_slot(*y);
    detail::capture_gemv<T>(ctx, ta, false, static_cast<T>(alpha), static_cast<T>(beta), beta != U{}, a_ref, z_ref, y_ref);
}

// ─────────────────────────────────────────────────────────────────────────────
// ger: A += alpha * X * Y^T
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware GER (rank-1 update): ``A += alpha * X * Y^T``.
///
/// Outer product of vectors X and Y added to matrix A. X and Y must be
/// rank 1; A must be rank 2.
template <MatrixOperand AType, VectorOperand XType, VectorOperand YType>
    requires SameUnderlying<AType, XType, YType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 8 combinations of (A, X, Y) x (owning, view), per dtype. Same-dtype
// across operands is enforced by SameUnderlying above.
//
// float
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("ger", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("ger", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void ger(typename AType::ValueType alpha, XType const &X, YType const &Y, AType *A) {
    if (detail::tensor_rank(X) != 1 || detail::tensor_rank(Y) != 1 || detail::tensor_rank(*A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::ger requires X/Y rank-1 and A rank-2; got {}, {}, {}.", detail::tensor_rank(X),
                                detail::tensor_rank(Y), detail::tensor_rank(*A));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<XType> && CoreBasicTensorConcept<YType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::ger", X, Y, A)) {
        detail::eager_ger<T>(false, alpha, X.impl(), Y.impl(), A->impl());
        return;
    }
    auto const x_ref = ctx.get_slot(X);
    auto const y_ref = ctx.get_slot(Y);
    auto const a_ref = ctx.get_slot(*A);
    detail::capture_ger<T>(ctx, false, alpha, x_ref, y_ref, a_ref);
}

/// Graph-aware conjugating rank-1 update (GERC): ``A += alpha * X * Y^H``.
///
/// The Hermitian counterpart of ``ger``, which computes ``A += alpha * X * Y^T``:
/// here the second vector is conjugated. Complex operands only; for real operands
/// use ``ger``. Backed by linear_algebra::gerc (BLAS cgerc/zgerc).
template <RuntimeRankTensorConcept AType, RuntimeRankTensorConcept XType, RuntimeRankTensorConcept YType>
    requires SameUnderlying<AType, XType, YType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// complex<float>
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gerc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void gerc(typename AType::ValueType alpha, XType const &X, YType const &Y, AType *A) {
    if (X.rank() != 1 || Y.rank() != 1 || A->rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gerc requires X/Y rank-1 and A rank-2; got {}, {}, {}.", X.rank(), Y.rank(), A->rank());
    }

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gerc", X, Y, A)) {
        detail::eager_ger<T>(true, alpha, X.impl(), Y.impl(), A->impl());
        return;
    }
    auto const x_ref = ctx.get_slot(X);
    auto const y_ref = ctx.get_slot(Y);
    auto const a_ref = ctx.get_slot(*A);
    detail::capture_ger<T>(ctx, true, alpha, x_ref, y_ref, a_ref);
}

// ─────────────────────────────────────────────────────────────────────────────
// dot: result = sum(A * B)
// ─────────────────────────────────────────────────────────────────────────────

template <TensorConcept AType, TensorConcept BType>
    requires SameRank<AType, BType> && InSamePlace<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// Tiled operands: a tiled dot reduces over the grid, the shape of a
// per-iteration amplitude container. See BenchmarkBlockTileReduction.
APIARY_INSTANTIATE_AS("dot", einsums::TiledRuntimeTensor<float>,                einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("dot", einsums::TiledRuntimeTensor<double>,               einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("dot", einsums::TiledRuntimeTensor<std::complex<float>>,  einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// View operands: match the 3-arg dot(result, A, B) form, which already accepts
// non-contiguous views. Without these the scalar-returning dot(A, B) rejected a
// view argument (no matching overload) even though its template handles any
// TensorConcept.
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<float>,                                                       einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<float>,                                                       einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<double>,                                                      einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<double>,                                                      einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<float>>,                                          einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<float>>,                                          einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto dot(AType const &A, BType const &B) -> BiggestTypeT<typename AType::ValueType, typename BType::ValueType> {
    detail::reject_if_capturing("cg::dot(A, B) returning scalar cannot be used during graph capture. "
                                "Use cg::einsum(\" <- i ; i\", &result, A, B) instead.",
                                "cg::dot", A, B);
    // A reduction's summation order is its thread count's, so an unfenced dot is a function of the machine as well as of
    // the operands. See @ref blas::SerialVendorScope.
    blas::SerialVendorScope const serial;
    return linear_algebra::dot(A, B);
}

/// Graph-aware dot product writing result to a pre-allocated scalar.
/// Unlike dot(A, B) which throws during capture, this overload records the
/// operation into the graph and can be used with distributed tensors.
template <TensorConcept AType, TensorConcept BType>
    requires SameRank<AType, BType> && InSamePlace<AType, BType>
void dot(BiggestTypeT<typename AType::ValueType, typename BType::ValueType> *result, AType const &A, BType const &B) {
    using ResultT = BiggestTypeT<typename AType::ValueType, typename BType::ValueType>;

    auto &ctx = CaptureContext::current();

    // The library entries cover the dense same-type case and only that. A block or
    // disk operand has no single buffer, and a mixed-dtype dot (this overload's
    // requires clause allows one) has no single dtype to key on; both keep the
    // typed kernel and a capture-baked closure, and report as blockers.
    if constexpr (CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType> && std::is_same_v<typename AType::ValueType, ResultT> &&
                  std::is_same_v<typename BType::ValueType, ResultT>) {
        if (detail::runs_eagerly(ctx, "cg::dot", A, B)) {
            *result = detail::eager_dot<ResultT>(A.impl(), B.impl(), false);
            return;
        }
        TensorId const a_id = ctx.get_slot(A).first;
        TensorId const b_id = ctx.get_slot(B).first;
        TensorId const r_id = ctx.get_or_register_scalar(result, "dot_result");
        // Rank is keyed on the destination, which is a registered scalar: 0.
        detail::capture_dot<ResultT>(ctx, false, a_id, b_id, r_id, 0);
    } else {
        if (detail::runs_eagerly(ctx, "cg::dot", A, B)) {
            WAGGLE_ZONE("dot eager");
            // A reduction's summation order is its thread count's, so the fence is what makes this a function of the operands alone.
            blas::SerialVendorScope const serial;
            *result = linear_algebra::dot(A, B);
            return;
        }

        WAGGLE_ZONE("dot capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [b_id, b_slot] = ctx.get_slot(B);
        TensorId r_id       = ctx.get_or_register_scalar(result, "dot_result");

        auto executor = [result, a_slot, b_slot]() {
            WAGGLE_ZONE("dot execute");
            blas::SerialVendorScope const serial;
            *result = linear_algebra::dot(*static_cast<AType const *>(a_slot->ptr), *static_cast<BType const *>(b_slot->ptr));
        };

        ctx.record(OpKind::Dot, "dot", {a_id, b_id}, {r_id}, std::move(executor));
    }
}

namespace detail {

/// ``result := sum_i A_i * B_i``, or ``sum_i conj(A_i) * B_i`` when @p Conj: the one body behind
/// cg::dot and cg::dotc (the python-facing, result-into-tensor forms).
template <bool Conj, typename ResultType, typename AType, typename BType>
void dot_into(ResultType *result, AType const &A, BType const &B) {
    using T = typename AType::ValueType;
    if (result->size() < 1) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::{}: result tensor must have at least one element", Conj ? "dotc" : "dot");
    }

    auto &ctx = CaptureContext::current();
    if constexpr (TiledTensorConcept<AType>) {
        // Tiled operands compose per-tile dots.
        auto compute = [](AType const &a, BType const &b) -> T {
            // A reduction's summation order is its thread count's, so the fence is what makes this a function of the operands alone.
            blas::SerialVendorScope const serial;
            return tiled_dot<Conj, T>(a, b);
        };

        if (detail::runs_eagerly(ctx, Conj ? "cg::dotc" : "cg::dot", result, A, B)) {
            WAGGLE_ZONE(Conj ? "dotc_python eager" : "dot_python eager");
            result->data()[0] = compute(A, B);
            return;
        }

        WAGGLE_ZONE(Conj ? "dotc_python capture" : "dot_python capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [b_id, b_slot] = ctx.get_slot(B);
        auto [r_id, r_slot] = ctx.get_slot(*result);
        auto executor       = [a_slot, b_slot, r_slot, compute]() {
            WAGGLE_ZONE(Conj ? "dotc_python execute" : "dot_python execute");
            auto *r_ptr      = static_cast<ResultType *>(r_slot->ptr);
            r_ptr->data()[0] = compute(*static_cast<AType const *>(a_slot->ptr), *static_cast<BType const *>(b_slot->ptr));
        };
        // The descriptor lets TiledExpansion lower this node onto per-tile
        // ids instead of stranding its whole-tensor tiled operands.
        TiledDotDescriptor td;
        td.conjugated = Conj;
        ctx.record(OpKind::Dot, Conj ? "dotc" : "dot", {a_id, b_id}, {r_id}, std::move(executor), std::move(td));
    } else {
        if (detail::runs_eagerly(ctx, Conj ? "cg::dotc" : "cg::dot", result, A, B)) {
            result->data()[0] = eager_dot<T>(A.impl(), B.impl(), Conj);
            return;
        }
        // Register the result as a normal tensor slot (not a scalar handle) so
        // downstream tensor ops (scale, axpy, ...) on the same tensor see the
        // same slot id; get_or_register_scalar would key by data()[0] and
        // collide with get_slot(*result), giving rank-0 metadata to the scale.
        TensorId const a_id = ctx.get_slot(A).first;
        TensorId const b_id = ctx.get_slot(B).first;
        TensorId const r_id = ctx.get_slot(*result).first;
        capture_dot<T>(ctx, Conj, a_id, b_id, r_id, tensor_rank(*result));
    }
}

} // namespace detail

/// Python-friendly graph-aware dot: writes the result into ``result->data()[0]``.
///
/// ``result`` is a pre-allocated rank-1 (or higher, but only element 0 is
/// touched) tensor that gives Python users a graph-native scalar handle, so
/// SCF energy patterns like ``e = ½ Σ D · (H+F)`` can be captured.
template <CoreBasicTensorConcept ResultType, typename AType, typename BType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename BType::ValueType> && DenseOrTiled<AType> && DenseOrTiled<BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 8 combinations of (Result, A, B) x (owning, view), per dtype. Same-dtype
// across operands is enforced by the requires clause above. View arguments
// alias their parent so reads through them participate in the graph's
// dependency edges via TensorHandle::aliases.
//
// float: RRR/RRV/RVR/RVV/VRR/VRV/VVR/VVV
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>,                                                    einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>,                                                    einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<float>,                                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<float>,                                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<float>,                                          einsums::RuntimeTensorView<float>,                                                    einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<float>,                                          einsums::RuntimeTensorView<float>,                                                    einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<double>,                                         einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<double>,                                         einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<double>,                                         einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<double>,                                         einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dot", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// all-tiled operands, dense scalar result, per dtype
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void dot_python(ResultType *result, AType const &A, BType const &B) {
    detail::dot_into<false>(result, A, B);
}

/// Graph-aware Hermitian inner product: ``result := sum_i conj(A_i) * B_i``.
///
/// The conjugating counterpart of ``dot``, the bilinear ``sum A_i B_i``. For real
/// dtypes this coincides with ``dot``. Backed by ``true_dot``, which uses BLAS
/// dotc on the contiguous complex path.
template <CoreBasicTensorConcept ResultType, typename AType, typename BType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename BType::ValueType> && DenseOrTiled<AType> && DenseOrTiled<BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// float: RRR/RRV/RVR/RVV/VRR/VRV/VVR/VVV
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>,                                                    einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>,                                                    einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<float>,                                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<float>,                                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<float>,                                          einsums::RuntimeTensorView<float>,                                                    einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<float>,                                          einsums::RuntimeTensorView<float>,                                                    einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<double>,                                         einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<double>,                                         einsums::GeneralRuntimeTensor<double, std::allocator<double>>,              einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<double>,                                         einsums::RuntimeTensorView<double>,                                                  einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<double>,                                         einsums::RuntimeTensorView<double>,                                                  einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,    einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,  einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("dotc", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("dotc", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void dotc_python(ResultType *result, AType const &A, BType const &B) {
    detail::dot_into<true>(result, A, B);
}

// ─────────────────────────────────────────────────────────────────────────────
// reductions: sum / max  (write a scalar into result->data()[0])
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware sum of every element, written into ``result->data()[0]``.
///
/// Mirrors dot_python's scalar-into-[1]-tensor convention: eager when not
/// capturing, an opaque @ref OpKind::Custom node otherwise. Stride-correct
/// (works on slice/transpose views). Backs the numpy-style ``A.sum()`` /
/// ``A.mean()``.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                              einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                              einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,                            einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,                            einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("sum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void sum_python(ResultType *result, AType const &A) {
    using T = typename AType::ValueType;
    if (result->size() < 1)
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::sum: result tensor must have at least one element");

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::sum", result, A)) {
        result->data()[0] = detail::eager_sum<T>(A.impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const r_ref = ctx.get_slot(*result);
    detail::capture_sum<T>(ctx, r_ref, a_ref);
}

/// Graph-aware maximum element (real dtypes), written into ``result->data()[0]``.
/// Backs the numpy-style ``A.max()``. Real dtypes only, since complex ordering
/// is not meaningful; use ``norm(MAXABS)`` for the largest magnitude.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("max", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("max", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,   einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("max", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("max", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
// clang-format on
void max_python(ResultType *result, AType const &A) {
    using T = typename AType::ValueType;
    if (result->size() < 1)
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::max: result tensor must have at least one element");
    if (A.size() == 0)
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::max: cannot reduce an empty tensor");

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::max", result, A)) {
        result->data()[0] = detail::eager_max<T>(A.impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const r_ref = ctx.get_slot(*result);
    detail::capture_max<T>(ctx, r_ref, a_ref);
}

/// Graph-aware scalar minimum (real dtypes), written into ``result->data()[0]``.
///
/// The partner of @ref max_python, and the same contract: NaN anywhere makes the result NaN,
/// as ``numpy.min`` does, an empty tensor is refused, and the node is recorded the way the
/// scalar ``max`` and ``sum`` record theirs. Backs the numpy-style ``A.min()``.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("min", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("min", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("min", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("min", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
// clang-format on
void min_python(ResultType *result, AType const &A) {
    using T = typename AType::ValueType;
    if (result->size() < 1)
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::min: result tensor must have at least one element");
    if (A.size() == 0)
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::min: cannot reduce an empty tensor");

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::min", result, A)) {
        result->data()[0] = detail::eager_min<T>(A.impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const r_ref = ctx.get_slot(*result);
    detail::capture_min<T>(ctx, r_ref, a_ref);
}

// ─────────────────────────────────────────────────────────────────────────────
// maximum / minimum: element-wise, and by axis
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// The shared body of @ref maximum and @ref minimum.
template <typename CType, typename AType, typename BType>
void elementwise_max_min(char const *op_name, MaxMinOp op, CType *C, AType const &A, BType const &B) {
    using T = typename CType::ValueType;
    require_same_shape(op_name, "A", *C, A);
    require_same_shape(op_name, "B", *C, B);
    reject_partial_alias(op_name, "A", *C, A);
    reject_partial_alias(op_name, "B", *C, B);

    auto &ctx = CaptureContext::current();
    if (runs_eagerly(ctx, op_name, C, A, B)) {
        eager_elementwise_max_min<T>(op, A.impl(), B.impl(), C->impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const b_id = ctx.get_slot(B).first;
    TensorId const c_id = ctx.get_slot(*C).first;
    capture_elementwise_max_min(ctx, op, a_id, b_id, c_id, packed_gemm::get_scalar_type<T>(), tensor_rank(*C));
}

/// The shared body of @ref max_axes and @ref min_axes.
template <typename ResultType, typename AType>
void reduce_axes_max_min(char const *op_name, MaxMinOp op, ResultType *out, AType const &A, std::vector<size_t> axes) {
    using T                  = typename ResultType::ValueType;
    std::vector<size_t> kept = kept_axes(op_name, "reducing", *out, A, axes);
    for (size_t const ax : axes) {
        if (A.dim(ax) == 0) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "{}: axis {} has extent 0, and a maximum or minimum of no elements has no value; numpy refuses "
                                    "the same reduction",
                                    op_name, ax);
        }
    }
    if (provably_overlap(*out, A)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: the destination overlaps the tensor being reduced", op_name);
    }

    auto &ctx = CaptureContext::current();
    if (runs_eagerly(ctx, op_name, out, A)) {
        eager_reduce_axes<T>(op, out->impl(), A.impl(), kept);
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const o_id = ctx.get_slot(*out).first;
    capture_reduce_axes(ctx, op, a_id, o_id, packed_gemm::get_scalar_type<T>(), tensor_rank(*out), std::move(kept));
}

} // namespace detail

/// @brief Graph-aware element-wise maximum: ``C = maximum(A, B)``, as ``numpy.maximum``.
///
/// A NaN in either operand is the result, so a NaN is never silently dropped, and of the two
/// signed zeros the maximum is +0 whichever operand holds it. All three tensors have the same
/// rank and extents; nothing broadcasts. C is overwritten, never accumulated into, so a replay
/// gives the answer the first execution gave.
///
/// C may BE A or B (the same tensor or view), which is how a lower clip is written:
/// ``maximum(&x, x, lo)``. Any other overlap between C and an operand is refused. Together with
/// @ref minimum it clips, and on 1/0 masks it is the logical OR.
///
/// Real element types only: complex numbers have no order, and no complex overload exists.
///
/// @param[out] C The destination.
/// @param[in]  A The first operand.
/// @param[in]  B The second operand.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
/// @throws std::invalid_argument When C partly overlaps A or B.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept CType, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType>
    requires(std::is_same_v<typename CType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename CType::ValueType, typename BType::ValueType> && !IsComplexV<typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("maximum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("maximum", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void maximum(CType *C, AType const &A, BType const &B) {
    detail::elementwise_max_min("cg::maximum", MaxMinOp::Max, C, A, B);
}

/// @brief Graph-aware element-wise minimum: ``C = minimum(A, B)``, as ``numpy.minimum``.
///
/// The mirror of @ref maximum, with the same contract: NaN in either operand is the result, the
/// minimum of the two signed zeros is -0, shapes must match, and C may be A or B but may not
/// otherwise overlap them. ``minimum(&x, x, hi)`` is an upper clip; on 1/0 masks it is the
/// logical AND. Real element types only.
///
/// @param[out] C The destination.
/// @param[in]  A The first operand.
/// @param[in]  B The second operand.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
/// @throws std::invalid_argument When C partly overlaps A or B.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept CType, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType>
    requires(std::is_same_v<typename CType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename CType::ValueType, typename BType::ValueType> && !IsComplexV<typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("minimum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("minimum", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void minimum(CType *C, AType const &A, BType const &B) {
    detail::elementwise_max_min("cg::minimum", MaxMinOp::Min, C, A, B);
}

/// @brief Graph-aware axis-wise maximum: @p A reduced by maximum over @p axes, as ``A.max(axis=...)``.
///
/// The same contract as @ref sum_axes: the axes may come in any order but not twice, each must
/// exist, and @p out has rank ``rank(A) - axes.size()`` with the extents of the surviving axes
/// in their original order. ``out`` is overwritten, never accumulated into.
///
/// NaN anywhere in a reduced line makes that output element NaN, as ``numpy.max`` does. An
/// empty reduced axis is refused, since a maximum of no elements has no value; an empty KEPT
/// axis is an empty result and is fine. Real element types only.
///
/// @param[out] out  The reduction.
/// @param[in]  A    The tensor to reduce. Must not overlap @p out.
/// @param[in]  axes The axes to fold away.
/// @throws std::invalid_argument When an axis is listed twice, a reduced axis is empty, or
///         @p out overlaps @p A.
/// @throws std::out_of_range When an axis does not exist.
/// @throws RankError When @p out has the wrong rank.
/// @throws DimensionError When an extent of @p out is wrong.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("max_axes", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("max_axes", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("max_axes", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("max_axes", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("max_axes", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("max_axes", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("max_axes", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("max_axes", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void max_axes(ResultType *out, AType const &A, std::vector<size_t> axes) {
    detail::reduce_axes_max_min("cg::max_axes", MaxMinOp::Max, out, A, std::move(axes));
}

/// @brief Graph-aware axis-wise minimum: @p A reduced by minimum over @p axes, as ``A.min(axis=...)``.
///
/// The mirror of @ref max_axes, with the same contract and the same refusals.
///
/// @param[out] out  The reduction.
/// @param[in]  A    The tensor to reduce. Must not overlap @p out.
/// @param[in]  axes The axes to fold away.
/// @throws std::invalid_argument When an axis is listed twice, a reduced axis is empty, or
///         @p out overlaps @p A.
/// @throws std::out_of_range When an axis does not exist.
/// @throws RankError When @p out has the wrong rank.
/// @throws DimensionError When an extent of @p out is wrong.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("min_axes", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("min_axes", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("min_axes", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("min_axes", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("min_axes", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("min_axes", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("min_axes", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("min_axes", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void min_axes(ResultType *out, AType const &A, std::vector<size_t> axes) {
    detail::reduce_axes_max_min("cg::min_axes", MaxMinOp::Min, out, A, std::move(axes));
}

// ─────────────────────────────────────────────────────────────────────────────
// compare / where: 1/0 masks and the select that reads them
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Graph-aware element-wise comparison into a mask: ``out = (A op B) ? 1 : 0``.
///
/// A mask is an ordinary tensor of the operands' real type holding exactly 1 or 0; there is no
/// bool dtype. That is the convention the ``is_zero`` element op already uses, so masks compose
/// with what exists: @ref direct_product is AND, @ref maximum is OR, and ``1 - m`` is NOT.
///
/// @p op is one of ``gt``, ``ge``, ``lt``, ``le``, ``eq``, ``ne``, the spellings a loop or branch
/// predicate's @ref CmpOp uses. NaN follows IEEE and NumPy: every comparison involving a NaN gives
/// 0 except ``ne``, which gives 1. All three tensors have the same rank and extents; nothing
/// broadcasts. @p out is overwritten, and may be A or B (the same tensor or view); any other
/// overlap is refused. Real element types only: complex numbers have no order.
///
/// @param[out] out The mask.
/// @param[in]  A   The left operand.
/// @param[in]  B   The right operand.
/// @param[in]  op  The comparison's name.
/// @throws std::invalid_argument When @p op names no comparison (the message lists them), or
///         @p out partly overlaps an operand.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename ResultType::ValueType, typename BType::ValueType> && !IsComplexV<typename ResultType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void compare(ResultType *out, AType const &A, BType const &B, std::string_view op) {
    using T         = typename ResultType::ValueType;
    CmpOp const cmp = detail::compare_op_from_name("cg::compare", op);
    detail::require_same_shape("cg::compare", "A", *out, A);
    detail::require_same_shape("cg::compare", "B", *out, B);
    detail::reject_partial_alias("cg::compare", "A", *out, A);
    detail::reject_partial_alias("cg::compare", "B", *out, B);

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::compare", out, A, B)) {
        detail::eager_compare<T>(cmp, A.impl(), B.impl(), out->impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const b_id = ctx.get_slot(B).first;
    TensorId const o_id = ctx.get_slot(*out).first;
    detail::capture_compare(ctx, cmp, a_id, b_id, std::nullopt, o_id, packed_gemm::get_scalar_type<T>(), detail::tensor_rank(*out));
}

/// @brief Graph-aware comparison against a number: ``out = (A op s) ? 1 : 0``.
///
/// The contract of the tensor form, with B replaced by @p scalar. The number is converted to the
/// element type once, so a ``float`` tensor is compared against ``float(s)``, which is what NumPy
/// does with a Python scalar. It is saved with the node, so a reloaded graph compares against the
/// same value.
///
/// @param[out] out    The mask; may be A.
/// @param[in]  A      The left operand.
/// @param[in]  scalar The right-hand side.
/// @param[in]  op     The comparison's name.
/// @throws std::invalid_argument When @p op names no comparison, or @p out partly overlaps A.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename ResultType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("compare", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("compare", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void compare(ResultType *out, AType const &A, double scalar, std::string_view op) {
    using T         = typename ResultType::ValueType;
    CmpOp const cmp = detail::compare_op_from_name("cg::compare", op);
    detail::require_same_shape("cg::compare", "A", *out, A);
    detail::reject_partial_alias("cg::compare", "A", *out, A);

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::compare", out, A)) {
        detail::eager_compare_scalar<T>(cmp, A.impl(), scalar, out->impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const o_id = ctx.get_slot(*out).first;
    detail::capture_compare(ctx, cmp, a_id, std::nullopt, scalar, o_id, packed_gemm::get_scalar_type<T>(), detail::tensor_rank(*out));
}

/// @brief Graph-aware select: ``out = (mask != 0) ? A : B``, as ``numpy.where``.
///
/// A true select, never ``mask*A + (1-mask)*B``: the element not chosen takes no part in the
/// result, so an inf or NaN in the branch not taken (a division by zero there, say) cannot turn
/// the answer into NaN the way ``0 * inf`` would.
///
/// Any nonzero mask value counts as true, so a mask that came through arithmetic still selects.
/// A NaN mask entry is true as well, since NaN is not equal to zero; that is NumPy's truthiness.
///
/// All four tensors have the same rank and extents; nothing broadcasts, and a constant branch is
/// a filled tensor. @p out is overwritten and may be any of the three operands (the same tensor
/// or view); any other overlap is refused. Real element types only.
///
/// @param[out] out  The result.
/// @param[in]  mask The selector.
/// @param[in]  A    Chosen where the mask is nonzero.
/// @param[in]  B    Chosen where it is zero.
/// @throws std::invalid_argument When @p out partly overlaps an operand.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept MaskType, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType>
    requires(std::is_same_v<typename ResultType::ValueType, typename MaskType::ValueType> &&
             std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename ResultType::ValueType, typename BType::ValueType> && !IsComplexV<typename ResultType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("where", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void where(ResultType *out, MaskType const &mask, AType const &A, BType const &B) {
    using T = typename ResultType::ValueType;
    detail::require_same_shape("cg::where", "mask", *out, mask);
    detail::require_same_shape("cg::where", "A", *out, A);
    detail::require_same_shape("cg::where", "B", *out, B);
    detail::reject_partial_alias("cg::where", "mask", *out, mask);
    detail::reject_partial_alias("cg::where", "A", *out, A);
    detail::reject_partial_alias("cg::where", "B", *out, B);

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::where", out, mask, A, B)) {
        detail::eager_select<T>(mask.impl(), A.impl(), B.impl(), out->impl());
        return;
    }
    TensorId const m_id = ctx.get_slot(mask).first;
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const b_id = ctx.get_slot(B).first;
    TensorId const o_id = ctx.get_slot(*out).first;
    detail::capture_select(ctx, m_id, a_id, b_id, o_id, packed_gemm::get_scalar_type<T>(), detail::tensor_rank(*out));
}

// ─────────────────────────────────────────────────────────────────────────────
// elementwise: a formula over several tensors
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief A tensor and the name a formula calls it by; see @ref elementwise.
 *
 * Refers to the tensor, which must outlive the call.
 * @tparam T The element type.
 * @versionadded{2.0.0}
 */
template <typename T>
class ElementwiseOperand {
  public:
    /// @param[in] name   A letter or underscore, then letters, digits and underscores.
    /// @param[in] tensor The tensor it stands for.
    template <CoreBasicTensorConcept TensorType>
        requires(std::is_same_v<typename TensorType::ValueType, T> && !TiledTensorConcept<TensorType>)
    ElementwiseOperand(std::string name, TensorType const &tensor)
        : _name(std::move(name)), _tensor(&tensor), _impl(&tensor.impl()),
          _id([](CaptureContext &ctx, void const *t) { return ctx.get_slot(*static_cast<TensorType const *>(t)).first; }),
          _refuse_scratch([](void const *t, char const *op) { detail::refuse_scratch_operand(*static_cast<TensorType const *>(t), op); }) {}

    /// The name.
    [[nodiscard]] std::string const &name() const { return _name; }
    /// The tensor's elements.
    [[nodiscard]] einsums::detail::TensorImpl<T> const *impl() const { return _impl; }
    /// The tensor's id in the graph being captured, registering it when it is new.
    [[nodiscard]] TensorId id(CaptureContext &ctx) const { return _id(ctx, _tensor); }
    /// Throw when the tensor is a graph's intermediate and that graph is not running.
    void refuse_scratch(char const *op) const { _refuse_scratch(_tensor, op); }

  private:
    std::string                           _name;
    void const                           *_tensor;
    einsums::detail::TensorImpl<T> const *_impl;
    TensorId (*_id)(CaptureContext &, void const *);
    void (*_refuse_scratch)(void const *, char const *);
};

/**
 * @brief Graph-aware element-wise formula: compute @p spec for each element of @p C.
 *
 * @code
 * // Regularized amplitudes, with the denominator already formed.
 * cg::elementwise("i,j,a,b <- -g * expm1(-s * D^2) / D", &T, {{"g", G}, {"D", D}}, {{"s", 0.5}});
 *
 * // The same denominator from the energies, never stored.
 * cg::elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", &T, {{"g", G}, {"e", eps_occ}, {"v", eps_vir}});
 * @endcode
 *
 * The text left of the arrow names the output's indices, and right of it is the formula:
 *
 * - A name stands for an operand. Bare, the operand has the output's shape. With brackets it states its
 *   indices, and is repeated along the output's other axes; ``t[]`` reads a rank-0 tensor. Every index is
 *   one of the output's, since nothing is summed.
 * - ``+ - * /``, and ``^`` with a real constant exponent. ``-x^2`` is ``-(x^2)``, and
 *   ``x^2^3`` is ``x^(2^3)``.
 * - ``min(a, b)``, ``max(a, b)`` and ``conj(a)``, and any operation in the element-op registry by name,
 *   with its number second when it takes one: ``exp(x)``, ``clip_min(x, 0)``. See @ref element_transform.
 * - ``< <= > >= == !=`` give 1 or 0, and ``where(condition, a, b)`` is ``a`` where the condition is not
 *   zero and ``b`` elsewhere. Both are computed for every element. Multiply conditions to require both.
 *   Comparisons, ``min``, ``max`` and ``where`` are for real element types only.
 *
 * Every value has the element type of @p C. Everything is computed a small block of elements at a time,
 * so the operands are read once and no intermediate tensor is stored; threads divide the blocks and the
 * result does not depend on their number.
 *
 * The output is overwritten. It may be an operand too when it is read with its own indices; any other
 * provable overlap is refused. A zero extent makes the call a no-op.
 *
 * @param[in]     spec     ``"<output indices> <- <formula>"``.
 * @param[in,out] C        The output.
 * @param[in]     operands The tensors, by name. Each has to appear in the formula.
 * @param[in]     scalars  Numbers, by name. A capture records their values, so changing one later needs a
 *                         new capture; a number that has to change between replays can be a rank-0 tensor.
 * @throws std::invalid_argument When the formula is malformed, uses something that is not defined for the
 *         element type, or when the output overlaps an operand in a way it cannot be computed in place.
 * @throws RankError When an operand's rank differs from the number of its indices.
 * @throws DimensionError When an axis and its index disagree on the extent.
 * @versionadded{2.0.0}
 */
template <CoreBasicTensorConcept CType>
    requires(!TiledTensorConcept<CType>)
void elementwise(std::string_view spec, CType *C, std::vector<ElementwiseOperand<typename CType::ValueType>> const &operands,
                 std::vector<ElementwiseScalar> const &scalars = {}) {
    using T = typename CType::ValueType;
    std::vector<std::string>                            names;
    std::vector<einsums::detail::TensorImpl<T> const *> tensors;
    for (auto const &operand : operands) {
        names.push_back(operand.name());
        tensors.push_back(operand.impl());
    }
    ParsedElementwise parsed = parse_elementwise(spec, names, scalars);

    auto      &ctx   = CaptureContext::current();
    bool const eager = detail::runs_eagerly(ctx, "cg::elementwise", C);
    if (eager) {
        for (auto const &operand : operands) {
            operand.refuse_scratch("cg::elementwise");
        }
    }
    detail::elementwise<T>(
        eager ? nullptr : &ctx, std::move(parsed), names, C->impl(), tensors, [&] { return ctx.get_slot(*C).first; },
        [&](std::size_t k) { return operands[k].id(ctx); });
}

/// The compiled half of ``einsums.linalg.elementwise``, which sorts its keyword arguments into these
/// lists: owning tensors, views, and numbers, each with its names.
///
/// @param[in]     spec         The formula, as @ref elementwise takes it.
/// @param[in,out] C            The output.
/// @param[in]     tensor_names The names of @p tensors.
/// @param[in]     tensors      The operands that own their storage.
/// @param[in]     view_names   The names of @p views.
/// @param[in]     views        The operands that are views.
/// @param[in]     scalar_names The names of @p scalars.
/// @param[in]     scalars      The numbers.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept CType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("_elementwise", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("_elementwise", einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void elementwise_python(
    std::string const &spec, CType *C, std::vector<std::string> const &tensor_names,
    std::vector<GeneralRuntimeTensor<typename CType::ValueType, std::allocator<typename CType::ValueType>> const *> tensors,
    std::vector<std::string> const &view_names, std::vector<RuntimeTensorView<typename CType::ValueType> const *> views,
    std::vector<std::string> const &scalar_names, std::vector<std::complex<double>> const &scalars) {
    if (tensor_names.size() != tensors.size() || view_names.size() != views.size() || scalar_names.size() != scalars.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "elementwise: every operand and number needs one name");
    }
    std::vector<ElementwiseOperand<typename CType::ValueType>> operands;
    for (std::size_t k = 0; k < tensors.size(); ++k) {
        operands.emplace_back(tensor_names[k], *tensors[k]);
    }
    for (std::size_t k = 0; k < views.size(); ++k) {
        operands.emplace_back(view_names[k], *views[k]);
    }
    std::vector<ElementwiseScalar> numbers;
    for (std::size_t k = 0; k < scalars.size(); ++k) {
        numbers.push_back({.name = scalar_names[k], .value = scalars[k]});
    }
    elementwise(spec, C, operands, numbers);
}

// ─────────────────────────────────────────────────────────────────────────────
// scan: prefix sums, products, maxima and minima along one axis
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Graph-aware prefix scan of @p A along @p axis, with an associative operator chosen by name.
///
/// @p op is ``sum``, ``prod``, ``max`` or ``min``. Inclusive by default: element k of each line
/// is the fold of elements 0 through k, as ``numpy.cumsum`` computes it. With @p exclusive,
/// element 0 is the operator's identity (0, 1, -inf, +inf) and element k folds through k - 1;
/// with @p reverse the fold runs from the last element toward the first.
///
/// Every index tuple over the other axes is one independent line, walked by stride, so a view,
/// slice or transpose scans as an owning tensor does. A line is folded sequentially, on one
/// thread, and threads divide the lines among themselves, so a sum or product does not depend on
/// the thread count. ``max`` and ``min`` propagate NaN as ``numpy.maximum.accumulate`` does:
/// once a NaN is seen along a line, every later element of that line is NaN.
///
/// @p out has the rank and extents of @p A and is overwritten, never accumulated into, so a
/// replay gives the answer the first execution gave. It may be @p A itself (the same tensor or
/// view), and the scan then runs in place; any other overlap is refused. A zero extent anywhere
/// makes the scan a no-op.
///
/// @param[out] out       The result.
/// @param[in]  A         The tensor to scan.
/// @param[in]  axis      The axis to scan along.
/// @param[in]  op        The operator's name.
/// @param[in]  exclusive Start each line at the identity, shifted by one.
/// @param[in]  reverse   Fold from the last element toward the first.
/// @throws std::out_of_range When @p axis is not an axis of @p A.
/// @throws std::invalid_argument When @p op names no operator (the message lists them), when
///         ``max`` or ``min`` is asked of a complex tensor, which has no order, or when @p out
///         partly overlaps @p A.
/// @throws RankError When the ranks differ.
/// @throws DimensionError When an extent differs.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("scan", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("scan", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void scan(ResultType *out, AType const &A, size_t axis, std::string_view op, bool exclusive = false, bool reverse = false) {
    using T              = typename ResultType::ValueType;
    ScanOp const scan_op = detail::scan_op_from_name("cg::scan", op);
    size_t const rank    = detail::tensor_rank(A);
    if (axis >= rank) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "cg::scan: axis {} is out of range for a rank-{} tensor", axis, rank);
    }
    if constexpr (IsComplexV<T>) {
        if (scan_op == ScanOp::Max || scan_op == ScanOp::Min) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::scan: '{}' orders its elements and complex numbers have no order; max and min scans are real-only",
                                    op);
        }
    }
    detail::require_same_shape("cg::scan", "out", A, *out);
    detail::reject_partial_alias("cg::scan", "A", *out, A);

    ScanDescriptor const desc{.op = scan_op, .axis = axis, .exclusive = exclusive, .reverse = reverse};
    auto                &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::scan", out, A)) {
        detail::eager_scan<T>(desc, A.impl(), out->impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const o_id = ctx.get_slot(*out).first;
    detail::capture_scan(ctx, desc, a_id, o_id, packed_gemm::get_scalar_type<T>(), rank);
}

/// @brief Graph-aware cumulative sum along @p axis, as ``numpy.cumsum``.
///
/// @ref scan with ``op = "sum"``, inclusive and forward: the same contract and the same
/// refusals.
///
/// @param[out] out  The result, the shape of @p A; may be @p A itself.
/// @param[in]  A    The tensor to scan.
/// @param[in]  axis The axis to scan along.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("cumsum", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void cumsum(ResultType *out, AType const &A, size_t axis) {
    scan(out, A, axis, "sum");
}

/// @brief Graph-aware cumulative product along @p axis, as ``numpy.cumprod``.
///
/// @ref scan with ``op = "prod"``, inclusive and forward: the same contract and the same
/// refusals.
///
/// @param[out] out  The result, the shape of @p A; may be @p A itself.
/// @param[in]  A    The tensor to scan.
/// @param[in]  axis The axis to scan along.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("cumprod", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void cumprod(ResultType *out, AType const &A, size_t axis) {
    scan(out, A, axis, "prod");
}

/// @brief Graph-aware running maximum along @p axis, as ``numpy.maximum.accumulate``.
///
/// @ref scan with ``op = "max"``, inclusive and forward: the same contract and the same
/// refusals. Real element types only.
///
/// @param[out] out  The result, the shape of @p A; may be @p A itself.
/// @param[in]  A    The tensor to scan.
/// @param[in]  axis The axis to scan along.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("cummax", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cummax", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cummax", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cummax", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cummax", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cummax", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("cummax", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cummax", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void cummax(ResultType *out, AType const &A, size_t axis) {
    scan(out, A, axis, "max");
}

/// @brief Graph-aware running minimum along @p axis, as ``numpy.minimum.accumulate``.
///
/// @ref scan with ``op = "min"``, inclusive and forward: the same contract and the same
/// refusals. Real element types only.
///
/// @param[out] out  The result, the shape of @p A; may be @p A itself.
/// @param[in]  A    The tensor to scan.
/// @param[in]  axis The axis to scan along.
/// @versionadded{2.0.0}
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType>
    requires(std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && !IsComplexV<typename AType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("cummin", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cummin", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cummin", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("cummin", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("cummin", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cummin", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("cummin", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("cummin", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
// clang-format on
void cummin(ResultType *out, AType const &A, size_t axis) {
    scan(out, A, axis, "min");
}

// ─────────────────────────────────────────────────────────────────────────────
// direct_product: C = alpha * (A ⊙ B) + beta * C
// ─────────────────────────────────────────────────────────────────────────────

template <typename T, TensorConcept AType, TensorConcept BType, TensorConcept CType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 8 combinations of (A, B, C) x (owning, view), per dtype. The first
// template argument is the scalar dtype for alpha/beta.
//
// float
APIARY_INSTANTIATE_AS("direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_product", double, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_product", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void direct_product(T alpha, AType const &A, BType const &B, T beta, CType *C) {
    static_assert(detail::ImplBackedTensor<AType> && detail::ImplBackedTensor<BType> && detail::ImplBackedTensor<CType>,
                  "cg::direct_product: operands must be dense tensors, views or runtime tensors");
    using E   = typename CType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::direct_product", A, B, C)) {
        if constexpr (std::is_same_v<typename AType::ValueType, E> && std::is_same_v<typename BType::ValueType, E>) {
            detail::eager_direct_product<E>(static_cast<E>(alpha), A.impl(), B.impl(), static_cast<E>(beta), C->impl());
        } else {
            linear_algebra::direct_product(alpha, A, B, beta, C);
        }
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const b_id = ctx.get_slot(B).first;
    TensorId const c_id = ctx.get_slot(*C).first;
    detail::capture_elementwise_binary(ctx, OpKind::DirectProduct, PrefactorScalar{alpha}, PrefactorScalar{beta}, beta != T{0}, a_id, b_id,
                                       c_id, packed_gemm::get_scalar_type<E>(), detail::tensor_rank(*C));
}

// ─────────────────────────────────────────────────────────────────────────────
// direct_division: C = alpha * (A ⊘ B) + beta * C
// ─────────────────────────────────────────────────────────────────────────────

template <typename T, TensorConcept AType, TensorConcept BType, TensorConcept CType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 8 combinations of (A, B, C) x (owning, view), per dtype. The first
// template argument is the scalar dtype for alpha/beta.
//
// float
APIARY_INSTANTIATE_AS("direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// tiled: all three operands tiled (mixed tiled/dense is rejected by static_assert)
APIARY_INSTANTIATE_AS("direct_division", float, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("direct_division", double, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<float>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("direct_division", std::complex<double>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void direct_division(T alpha, AType const &A, BType const &B, T beta, CType *C) {
    if constexpr (TiledTensorConcept<AType> || TiledTensorConcept<BType> || TiledTensorConcept<CType>) {
        static_assert(TiledTensorConcept<AType> && TiledTensorConcept<BType> && TiledTensorConcept<CType>,
                      "cg::direct_division with a tiled operand requires all of A, B, C to be TiledRuntimeTensor");
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::direct_division", A, B, C)) {
            WAGGLE_ZONE("direct_division eager");
            detail::tiled_direct_division<T>(alpha, A, B, beta, C);
            return;
        }
        WAGGLE_ZONE("direct_division capture");
        auto [a_id, a_slot]                = ctx.get_slot(A);
        auto [b_id, b_slot]                = ctx.get_slot(B);
        auto [c_id, c_slot]                = ctx.get_slot(*C);
        auto                         label = fmt::format("tiled direct_division({}, {})", A.name(), C->name());
        TiledElementwiseParams const params{.alpha = PrefactorScalar{alpha}, .beta = PrefactorScalar{beta}};
        auto                         executor = [params, a_slot, b_slot, c_slot]() {
            WAGGLE_ZONE("direct_division execute");
            detail::tiled_direct_division<T>(as<T>(params.alpha), *static_cast<AType const *>(a_slot->ptr),
                                             *static_cast<BType const *>(b_slot->ptr), as<T>(params.beta),
                                             static_cast<CType *>(c_slot->ptr));
        };
        TiledElementwiseDescriptor edesc;
        edesc.op     = TiledElementwiseOp::Divide;
        edesc.params = params;
        // beta != 0 reads the destination, same RMW convention as the dense path.
        std::vector<TensorId> ids = (beta != T{0}) ? std::vector<TensorId>{a_id, b_id, c_id} : std::vector<TensorId>{a_id, b_id};
        ctx.record(OpKind::DirectDivision, std::move(label), std::move(ids), {c_id}, std::move(executor), std::move(edesc));
        return;
    } else {
        static_assert(detail::ImplBackedTensor<AType> && detail::ImplBackedTensor<BType> && detail::ImplBackedTensor<CType>,
                      "cg::direct_division: non-tiled operands must be dense tensors, views or runtime tensors");
        using E   = typename CType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::direct_division", A, B, C)) {
            if constexpr (std::is_same_v<typename AType::ValueType, E> && std::is_same_v<typename BType::ValueType, E>) {
                detail::eager_direct_division<E>(static_cast<E>(alpha), A.impl(), B.impl(), static_cast<E>(beta), C->impl());
            } else {
                linear_algebra::direct_division(alpha, A, B, beta, C);
            }
            return;
        }
        TensorId const a_id = ctx.get_slot(A).first;
        TensorId const b_id = ctx.get_slot(B).first;
        TensorId const c_id = ctx.get_slot(*C).first;
        detail::capture_elementwise_binary(ctx, OpKind::DirectDivision, PrefactorScalar{alpha}, PrefactorScalar{beta}, beta != T{0}, a_id,
                                           b_id, c_id, packed_gemm::get_scalar_type<E>(), detail::tensor_rank(*C));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// outer_sum: rank-N result(i_0,...,i_{N-1}) = Σ_k c_k * v_k(i_k)
// ─────────────────────────────────────────────────────────────────────────────

/// Outer sum of N rank-1 vectors with per-axis coefficients.
///
/// Fills ``result`` with
///
/// @code result(i_0, i_1, ..., i_{N-1}) = Σ_k coefficients[k] * vectors[k](i_k)
/// @endcode
///
/// Canonical use case is the MP2/CC energy denominator:
///
/// @code Δ(i,j,a,b) = ε_i + ε_j − ε_a − ε_b
///   ↪ outer_sum(&Δ, {ε_occ, ε_occ, ε_virt, ε_virt}, {+1, +1, -1, -1})
/// @endcode
///
/// If ``coefficients`` is empty, defaults to all +1.
///
/// Capture-aware: outside capture executes immediately; inside capture
/// records a Custom node with each input vector and the result as
/// dependencies. ``result->rank()`` must equal ``vectors.size()`` and
/// ``result->dim(k)`` must equal ``vectors[k]->dim(0)``.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept VectorType>
    requires std::is_same_v<typename ResultType::ValueType, typename VectorType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 4 combinations of (Result, Vectors) x (owning, view), per dtype. The
// vectors list is homogeneous, every element must be the same C++ type,
// since VectorType is a single template parameter shared across the list.
// For the canonical MP2 denominator use case (all four eps vectors are
// owning tensors) this is fine. If you really need a mix of owning and
// view vectors in one call, materialize the view side into an owning
// tensor first via block_copy.
//
// float
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("outer_sum", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void outer_sum(ResultType *result, std::vector<VectorType const *> vectors, std::vector<double> coefficients) {
    using T = typename ResultType::ValueType;

    size_t const N = vectors.size();
    if (N == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::outer_sum: must provide at least one vector");
    }
    if (result->rank() != N) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::outer_sum: result rank ({}) must equal number of vectors ({})", result->rank(), N);
    }
    // Capture-time checks: only rank and null. Dim matching is deferred to
    // execute time because views report their parent's dims at capture time,
    // the slice dims aren't resolved until the View executor runs.
    for (size_t k = 0; k < N; ++k) {
        if (vectors[k] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::outer_sum: vector[{}] is null", k);
        }
        if (vectors[k]->rank() != 1) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::outer_sum: vector[{}] must be rank-1; got rank {}", k, vectors[k]->rank());
        }
    }

    std::vector<T> effective_coeffs(N, T{1});
    if (!coefficients.empty()) {
        if (coefficients.size() != N) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::outer_sum: coefficients length ({}) must equal number of vectors ({})",
                                    coefficients.size(), N);
        }
        for (size_t k = 0; k < N; ++k)
            effective_coeffs[k] = static_cast<T>(coefficients[k]);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::outer_sum", result, vectors)) {
        std::vector<einsums::detail::TensorImpl<T> const *> impls(N);
        for (size_t k = 0; k < N; ++k)
            impls[k] = &vectors[k]->impl();
        detail::eager_outer_sum<T>(result->impl(), impls, effective_coeffs);
        return;
    }
    auto [vector_refs] = detail::slot_lists(ctx, N, {}, vectors);
    auto const r_ref   = ctx.get_slot(*result);
    detail::capture_outer_sum<T>(ctx, r_ref, std::move(vector_refs), std::move(effective_coeffs), std::move(coefficients));
}

// ─────────────────────────────────────────────────────────────────────────────
// batched_gemm: many independent GEMMs as ONE node
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// The half of a BatchedGemmDescriptor that does not depend on where the
/// destinations live: the transpose flags, the prefactors, the batch count,
/// the scalar tag, and the geometry member 0 fixes for the whole batch.
///
/// @ref batched_gemm and @ref batched_gemm_blocked disagree only about the
/// destination, so @p m, @p n and the leading dimensions are the caller's to supply.
template <typename T, typename AType>
BatchedGemmDescriptor make_batched_descriptor(bool trans_a, bool trans_b, double alpha, double beta, size_t count, AType const &a0, int m,
                                              int n, int lda, int ldb, int ldc) {
    BatchedGemmDescriptor d;
    d.trans_a     = trans_a ? 'T' : 'N';
    d.trans_b     = trans_b ? 'T' : 'N';
    d.alpha       = std::complex<double>{alpha, 0.0};
    d.beta        = std::complex<double>{beta, 0.0};
    d.batch_count = static_cast<int>(count);
    d.m           = m;
    d.n           = n;
    d.k           = static_cast<int>(trans_a ? a0.dim(0) : a0.dim(1));
    d.lda         = lda;
    d.ldb         = ldb;
    d.ldc         = ldc;
    d.scalar      = blas_scalar_of<T>();
    return d;
}

/// How `gemm_batch` can address a rank-2 operand, refusing one that it cannot.
///
/// The batched interface takes one base pointer and one leading dimension per
/// operand, which describes a matrix only when one axis steps by a single
/// element. That axis may be either: a row-major operand is passed as its
/// transpose. `get_lda()` returns a plausible-looking number for ANY rank-2
/// view, so reading it without this check hands BLAS interleaved memory to read
/// as dense and yields a numerically unrelated product rather than an error.
///
/// A rank-reducing view is how a caller gets one. Under the column-major
/// default axis 0 is the FASTEST, so `parent[i, :, :, :]` fixes the one axis
/// that was carrying the unit stride and what is left has none: for
/// `J[no, nv, nv, nv]` the slice steps by `no`, and its `reshape_view` to
/// `(nv*nv, nv)` is a legitimate strided view that is simply not a BLAS matrix.
/// @ref derive_gemm_hint asks the same question of a captured contraction and
/// leaves such an operand to the generic algorithm, which is why the unbatched
/// spelling has always been right; these entry points have no other algorithm
/// to fall back on.
///
/// @param who   The entry point's name, as its other messages spell it.
/// @param i     Batch-member index, zero-based.
/// @param role  Which operand of the member, "A", "B" or "C".
template <typename TensorType>
MatrixAddress require_blas_addressable(TensorType const &t, char const *who, size_t i, char const *role) {
    auto const address = matrix_address(t.impl());
    if (!address) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "{}: member {} operand {} is {}x{} with strides ({}, {}), which the batched BLAS path cannot address; it takes one "
            "pointer and one leading dimension per operand, so one axis must step by one element and the other by at least that "
            "axis's extent. A view that drops a leading axis (`parent[i, :, :]` over the column-major default) leaves exactly "
            "this shape. Copy the operand into a contiguous tensor, or use linear_algebra::gemm, which reads strides directly.",
            who, i, role, t.dim(0), t.dim(1), t.impl().stride(0), t.impl().stride(1));
    }
    return *address;
}

/// Refuse a @p rows x @p cols block at @p offset that does not fit the @p span -element base it is a block of.
///
/// The executor only ever sees a raw pointer, where an offset past the end is silent corruption
/// rather than a diagnosable error. The base's storage order says which axis has to fit inside its
/// leading dimension: a block's rows in a column-major base, its columns in a row-major one.
inline void require_block_fits(char const *who, size_t i, MatrixAddress base, size_t span, size_t offset, size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) {
        return;
    }
    bool const   row_major = base.layout == MatrixLayout::Row;
    size_t const minor     = row_major ? cols : rows;
    size_t const major     = row_major ? rows : cols;
    size_t const lead      = static_cast<size_t>(base.lead);
    if (minor > lead) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: block {} has {} {} but its base's leading dimension is {}; it would overlap the base's next {}", who,
                                i, minor, row_major ? "columns" : "rows", lead, row_major ? "row" : "column");
    }
    size_t const last = offset + (major - 1) * lead + minor;
    if (last > span) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "{}: block {} at offset {} spans {} elements of a {}-element base", who, i, offset,
                                last - offset, span);
    }
}

/// The uniform-batch check both batched forms make, so both phrase it alike.
///
/// gemm_batch takes ONE lda/ldb/ldc and one m/n/k for the whole batch, so a
/// member that differs is not expressible. Caught at the call, where the caller
/// can see which member and why, rather than as corruption at execute time.
inline auto batched_gemm_requirer(char const *who) {
    return [who](bool ok, size_t i, char const *what) {
        if (!ok) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "{}: member {} disagrees on {}; every member must share m/n/k, storage orders and leading dimensions "
                                    "because gemm_batch takes them once for the whole batch",
                                    who, i, what);
        }
    };
}

/// The two checks a uniform batch makes of one operand's layout.
template <typename Require>
void require_same_address(Require const &require, MatrixAddress got, MatrixAddress want, size_t i, char const *order, char const *lead) {
    require(got.layout == want.layout, i, order);
    require(got.lead == want.lead, i, lead);
}

} // namespace detail

/// @brief Emit one `blas::gemm_batch` over a batch of independent GEMMs:
/// ``C_i = alpha * op(A_i) op(B_i) + beta * C_i`` for every i.
///
/// The GEMMBatching pass already fuses independent 2D einsums into a single
/// BatchedGemm node, so the fused form was reachable without this. What it was
/// not reachable *cheaply*: the caller had to emit one node per GEMM and let
/// the pass collapse them, and capture costs on the order of tens of
/// microseconds a node. A DLPNO-MP2 residual emitted 8112 nodes for the passes
/// to fuse into 33, spending more time building the graph than replaying it.
/// This lets a caller who already knows the batch say so directly.
///
/// Every member must share m, n, k, the transpose flags, the element type and
/// the leading dimensions, which is what `gemm_batch` takes as scalars. The
/// prefactors are shared too, so a per-member prefactor has to be folded into
/// the operands beforehand. Mismatches throw here rather than at execute time.
///
/// Outside capture this executes immediately, so the same call works eagerly.
///
/// @param alpha   Prefactor on op(A_i) op(B_i), shared by the batch.
/// @param a_list  Left operands. Must all be rank 2 with identical dims.
/// @param b_list  Right operands, same length as @p a_list.
/// @param beta    Prefactor on C_i. Non-zero means every C_i is read as well as
///                written, which the node records as a dependency.
/// @param c_list  Destinations, same length as @p a_list. Must be distinct
///                tensors: `gemm_batch` gives no ordering between members, so
///                two members sharing a destination race.
/// @param trans_a Transpose each A_i.
/// @param trans_b Transpose each B_i.
template <CoreBasicTensorConcept AType, CoreBasicTensorConcept BType, CoreBasicTensorConcept CType>
    requires(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
// All 8 owning/view combinations of (A, B, C) per dtype. Unlike outer_sum,
// where a homogeneous list is the natural shape, a batched GEMM routinely
// mixes them: scratch destinations are owning tensors while the operands are
// slices of a larger store. Each LIST is still homogeneous, since one template
// parameter covers it.
//
// float
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
//
// double
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
//
// std::complex<float>
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
//
// std::complex<double>
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void batched_gemm(double alpha, std::vector<AType const *> a_list, std::vector<BType const *> b_list, double beta,
                  std::vector<CType *> c_list, bool trans_a = false, bool trans_b = false) {
    using T = typename AType::ValueType;

    size_t const count = a_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm: batch is empty");
    }
    if (b_list.size() != count || c_list.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm: A, B and C lists must be the same length; got {}, {}, {}", count,
                                b_list.size(), c_list.size());
    }
    std::vector<detail::MatrixAddress> a_at(count), b_at(count), c_at(count);
    for (size_t i = 0; i < count; ++i) {
        if (a_list[i] == nullptr || b_list[i] == nullptr || c_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm: member {} has a null operand", i);
        }
        // tensor_rank, not rank(): statically-ranked tensors carry Rank as a
        // constant and have no rank() member.
        if (detail::tensor_rank(*a_list[i]) != 2 || detail::tensor_rank(*b_list[i]) != 2 || detail::tensor_rank(*c_list[i]) != 2) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::batched_gemm: member {} is not rank 2 (got {}, {}, {})", i,
                                    detail::tensor_rank(*a_list[i]), detail::tensor_rank(*b_list[i]), detail::tensor_rank(*c_list[i]));
        }
        a_at[i] = detail::require_blas_addressable(*a_list[i], "cg::batched_gemm", i, "A");
        b_at[i] = detail::require_blas_addressable(*b_list[i], "cg::batched_gemm", i, "B");
        c_at[i] = detail::require_blas_addressable(*c_list[i], "cg::batched_gemm", i, "C");
    }

    auto const d = detail::make_batched_descriptor<T>(trans_a, trans_b, alpha, beta, count, *a_list[0], static_cast<int>(c_list[0]->dim(0)),
                                                      static_cast<int>(c_list[0]->dim(1)), a_at[0].lead, b_at[0].lead, c_at[0].lead);

    auto const require = detail::batched_gemm_requirer("cg::batched_gemm");
    for (size_t i = 1; i < count; ++i) {
        require(static_cast<int>(c_list[i]->dim(0)) == d.m, i, "m");
        require(static_cast<int>(c_list[i]->dim(1)) == d.n, i, "n");
        require(static_cast<int>(trans_a ? a_list[i]->dim(0) : a_list[i]->dim(1)) == d.k, i, "k");
        detail::require_same_address(require, a_at[i], a_at[0], i, "the storage order of A", "lda");
        detail::require_same_address(require, b_at[i], b_at[0], i, "the storage order of B", "ldb");
        detail::require_same_address(require, c_at[i], c_at[0], i, "the storage order of C", "ldc");
    }
    // The contraction dimension has to agree between A and B as well.
    for (size_t i = 0; i < count; ++i) {
        require(static_cast<int>(trans_b ? b_list[i]->dim(1) : b_list[i]->dim(0)) == d.k, i, "the link dimension shared with A");
        require(static_cast<int>(trans_b ? b_list[i]->dim(0) : b_list[i]->dim(1)) == d.n, i, "n against B");
        require(static_cast<int>(trans_a ? a_list[i]->dim(1) : a_list[i]->dim(0)) == d.m, i, "m against A");
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::batched_gemm", a_list, b_list, c_list)) {
        std::vector<detail::MatrixRef<T const>> a_vs(count), b_vs(count);
        std::vector<detail::MatrixRef<T>>       c_vs(count);
        for (size_t i = 0; i < count; ++i) {
            a_vs[i] = detail::matrix_ref(std::as_const(*a_list[i]).impl());
            b_vs[i] = detail::matrix_ref(std::as_const(*b_list[i]).impl());
            c_vs[i] = detail::matrix_ref(c_list[i]->impl());
        }
        detail::eager_batched_gemm<T>(d, a_vs, b_vs, c_vs);
        return;
    }
    auto [a_refs, b_refs, c_refs] = detail::slot_lists(ctx, count, {}, a_list, b_list, c_list);
    detail::capture_batched_gemm(ctx, d, beta != 0.0, a_refs, b_refs, c_refs);
}

// ─────────────────────────────────────────────────────────────────────────────
// batched_gemm_blocked: a batch whose C operands are blocks of ONE tensor
// ─────────────────────────────────────────────────────────────────────────────

/// @ref batched_gemm where the destinations are uniform-shaped blocks of a
/// single tensor, described by their offsets rather than enumerated as views.
///
/// The list form needs one tensor object per member, and building those is not
/// free: a caller whose destinations are column ranges of one store has to
/// materialize a view apiece, which in a local-correlation method is tens of
/// thousands of them. On the DLPNO port's overlap build that is 32948 view
/// constructions on the Python side and 32948 more slot registrations here,
/// together about half the phase, and none of it is arithmetic.
///
/// @p c_offsets gives each block's first element as an offset into @p c_base,
/// in elements. Every block is @p c_rows by @p c_cols and inherits the base's
/// leading dimension, which is what makes them expressible this way: a column
/// range of a column-major tensor has the parent's ``lda``.
///
/// A and B stay lists, because the callers that want this have destinations
/// that repeat one tensor and sources that do not. Passing a list of existing
/// tensors is cheap; it is *constructing* the views that is not.
///
/// One further difference from the list form, and it is a correctness one: the
/// node declares a single output, @p c_base itself, so a later read of the whole
/// base is ordered against this write. The list form declares the views, and
/// the graph does not know a view write touches its parent, so that ordering
/// has to be forced with a graph boundary.
template <TensorConcept AType, TensorConcept BType, TensorConcept CType>
    requires(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("batched_gemm_blocked", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
void batched_gemm_blocked(double alpha, std::vector<AType const *> a_list, std::vector<BType const *> b_list, double beta, CType *c_base,
                          std::vector<size_t> const &c_offsets, size_t c_rows, size_t c_cols, bool trans_a = false, bool trans_b = false) {
    using T = typename AType::ValueType;

    size_t const count = a_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm_blocked: batch is empty");
    }
    if (b_list.size() != count || c_offsets.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::batched_gemm_blocked: A, B and the offset list must be the same length; got {}, {}, {}", count,
                                b_list.size(), c_offsets.size());
    }
    if (c_base == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm_blocked: c_base is null");
    }
    if (detail::tensor_rank(*c_base) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::batched_gemm_blocked: c_base is not rank 2 (got {})", detail::tensor_rank(*c_base));
    }
    auto const c_at = detail::require_blas_addressable(*c_base, "cg::batched_gemm_blocked", 0, "c_base");
    if (c_rows == 0 || c_cols == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm_blocked: block shape is {}x{}; neither may be zero", c_rows,
                                c_cols);
    }

    std::vector<detail::MatrixAddress> a_at(count), b_at(count);
    for (size_t i = 0; i < count; ++i) {
        detail::require_block_fits("cg::batched_gemm_blocked", i, c_at, c_base->size(), c_offsets[i], c_rows, c_cols);
        if (a_list[i] == nullptr || b_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::batched_gemm_blocked: member {} has a null operand", i);
        }
        if (detail::tensor_rank(*a_list[i]) != 2 || detail::tensor_rank(*b_list[i]) != 2) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::batched_gemm_blocked: member {} is not rank 2 (got {}, {})", i,
                                    detail::tensor_rank(*a_list[i]), detail::tensor_rank(*b_list[i]));
        }
        a_at[i] = detail::require_blas_addressable(*a_list[i], "cg::batched_gemm_blocked", i, "A");
        b_at[i] = detail::require_blas_addressable(*b_list[i], "cg::batched_gemm_blocked", i, "B");
    }

    auto const d = detail::make_batched_descriptor<T>(trans_a, trans_b, alpha, beta, count, *a_list[0], static_cast<int>(c_rows),
                                                      static_cast<int>(c_cols), a_at[0].lead, b_at[0].lead, c_at.lead);

    auto const require = detail::batched_gemm_requirer("cg::batched_gemm_blocked");
    for (size_t i = 0; i < count; ++i) {
        require(static_cast<int>(trans_a ? a_list[i]->dim(1) : a_list[i]->dim(0)) == d.m, i, "m against A");
        require(static_cast<int>(trans_a ? a_list[i]->dim(0) : a_list[i]->dim(1)) == d.k, i, "k");
        require(static_cast<int>(trans_b ? b_list[i]->dim(1) : b_list[i]->dim(0)) == d.k, i, "the link dimension shared with A");
        require(static_cast<int>(trans_b ? b_list[i]->dim(0) : b_list[i]->dim(1)) == d.n, i, "n against B");
        detail::require_same_address(require, a_at[i], a_at[0], i, "the storage order of A", "lda");
        detail::require_same_address(require, b_at[i], b_at[0], i, "the storage order of B", "ldb");
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::batched_gemm_blocked", a_list, b_list, c_base)) {
        std::vector<detail::MatrixRef<T const>> a_vs(count), b_vs(count);
        std::vector<detail::MatrixRef<T>>       c_vs(count);
        for (size_t i = 0; i < count; ++i) {
            a_vs[i] = detail::matrix_ref(std::as_const(*a_list[i]).impl());
            b_vs[i] = detail::matrix_ref(std::as_const(*b_list[i]).impl());
            c_vs[i] = detail::matrix_ref(c_base->impl(), static_cast<std::ptrdiff_t>(c_offsets[i]));
        }
        detail::eager_batched_gemm<T>(d, a_vs, b_vs, c_vs);
        return;
    }
    // One slot for the whole destination, against one per member in the list
    // form. That is the point of this overload.
    auto const c_ref      = ctx.get_slot(*c_base);
    auto [a_refs, b_refs] = detail::slot_lists(ctx, count, {}, a_list, b_list);
    detail::capture_batched_gemm_blocked(ctx, d, beta != 0.0, a_refs, b_refs, c_ref, c_offsets);
}

// ─────────────────────────────────────────────────────────────────────────────
// grouped_batched_gemm: independent GEMMs of DIFFERING shape as ONE node
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// What makes two members of a grouped batch belong to the same uniform group.
struct GemmShapeKey {
    int           m, n, k;
    MatrixAddress a, b, c;

    auto operator<=>(GemmShapeKey const &) const = default;
};

/// Sort @p keys into shape groups and build the descriptor over them, returning
/// it with the flattened member order its group offsets index.
///
/// Groups appear first-appearance first and members of one group keep their
/// relative order, which is what makes a single-shape call identical to
/// @ref batched_gemm rather than merely equivalent to it.
///
/// @ref grouped_batched_gemm and @ref grouped_batched_gemm_blocked differ in
/// where a member's destination lives, not in how the batch is grouped, so the
/// grouping lives here and @p label_suffix is the whole of what they disagree
/// about.
template <typename T>
std::pair<GroupedBatchedGemmDescriptor, std::vector<size_t>>
group_gemm_shapes(std::vector<GemmShapeKey> const &keys, bool trans_a, bool trans_b, double alpha, double beta, char const *label_suffix) {
    size_t const                     count = keys.size();
    std::map<GemmShapeKey, size_t>   index_of;
    std::vector<GemmShapeKey>        order;
    std::vector<std::vector<size_t>> members;
    for (size_t i = 0; i < count; ++i) {
        auto const [it, inserted] = index_of.try_emplace(keys[i], order.size());
        if (inserted) {
            order.push_back(keys[i]);
            members.emplace_back();
        }
        members[it->second].push_back(i);
    }

    GroupedBatchedGemmDescriptor d;
    d.total  = static_cast<int>(count);
    d.scalar = blas_scalar_of<T>();
    d.groups.reserve(order.size());
    d.labels.reserve(order.size());

    int first = 0;
    for (size_t g = 0; g < order.size(); ++g) {
        auto const &key = order[g];
        d.groups.push_back(GemmGroup{.m       = key.m,
                                     .n       = key.n,
                                     .k       = key.k,
                                     .lda     = key.a.lead,
                                     .ldb     = key.b.lead,
                                     .ldc     = key.c.lead,
                                     .trans_a = static_cast<char>(trans_a ? 'T' : 'N'),
                                     .trans_b = static_cast<char>(trans_b ? 'T' : 'N'),
                                     .alpha   = std::complex<double>{alpha, 0.0},
                                     .beta    = std::complex<double>{beta, 0.0},
                                     .count   = static_cast<int>(members[g].size()),
                                     .first   = first});
        d.labels.push_back(fmt::format("gemm {}x{}x{} trans={}{} x{}{}", key.m, key.k, key.n, trans_a ? 'T' : 'N', trans_b ? 'T' : 'N',
                                       members[g].size(), label_suffix));
        first += static_cast<int>(members[g].size());
    }

    // The flattened member order the descriptor's offsets index.
    std::vector<size_t> flat;
    flat.reserve(count);
    for (auto const &m : members) {
        flat.insert(flat.end(), m.begin(), m.end());
    }
    return {std::move(d), std::move(flat)};
}

/// Reject a run in which two members would write the same destination tensor.
///
/// These forms thread over their members, so a shared destination is a data
/// race with no ordering to fall back on - the contract
/// @ref grouped_batched_gemm states, for the same reason. Like that check this
/// compares the operand handles, so two DISTINCT views of one buffer pass it;
/// splitting a tensor across members is the caller's promise either way.
template <typename CType>
void require_distinct_destinations(std::vector<CType *> const &c_list, char const *who) {
    std::vector<CType const *> seen(c_list.begin(), c_list.end());
    std::sort(seen.begin(), seen.end());
    if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: two members share a destination tensor. Members run concurrently, so they would "
                                "race; split them into separate calls",
                                who);
    }
}

} // namespace detail

/// @brief Emit one `blas::gemm_batch_grouped` over independent GEMMs whose
/// shapes need NOT agree: ``C_i = alpha * op(A_i) op(B_i) + beta * C_i``.
///
/// The same signature as @ref batched_gemm, minus its central restriction.
/// Members are sorted into shape groups here, at capture, and the whole set
/// then runs under ONE OpenMP region instead of one per shape.
///
/// That is the entire point, and it is not a small one. Entering a region costs
/// tens of microseconds on a wide team, which is comparable to a GEMM of the
/// size local-correlation methods produce. Measured on a DLPNO-MP2 iteration
/// whose batched GEMMs want 16 ms of arithmetic, issuing them as 754 uniform
/// calls took 45 ms and issuing them as one grouped call took 16.7. The same
/// batch also stopped caring how finely it was split: the effective rate held
/// flat at ~230 GFLOPS across 120, 448 and 754 shape classes, where the looped
/// form fell 146 to 80.
///
/// Grouping is by m, n, k and each operand's storage order and leading
/// dimension, so row- and column-major members can share a call; the prefactors and transpose flags
/// are shared by the whole call, as they are for @ref batched_gemm. Groups are
/// numbered in order of first appearance and members keep their relative order
/// inside a group, but members of DIFFERENT shapes are reordered against each
/// other. That is within contract for the same reason the uniform form gives no
/// ordering between members: they must be independent.
///
/// Outside capture this executes immediately, so the same call works eagerly.
///
/// @param alpha   Prefactor on op(A_i) op(B_i), shared by the whole call.
/// @param a_list  Left operands, all rank 2. Shapes may differ between members.
/// @param b_list  Right operands, same length as @p a_list.
/// @param beta    Prefactor on C_i. Non-zero means every C_i is read as well as
///                written, which the node records as a dependency.
/// @param c_list  Destinations, same length as @p a_list. Must be distinct
///                tensors: the call gives no ordering between members, so two
///                members sharing a destination race.
/// @param trans_a Transpose each A_i.
/// @param trans_b Transpose each B_i.
template <CoreBasicTensorConcept AType, CoreBasicTensorConcept BType, CoreBasicTensorConcept CType>
    requires(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
// The same 8 owning/view combinations per dtype that batched_gemm carries, and
// for the same reason: scratch destinations are owning tensors while operands
// are slices of a larger store.
//
// float
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
//
// double
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
//
// std::complex<float>
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
//
// std::complex<double>
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_batched_gemm", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void grouped_batched_gemm(double alpha, std::vector<AType const *> a_list, std::vector<BType const *> b_list, double beta,
                          std::vector<CType *> c_list, bool trans_a = false, bool trans_b = false) {
    using T = typename AType::ValueType;

    size_t const count = a_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_batched_gemm: batch is empty");
    }
    if (b_list.size() != count || c_list.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_batched_gemm: A, B and C lists must be the same length; got {}, {}, {}",
                                count, b_list.size(), c_list.size());
    }

    // Per member: check it is a well-formed GEMM on its own terms, then read
    // its shape key. Unlike the uniform form there is nothing to compare
    // against across members, so every consistency check is internal to one.
    std::vector<detail::GemmShapeKey> keys(count);
    for (size_t i = 0; i < count; ++i) {
        if (a_list[i] == nullptr || b_list[i] == nullptr || c_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_batched_gemm: member {} has a null operand", i);
        }
        // tensor_rank, not rank(): statically-ranked tensors carry Rank as a
        // constant and have no rank() member.
        if (detail::tensor_rank(*a_list[i]) != 2 || detail::tensor_rank(*b_list[i]) != 2 || detail::tensor_rank(*c_list[i]) != 2) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_batched_gemm: member {} is not rank 2 (got {}, {}, {})", i,
                                    detail::tensor_rank(*a_list[i]), detail::tensor_rank(*b_list[i]), detail::tensor_rank(*c_list[i]));
        }
        auto const a_at = detail::require_blas_addressable(*a_list[i], "cg::grouped_batched_gemm", i, "A");
        auto const b_at = detail::require_blas_addressable(*b_list[i], "cg::grouped_batched_gemm", i, "B");
        auto const c_at = detail::require_blas_addressable(*c_list[i], "cg::grouped_batched_gemm", i, "C");

        auto const m = static_cast<int>(c_list[i]->dim(0));
        auto const n = static_cast<int>(c_list[i]->dim(1));
        auto const k = static_cast<int>(trans_a ? a_list[i]->dim(0) : a_list[i]->dim(1));

        auto const require = [&](bool ok, char const *what) {
            if (!ok) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_batched_gemm: member {} disagrees with itself on {}", i, what);
            }
        };
        require(static_cast<int>(trans_a ? a_list[i]->dim(1) : a_list[i]->dim(0)) == m, "m between A and C");
        require(static_cast<int>(trans_b ? b_list[i]->dim(1) : b_list[i]->dim(0)) == k, "the link dimension between A and B");
        require(static_cast<int>(trans_b ? b_list[i]->dim(0) : b_list[i]->dim(1)) == n, "n between B and C");

        keys[i] = {.m = m, .n = n, .k = k, .a = a_at, .b = b_at, .c = c_at};
    }

    auto [d, flat] = detail::group_gemm_shapes<T>(keys, trans_a, trans_b, alpha, beta, "");

    // Two members sharing a destination race, because the call gives no
    // ordering between them. @ref batched_gemm carries the same contract and
    // leaves it to the caller, but merging separate calls is exactly how two
    // accumulations into one C arise, so check here.
    detail::require_distinct_destinations(c_list, "cg::grouped_batched_gemm");

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_batched_gemm", a_list, b_list, c_list)) {
        std::vector<detail::MatrixRef<T const>> a_vs(count), b_vs(count);
        std::vector<detail::MatrixRef<T>>       c_vs(count);
        for (size_t i = 0; i < count; ++i) {
            a_vs[i] = detail::matrix_ref(std::as_const(*a_list[flat[i]]).impl());
            b_vs[i] = detail::matrix_ref(std::as_const(*b_list[flat[i]]).impl());
            c_vs[i] = detail::matrix_ref(c_list[flat[i]]->impl());
        }
        detail::eager_grouped_batched_gemm<T>(d, a_vs, b_vs, c_vs);
        return;
    }
    // In the FLATTENED order, so a group's offset indexes the extractors and the
    // node lists alike.
    auto [a_refs, b_refs, c_refs] = detail::slot_lists(ctx, count, flat, a_list, b_list, c_list);
    detail::capture_grouped_batched_gemm(ctx, std::move(d), beta != 0.0, trans_a, trans_b, a_refs, b_refs, c_refs, {});
}

/// @ref grouped_batched_gemm where the destinations are blocks of existing
/// tensors, described by a base and an offset rather than enumerated as views.
///
/// The blocked form of @ref batched_gemm exists because materializing one view
/// per destination is tens of thousands of pybind round trips in a local
/// correlation method. The grouped form exists because one OpenMP region per
/// shape class costs more than the arithmetic. A caller whose destinations are
/// blocks AND whose shapes differ between classes needs both, and the DLPNO
/// overlap build is exactly that caller: one destination tensor per shape
/// class, every coupling a column range of its class's tensor.
///
/// So @p c_bases is parallel to the members, not to the groups. Repeating a
/// base pointer across a class's members is a pointer copy; it is constructing
/// the views that is expensive, and none are constructed. Each block's shape is
/// derived from its own A and B rather than passed, and its leading dimension
/// from its base, which is what makes a column range expressible this way.
///
/// The node declares each DISTINCT base as an output, so a later read of a
/// whole base is ordered against this write. The list form declares the views,
/// and the graph does not know a view write touches its parent.
///
/// @param alpha     Prefactor on op(A_i) op(B_i), shared by the whole call.
/// @param a_list    Left operands, all rank 2. Shapes may differ between members.
/// @param b_list    Right operands, same length as @p a_list.
/// @param beta      Prefactor on C_i. Non-zero means every block is read as well
///                  as written, which the node records as a dependency.
/// @param c_bases   Per member, the tensor its block lives in.
/// @param c_offsets Per member, the block's first element as an offset into its
///                  base, in elements.
/// @param trans_a   Transpose each A_i.
/// @param trans_b   Transpose each B_i.
template <TensorConcept AType, TensorConcept BType, TensorConcept CType>
    requires(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
// clang-format on
void grouped_batched_gemm_blocked(double alpha, std::vector<AType const *> a_list, std::vector<BType const *> b_list, double beta,
                                  std::vector<CType *> const &c_bases, std::vector<size_t> const &c_offsets, bool trans_a = false,
                                  bool trans_b = false) {
    using T = typename AType::ValueType;

    size_t const count = a_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_batched_gemm_blocked: batch is empty");
    }
    if (b_list.size() != count || c_bases.size() != count || c_offsets.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::grouped_batched_gemm_blocked: A, B, the base list and the offset list must be the same length; got "
                                "{}, {}, {}, {}",
                                count, b_list.size(), c_bases.size(), c_offsets.size());
    }

    std::vector<detail::GemmShapeKey> keys(count);
    for (size_t i = 0; i < count; ++i) {
        if (a_list[i] == nullptr || b_list[i] == nullptr || c_bases[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_batched_gemm_blocked: member {} has a null operand", i);
        }
        if (detail::tensor_rank(*a_list[i]) != 2 || detail::tensor_rank(*b_list[i]) != 2 || detail::tensor_rank(*c_bases[i]) != 2) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_batched_gemm_blocked: member {} is not rank 2 (got {}, {}, {})", i,
                                    detail::tensor_rank(*a_list[i]), detail::tensor_rank(*b_list[i]), detail::tensor_rank(*c_bases[i]));
        }
        auto const a_at = detail::require_blas_addressable(*a_list[i], "cg::grouped_batched_gemm_blocked", i, "A");
        auto const b_at = detail::require_blas_addressable(*b_list[i], "cg::grouped_batched_gemm_blocked", i, "B");
        auto const c_at = detail::require_blas_addressable(*c_bases[i], "cg::grouped_batched_gemm_blocked", i, "the destination base");

        auto const m = static_cast<size_t>(trans_a ? a_list[i]->dim(1) : a_list[i]->dim(0));
        auto const n = static_cast<size_t>(trans_b ? b_list[i]->dim(0) : b_list[i]->dim(1));
        auto const k = static_cast<size_t>(trans_a ? a_list[i]->dim(0) : a_list[i]->dim(1));
        if (static_cast<size_t>(trans_b ? b_list[i]->dim(1) : b_list[i]->dim(0)) != k) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::grouped_batched_gemm_blocked: member {} disagrees with itself on the link dimension between A "
                                    "and B",
                                    i);
        }

        detail::require_block_fits("cg::grouped_batched_gemm_blocked", i, c_at, c_bases[i]->size(), c_offsets[i], m, n);

        keys[i] = {.m = static_cast<int>(m), .n = static_cast<int>(n), .k = static_cast<int>(k), .a = a_at, .b = b_at, .c = c_at};
    }

    // Two blocks of one base that overlap race, the same hazard the list form
    // rejects by comparing destination tensors. Checked exactly for the
    // aligned case - an offset that is a whole number of the base's columns, or
    // of its rows when it is row-major, which is what a column range of a
    // column-major tensor and a row range of a row-major one are - and skipped
    // otherwise rather than approximated, because an interval test over a
    // strided block over-reports and would reject legitimate interleaving.
    {
        std::map<CType const *, std::vector<std::pair<size_t, size_t>>> lines;
        bool                                                            aligned = true;
        for (size_t i = 0; i < count && aligned; ++i) {
            size_t const ldc = static_cast<size_t>(keys[i].c.lead);
            if (c_offsets[i] % ldc != 0) {
                aligned = false;
                break;
            }
            size_t const first     = c_offsets[i] / ldc;
            bool const   row_major = keys[i].c.layout == MatrixLayout::Row;
            lines[c_bases[i]].emplace_back(first, first + static_cast<size_t>(row_major ? keys[i].m : keys[i].n));
        }
        if (aligned) {
            for (auto &[base, spans] : lines) {
                auto const        base_at = detail::matrix_address(base->impl());
                char const *const what    = base_at && base_at->layout == MatrixLayout::Row ? "rows" : "columns";
                std::sort(spans.begin(), spans.end());
                for (size_t i = 1; i < spans.size(); ++i) {
                    if (spans[i].first < spans[i - 1].second) {
                        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                                "cg::grouped_batched_gemm_blocked: two blocks of one base overlap ({} [{}, {}) and "
                                                "[{}, {})). The batch gives no ordering between members, so they would race",
                                                what, spans[i - 1].first, spans[i - 1].second, spans[i].first, spans[i].second);
                    }
                }
            }
        }
    }

    auto [d, flat] = detail::group_gemm_shapes<T>(keys, trans_a, trans_b, alpha, beta, " into blocks");
    d.blocked      = true;

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_batched_gemm_blocked", a_list, b_list, c_bases)) {
        std::vector<detail::MatrixRef<T const>> a_vs(count), b_vs(count);
        std::vector<detail::MatrixRef<T>>       c_vs(count);
        for (size_t i = 0; i < count; ++i) {
            size_t const s = flat[i];
            a_vs[i]        = detail::matrix_ref(std::as_const(*a_list[s]).impl());
            b_vs[i]        = detail::matrix_ref(std::as_const(*b_list[s]).impl());
            c_vs[i]        = detail::matrix_ref(c_bases[s]->impl(), static_cast<std::ptrdiff_t>(c_offsets[s]));
        }
        detail::eager_grouped_batched_gemm<T>(d, a_vs, b_vs, c_vs);
        return;
    }

    // One slot per DISTINCT base, registered first, against one per member in the list form.
    std::map<CType *, detail::SlotRef> base_slots;
    std::vector<detail::SlotRef>       bases;
    for (size_t i = 0; i < count; ++i) {
        size_t const s = flat[i];
        if (!base_slots.contains(c_bases[s])) {
            auto const entry = ctx.get_slot(*c_bases[s]);
            base_slots.emplace(c_bases[s], entry);
            bases.push_back(entry);
        }
    }
    std::vector<detail::SlotRef> a_refs, b_refs, c_refs;
    std::vector<std::size_t>     member_offsets;
    a_refs.reserve(count);
    b_refs.reserve(count);
    c_refs.reserve(count);
    member_offsets.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        size_t const s = flat[i];
        a_refs.push_back(ctx.get_slot(*a_list[s]));
        b_refs.push_back(ctx.get_slot(*b_list[s]));
        c_refs.push_back(base_slots.at(c_bases[s]));
        member_offsets.push_back(c_offsets[s]);
    }
    detail::capture_grouped_batched_gemm(ctx, std::move(d), beta != 0.0, trans_a, trans_b, a_refs, b_refs, c_refs, bases, member_offsets);
}

// ─────────────────────────────────────────────────────────────────────────────
// grouped_dot / grouped_axpby: a run of scalar-sized operations as ONE node
// ─────────────────────────────────────────────────────────────────────────────

/// @brief One node holding many independent dot products:
/// ``results[i]->data()[0] = sum(A_i * B_i)`` for every entry.
///
/// The entries run SEQUENTIALLY inside the node, in the order they were passed,
/// each through the same `linear_algebra::dot` a single @ref dot_python call
/// makes. That is the point of the operation and not an implementation detail:
/// this exists for workloads whose gate is bit-identity, so the result has to be
/// the same bits as the loop of single calls it replaces, entry by entry. A
/// parallel-within-node form would reduce in a different order on nothing but
/// its own schedule, and it would have nothing to gain - a dot into a scalar has
/// no arithmetic to spread. What is saved is the per-node dispatch, which at the
/// block sizes local-correlation methods produce is the whole cost: a DLPNO-CCSD
/// iteration reached ~1,700 of these, one node each.
///
/// Each entry's own reduction runs at VENDOR WIDTH ONE, under
/// @ref blas::SerialVendorScope, and that is part of the contract rather than a
/// tuning choice. A threaded dot sums per-thread partials, so its last bits are
/// a function of how many threads the caller happened to present - and this node
/// is reached at whatever width its context has: eagerly from the main thread,
/// from an executor worker, from inside a node-scoped width. Pinning the width
/// makes every entry a function of its operands alone, so the same inputs give
/// the same bits whatever is running around them. The entries may be dispatched
/// from anywhere; it is each entry's INTERNAL reduction that is fixed, and the
/// entries themselves are already ordered by the caller's list.
///
/// Because the entries are sequential, repeating a destination is well defined
/// and means what the loop means - the last entry writing it wins. Unlike
/// @ref grouped_batched_gemm there is therefore nothing to reject.
///
/// Outside capture this executes immediately, so the same call works eagerly.
///
/// @param results One length-1-or-larger destination per entry; only element 0
///                is written, matching the single form.
/// @param a_list,b_list The operands, same length as @p results. Each entry's A
///                and B must agree on rank and shape, as `dot` requires; the
///                entries need not agree with each other.
template <CoreBasicTensorConcept ResultType, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename BType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The same 8 owning/view combinations per dtype that the single `dot` carries,
// and for the same reason: a destination scalar is an owning tensor while the
// operands are slices of a larger store.
//
// float
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
//
// double
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
//
// std::complex<float>
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
//
// std::complex<double>
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_dot", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void grouped_dot(std::vector<ResultType *> results, std::vector<AType const *> a_list, std::vector<BType const *> b_list) {
    size_t const count = results.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_dot: the run is empty");
    }
    if (a_list.size() != count || b_list.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_dot: the result, A and B lists must be the same length; got {}, {}, {}",
                                count, a_list.size(), b_list.size());
    }

    // Every check is internal to one entry: there is nothing to compare across
    // entries, which is exactly what the grouped form buys.
    for (size_t i = 0; i < count; i++) {
        if (results[i] == nullptr || a_list[i] == nullptr || b_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_dot: entry {} has a null operand", i);
        }
        if (results[i]->size() < 1) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_dot: entry {}'s result tensor must have at least one element", i);
        }
        if (detail::tensor_rank(*a_list[i]) != detail::tensor_rank(*b_list[i])) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_dot: entry {}'s operands disagree on rank ({} and {})", i,
                                    detail::tensor_rank(*a_list[i]), detail::tensor_rank(*b_list[i]));
        }
        if (detail::tensor_dims(*a_list[i]) != detail::tensor_dims(*b_list[i])) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "cg::grouped_dot: entry {}'s operands disagree on shape", i);
        }
    }

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_dot", results, a_list, b_list)) {
        auto const r = detail::impls_of(results);
        auto const a = detail::impls_of(a_list);
        auto const b = detail::impls_of(b_list);
        detail::eager_grouped_dot<T>(r, a, b);
        return;
    }
    auto [a_refs, b_refs, r_refs] = detail::slot_lists(ctx, count, {}, a_list, b_list, results);
    detail::capture_grouped_dot<T>(ctx, r_refs, a_refs, b_refs);
}

/// @brief One node holding many independent AXPBYs:
/// ``Y_i = alphas[i] * X_i + betas[i] * Y_i`` for every entry.
///
/// The grouped counterpart of @ref axpby, and the accumulating half of the
/// pattern @ref grouped_dot reduces into: a local-correlation residual computes
/// a scalar per pair or per neighbour and then adds it, scaled, into one element
/// of a shared matrix; this makes that one node.
///
/// Entries run SEQUENTIALLY inside the node, in the order they were passed. That
/// is load-bearing twice over. It makes each entry the same bits the single call
/// would have written, and it makes REPEATED DESTINATIONS legal: a family whose
/// entries all accumulate into one element - a sum over a pair's neighbours, say
/// - keeps its term order, because the entries are applied in the order the
/// caller wrote them and no two run at once. So unlike
/// @ref grouped_batched_gemm, which rejects a shared destination because its
/// members may run concurrently, this operation accepts one and defines it.
///
/// The prefactors are per entry, which is the difference from @ref axpby that
/// makes merging worthwhile: the accumulations a residual wants to merge
/// disagree on their coefficients.
///
/// Outside capture this executes immediately, so the same call works eagerly.
///
/// @param alphas Per-entry prefactor on X_i.
/// @param x_list Sources, same length as @p alphas.
/// @param betas  Per-entry prefactor on Y_i. A non-zero entry means that Y_i is
///               read as well as written, which the node records as a dependency.
/// @param y_list Destinations, same length as @p alphas. May repeat.
template <CoreBasicTensorConcept XType, CoreBasicTensorConcept YType>
    requires SameUnderlying<XType, YType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The same 4 owning/view combinations per dtype that the single `axpby` carries.
//
// float
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<std::complex<float>>,                                        einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<std::complex<float>>,                                        einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_axpby", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void grouped_axpby(std::vector<double> alphas, std::vector<XType const *> x_list, std::vector<double> betas, std::vector<YType *> y_list) {
    using T = typename XType::ValueType;

    size_t const count = alphas.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_axpby: the run is empty");
    }
    if (x_list.size() != count || betas.size() != count || y_list.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::grouped_axpby: the alpha, X, beta and Y lists must be the same length; got {}, {}, {}, {}", count,
                                x_list.size(), betas.size(), y_list.size());
    }

    for (size_t i = 0; i < count; i++) {
        if (x_list[i] == nullptr || y_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_axpby: entry {} has a null operand", i);
        }
        if (detail::tensor_rank(*x_list[i]) != detail::tensor_rank(*y_list[i])) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_axpby: entry {}'s operands disagree on rank ({} and {})", i,
                                    detail::tensor_rank(*x_list[i]), detail::tensor_rank(*y_list[i]));
        }
        if (detail::tensor_dims(*x_list[i]) != detail::tensor_dims(*y_list[i])) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "cg::grouped_axpby: entry {}'s operands disagree on shape", i);
        }
    }

    std::vector<T> a_typed(count), b_typed(count);
    for (size_t i = 0; i < count; i++) {
        a_typed[i] = static_cast<T>(alphas[i]);
        b_typed[i] = static_cast<T>(betas[i]);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_axpby", x_list, y_list)) {
        auto const x = detail::impls_of(x_list);
        auto const y = detail::impls_of(y_list);
        detail::eager_grouped_axpby<T>(a_typed, x, b_typed, y);
        return;
    }
    auto [x_refs, y_refs] = detail::slot_lists(ctx, count, {}, x_list, y_list);
    detail::capture_grouped_axpby<T>(ctx, std::move(a_typed), std::move(b_typed), x_refs, y_refs);
}

// ─────────────────────────────────────────────────────────────────────────────
// grouped_permute / grouped_direct_product / grouped_direct_division:
// many independent ELEMENT-WISE members as ONE node
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// cg::grouped_permute on a spec already in index lists, for the reason @ref permute_parsed gives.
template <typename AType, typename CType>
void grouped_permute_parsed(ParsedPermuteSpec parsed, std::vector<CType *> c_list, std::vector<AType const *> a_list,
                            std::vector<double> c_pfs, std::vector<double> a_pfs) {
    using T = typename CType::ValueType;

    size_t const count = c_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_permute: the run is empty");
    }
    if (a_list.size() != count || c_pfs.size() != count || a_pfs.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::grouped_permute: the C, A, c_pf and a_pf lists must be the same length; got {}, {}, {}, {}", count,
                                a_list.size(), c_pfs.size(), a_pfs.size());
    }

    for (size_t i = 0; i < count; i++) {
        if (c_list[i] == nullptr || a_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_permute: member {} has a null operand", i);
        }
        if (detail::tensor_rank(*a_list[i]) != parsed.a_indices.size() || detail::tensor_rank(*c_list[i]) != parsed.c_indices.size()) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_permute: member {} has ranks ({}, {}) where the spec wants ({}, {})", i,
                                    detail::tensor_rank(*c_list[i]), detail::tensor_rank(*a_list[i]), parsed.c_indices.size(),
                                    parsed.a_indices.size());
        }
    }
    detail::require_distinct_destinations(c_list, "cg::grouped_permute");

    std::vector<T> c_typed(count), a_typed(count);
    for (size_t i = 0; i < count; i++) {
        c_typed[i] = static_cast<T>(c_pfs[i]);
        a_typed[i] = static_cast<T>(a_pfs[i]);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_permute", c_list, a_list)) {
        auto const c = detail::impls_of(c_list);
        auto const a = detail::impls_of(a_list);
        detail::eager_grouped_permute<T>(parsed, c_typed, c, a_typed, a);
        return;
    }
    auto [a_refs, c_refs] = detail::slot_lists(ctx, count, {}, a_list, c_list);
    detail::capture_grouped_permute<T>(ctx, std::move(parsed), std::move(c_typed), std::move(a_typed), a_refs, c_refs);
}

} // namespace detail

/// @brief One node holding many independent permutes:
/// ``C_i = c_pfs[i] * C_i + a_pfs[i] * permute(A_i)`` for every member, all of
/// them under one spec.
///
/// The grouped counterpart of @ref string_permute, for the shape a
/// local-correlation phase produces: one small reorder per pair or per triplet,
/// hundreds of them, every one a node of its own. The arithmetic is unchanged
/// and the dispatch is paid once.
///
/// **Members run CONCURRENTLY and that costs nothing in reproducibility.** A
/// permute is element-wise - every output element is one input element scaled
/// and added to what was there - so no member's result depends on how the run
/// was divided, and each member writes only its own destination. The last bit
/// of every member is therefore the last bit the single call would have
/// written, whatever the schedule. That is why this one threads where
/// @ref grouped_dot and @ref grouped_axpby do not: theirs is a REDUCTION whose
/// order a schedule would decide.
///
/// One spec for the whole run, because a batch drawn at one emission site has
/// one. Per-member prefactors, because that is the difference between members
/// worth merging: a term-by-term accumulation disagrees on its coefficients and
/// on whether it is the first term (``c_pf`` zero) or a later one.
///
/// Destinations must be distinct, for the concurrency above.
///
/// Outside capture this executes immediately, so the same call works eagerly.
///
/// @param spec   The permutation, e.g. ``"abc <- acb"``, shared by every member.
/// @param c_list Destinations, one per member. Must be distinct.
/// @param a_list Sources, same length as @p c_list.
/// @param c_pfs  Per-member prefactor on the destination. A non-zero entry
///               means the member reads C as well as writing it, which the node
///               records as a dependency.
/// @param a_pfs  Per-member prefactor on the source.
template <CoreBasicTensorConcept AType, CoreBasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename CType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The 4 owning/view combinations per dtype: a per-entity block is an owning
// store and a slice of a padded one is a view, and a run may mix them.
//
// float
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<std::complex<float>>,                                        einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<std::complex<float>>,                                        einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_permute", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void grouped_permute(std::string const &spec, std::vector<CType *> c_list, std::vector<AType const *> a_list, std::vector<double> c_pfs,
                     std::vector<double> a_pfs) {
    detail::grouped_permute_parsed(detail::parse_permute_or_throw(spec), std::move(c_list), std::move(a_list), std::move(c_pfs),
                                   std::move(a_pfs));
}

namespace detail {

/// The body @ref grouped_direct_product and @ref grouped_direct_division share:
/// a run of independent ``C_i = alpha_i * (A_i op B_i) + beta_i * C_i``
/// members, threaded, recorded as one node of @p kind.
///
/// @p kernel is the single-tensor entry point the member calls, which is what
/// makes a member's bits the bits the ungrouped emission wrote: the grouped
/// form adds a loop and nothing else.
template <typename T, typename AType, typename BType, typename CType>
void grouped_binary_elementwise(char const *who, OpKind kind, char const *label, std::vector<T> const &alphas,
                                std::vector<AType const *> const &a_list, std::vector<BType const *> const &b_list,
                                std::vector<T> const &betas, std::vector<CType *> const &c_list) {
    size_t const count = c_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: the run is empty", who);
    }
    if (alphas.size() != count || a_list.size() != count || b_list.size() != count || betas.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: the alpha, A, B, beta and C lists must be the same length; got {}, {}, {}, {}, {}", who, alphas.size(),
                                a_list.size(), b_list.size(), betas.size(), count);
    }

    for (size_t i = 0; i < count; i++) {
        if (a_list[i] == nullptr || b_list[i] == nullptr || c_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: member {} has a null operand", who, i);
        }
        if (tensor_rank(*a_list[i]) != tensor_rank(*b_list[i]) || tensor_rank(*a_list[i]) != tensor_rank(*c_list[i])) {
            EINSUMS_THROW_EXCEPTION(RankError, "{}: member {}'s operands disagree on rank ({}, {} and {})", who, i, tensor_rank(*a_list[i]),
                                    tensor_rank(*b_list[i]), tensor_rank(*c_list[i]));
        }
        if (tensor_dims(*a_list[i]) != tensor_dims(*b_list[i]) || tensor_dims(*a_list[i]) != tensor_dims(*c_list[i])) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "{}: member {}'s operands disagree on shape", who, i);
        }
    }
    require_distinct_destinations(c_list, who);

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, who, a_list, b_list, c_list)) {
        auto const a = detail::impls_of(a_list);
        auto const b = detail::impls_of(b_list);
        auto const c = detail::impls_of(c_list);
        eager_grouped_binary<T>(kind, alphas, a, b, betas, c);
        return;
    }
    auto [a_refs, b_refs, c_refs] = slot_lists(ctx, count, {}, a_list, b_list, c_list);
    capture_grouped_binary<T>(ctx, kind, label, alphas, betas, a_refs, b_refs, c_refs);
}

} // namespace detail

/// @brief One node holding many independent element-wise products:
/// ``C_i = alphas[i] * (A_i ⊙ B_i) + betas[i] * C_i`` for every member.
///
/// The grouped counterpart of @ref direct_product, and the shape a
/// local-correlation residual reaches it in: one Hadamard product per entity
/// against that entity's own denominator or weight block, hundreds of them.
///
/// Members run CONCURRENTLY, which an element-wise kernel can afford: no
/// member's result depends on how the run was divided, so every member writes
/// the bits the single call would have written whatever the schedule. Each
/// member calls the same @ref linear_algebra::direct_product a single
/// @ref direct_product node calls, so the grouped form adds a loop and nothing
/// else. Destinations must be distinct.
///
/// Outside capture this executes immediately, so the same call works eagerly.
template <typename T, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType, CoreBasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, T> && std::is_same_v<typename BType::ValueType, T> &&
             std::is_same_v<typename CType::ValueType, T>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The same 8 owning/view combinations per dtype the single form carries.
//
// float
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", double, einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("grouped_direct_product", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("grouped_direct_product", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_direct_product", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void grouped_direct_product(std::vector<T> alphas, std::vector<AType const *> a_list, std::vector<BType const *> b_list,
                            std::vector<T> betas, std::vector<CType *> c_list) {
    WAGGLE_ZONE("grouped_direct_product");
    detail::grouped_binary_elementwise<T, AType, BType, CType>("cg::grouped_direct_product", OpKind::GroupedDirectProduct, "direct_product",
                                                               alphas, a_list, b_list, betas, c_list);
}

/// @brief One node holding many independent element-wise quotients:
/// ``C_i = alphas[i] * (A_i ⊘ B_i) + betas[i] * C_i`` for every member.
///
/// The grouped counterpart of @ref direct_division, and the shape an amplitude
/// update reaches it in: one residual divided by its own denominator block per
/// entity. Everything @ref grouped_direct_product says about concurrency,
/// bit-identity and distinct destinations holds here unchanged.
///
/// Outside capture this executes immediately, so the same call works eagerly.
template <typename T, CoreBasicTensorConcept AType, CoreBasicTensorConcept BType, CoreBasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, T> && std::is_same_v<typename BType::ValueType, T> &&
             std::is_same_v<typename CType::ValueType, T>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The same 8 owning/view combinations per dtype the single form carries.
//
// float
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", float, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", double, einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("grouped_direct_division", std::complex<float>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", std::complex<float>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("grouped_direct_division", std::complex<double>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("grouped_direct_division", std::complex<double>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void grouped_direct_division(std::vector<T> alphas, std::vector<AType const *> a_list, std::vector<BType const *> b_list,
                             std::vector<T> betas, std::vector<CType *> c_list) {
    WAGGLE_ZONE("grouped_direct_division");
    detail::grouped_binary_elementwise<T, AType, BType, CType>("cg::grouped_direct_division", OpKind::GroupedDirectDivision,
                                                               "direct_division", alphas, a_list, b_list, betas, c_list);
}

// ─────────────────────────────────────────────────────────────────────────────
// grouped_sandwich: q-tiled dressed sandwich accumulations as ONE node
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Emit one node holding many independent dressed sandwich
/// accumulations: ``C_i += sum_q B_q S_i B_q^T`` with
/// ``B_q = A_i[q] - P_i^T M_i[q]``, the whole run under one OpenMP region.
///
/// The shape this exists for is the DLPNO-CCSD Eq. 76 residual term with its
/// Eq. 93 T1-dressing, which the naive emission spells as a copy of ``A_i``,
/// an in-place dressing, a half product ``W`` the size of ``A_i``, and a
/// second contraction reading both - EIGHT full streams of the largest
/// per-pair data in the iteration where one suffices. Here every member
/// streams ``A_i`` once and keeps everything else in cache. The q slices are
/// tiled into cache-resident blocks and accumulated in ascending order on one
/// thread, so results match the naive emission to roundoff, not bitwise.
///
/// Every member is independent and members are threaded over, each one's
/// arithmetic serial inside its thread, so replays are deterministic whatever
/// the schedule.
///
/// Operand shapes per member: ``A_i`` is ``(nq, na, na)``
/// with the auxiliary axis fastest, ``M_i`` is ``(nq, nk, na)``, ``P_i`` is
/// ``(nk, na)``, ``S_i`` is ``(na, na)``, and ``C_i`` is ``(na, na)``,
/// accumulated into (``beta = 1`` semantics, so the node reads its
/// destinations). ``P_i``, ``S_i`` and ``C_i`` may each be column- or row-major,
/// with the unit stride BLAS needs along one axis; ``A_i`` and ``M_i`` may be
/// arbitrary views. Destinations must be distinct.
///
/// Outside capture this executes immediately, so the same call works eagerly.
template <CoreBasicTensorConcept CType, CoreBasicTensorConcept AType, CoreBasicTensorConcept MType, CoreBasicTensorConcept PType,
          CoreBasicTensorConcept SType>
    requires(std::is_same_v<typename CType::ValueType, typename AType::ValueType> &&
             std::is_same_v<typename CType::ValueType, typename MType::ValueType> &&
             std::is_same_v<typename CType::ValueType, typename PType::ValueType> &&
             std::is_same_v<typename CType::ValueType, typename SType::ValueType> && std::is_floating_point_v<typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The combinations the DLPNO iteration actually emits (owning stores for the
// factors and accumulators, a view of the packed amplitudes for S), plus the
// all-owning and all-view forms for tests and for callers that stage
// differently. The mixed owning-C/owning-P with viewed A, M and S form is what
// a caller whose three-index factors are reshaped slabs rather than owning
// stores produces; only the double spelling exists because no float caller
// stages that way. Extend with more APIARY_INSTANTIATE_AS lines as needed.
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_sandwich", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
// clang-format on
void grouped_sandwich(std::vector<CType *> c_list, std::vector<AType const *> a_list, std::vector<MType const *> m_list,
                      std::vector<PType const *> p_list, std::vector<SType const *> s_list) {
    using T            = typename CType::ValueType;
    size_t const count = c_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_sandwich: the run is empty");
    }
    if (a_list.size() != count || m_list.size() != count || p_list.size() != count || s_list.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::grouped_sandwich: the C, A, M, P and S lists must be the same length; got {}, {}, {}, {}, {}", count,
                                a_list.size(), m_list.size(), p_list.size(), s_list.size());
    }

    for (size_t i = 0; i < count; i++) {
        if (c_list[i] == nullptr || a_list[i] == nullptr || m_list[i] == nullptr || p_list[i] == nullptr || s_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_sandwich: entry {} has a null operand", i);
        }
        auto const &ai = a_list[i]->impl();
        auto const &mi = m_list[i]->impl();
        auto const &pi = p_list[i]->impl();
        auto const &si = s_list[i]->impl();
        auto const &ci = c_list[i]->impl();
        if (ai.rank() != 3 || mi.rank() != 3 || pi.rank() != 2 || si.rank() != 2 || ci.rank() != 2) {
            EINSUMS_THROW_EXCEPTION(RankError,
                                    "cg::grouped_sandwich: entry {} wants ranks (A, M, P, S, C) = (3, 3, 2, 2, 2); got "
                                    "({}, {}, {}, {}, {})",
                                    i, ai.rank(), mi.rank(), pi.rank(), si.rank(), ci.rank());
        }
        size_t const nq = ai.dim(0), na = ai.dim(1), nk = mi.dim(1);
        if (ai.dim(2) != na || mi.dim(0) != nq || mi.dim(2) != na || si.dim(0) != na || si.dim(1) != na || ci.dim(0) != na ||
            ci.dim(1) != na || (nk != 0 && (pi.dim(0) != nk || pi.dim(1) != na))) {
            EINSUMS_THROW_EXCEPTION(DimensionError,
                                    "cg::grouped_sandwich: entry {}'s shapes disagree: A ({}, {}, {}), M ({}, {}, {}), P ({}, {}), "
                                    "S ({}, {}), C ({}, {})",
                                    i, ai.dim(0), ai.dim(1), ai.dim(2), mi.dim(0), mi.dim(1), mi.dim(2), pi.dim(0), pi.dim(1), si.dim(0),
                                    si.dim(1), ci.dim(0), ci.dim(1));
        }
        if ((nk != 0 && !detail::matrix_address(pi)) || !detail::matrix_address(si) || !detail::matrix_address(ci)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::grouped_sandwich: entry {}'s P, S and C must each step by one element along one axis, which is "
                                    "what BLAS can address",
                                    i);
        }
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_sandwich", c_list, a_list, m_list, p_list, s_list)) {
        auto const c = detail::impls_of(c_list);
        auto const a = detail::impls_of(a_list);
        auto const m = detail::impls_of(m_list);
        auto const p = detail::impls_of(p_list);
        auto const s = detail::impls_of(s_list);
        detail::eager_grouped_sandwich<T>(c, a, m, p, s);
        return;
    }
    auto [a_refs, m_refs, p_refs, s_refs, c_refs] = detail::slot_lists(ctx, count, {}, a_list, m_list, p_list, s_list, c_list);
    detail::capture_grouped_sandwich<T>(ctx, c_refs, a_refs, m_refs, p_refs, s_refs);
}

// ─────────────────────────────────────────────────────────────────────────────
// grouped_gather_rotate: q-tiled gather plus two-sided rotation as ONE node
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Emit one node holding many independent gather-and-rotate blocks:
/// ``C_i[q, a, b] = sum_uv src[Q_i[q], U_i[u], U_i[v]] X_i[u, a] X_i[v, b]``,
/// the whole run under one OpenMP region.
///
/// The shape this exists for is the DLPNO-(T0) three-external block, which the
/// naive emission spells as a @ref gather of the whole ``(Q|u v)`` domain block
/// followed by two contractions - the gathered block and a half-transformed one
/// of the same leading extent, both of them the largest tensors the phase ever
/// holds, streamed four times over where one pass suffices. Here every member
/// streams its selection of @p src once and keeps the rotation in cache, the
/// auxiliary axis tiled into cache-resident blocks.
///
/// One source for the whole run, because that is what makes the streaming claim
/// true: the members are domain-restricted selections of ONE parent, and giving
/// each its own would only let a caller take the traffic back.
///
/// Both source axes are selected by the same index list and rotated by the same
/// transform. The operation is the symmetric two-sided rotation
/// ``X^T (Q|u v) X``, which is the only form the callers have; an asymmetric one
/// would need a second list and a second transform and is not this operation.
///
/// Every member is independent - destinations are distinct and each is ASSIGNED
/// by one thread - so replays are deterministic whatever the schedule, and the
/// result does not depend on the tiling at all (the tiled axis indexes no sum).
/// Agreement with the gather-plus-two-contractions form it replaces is to
/// roundoff rather than bitwise, because the two block their reductions
/// differently.
///
/// Operand shapes per member: @p src is ``(NQ, NU, NU)``, fastest to read when
/// the auxiliary axis has the unit stride, ``X_i`` is ``(nu_i, nt_i)``, column- or
/// row-major with the unit stride BLAS needs along one axis,
/// and ``C_i`` is ``(nq_i, nt_i, nt_i)`` where ``nq_i`` and ``nu_i`` are the
/// lengths of the member's index lists. A member with any extent zero is a quick
/// return, except that an empty ``u`` selection writes its destination's zeros.
///
/// Outside capture this executes immediately, so the same call works eagerly.
template <CoreBasicTensorConcept CType, CoreBasicTensorConcept SrcType, CoreBasicTensorConcept XType>
    requires(std::is_same_v<typename CType::ValueType, typename SrcType::ValueType> &&
             std::is_same_v<typename CType::ValueType, typename XType::ValueType> && std::is_floating_point_v<typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// The combination the DLPNO emission uses is all-owning; the view forms are
// there for callers that stage their destinations inside a larger store.
// Extend with more APIARY_INSTANTIATE_AS lines as needed.
APIARY_INSTANTIATE_AS("grouped_gather_rotate", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_gather_rotate", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("grouped_gather_rotate", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("grouped_gather_rotate", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_gather_rotate", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("grouped_gather_rotate", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
// clang-format on
void grouped_gather_rotate(std::vector<CType *> c_list, SrcType const &src, std::vector<std::vector<size_t>> const &q_list,
                           std::vector<std::vector<size_t>> const &u_list, std::vector<XType const *> x_list) {
    using T            = typename CType::ValueType;
    size_t const count = c_list.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_gather_rotate: the run is empty");
    }
    if (q_list.size() != count || u_list.size() != count || x_list.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::grouped_gather_rotate: the C, Q, U and X lists must be the same length; got {}, {}, {}, {}", count,
                                q_list.size(), u_list.size(), x_list.size());
    }
    if (detail::tensor_rank(src) != 3) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_gather_rotate: the source must be rank 3, got {}", detail::tensor_rank(src));
    }
    size_t const NQ = src.dim(0), NU1 = src.dim(1), NU2 = src.dim(2);

    for (size_t i = 0; i < count; i++) {
        if (c_list[i] == nullptr || x_list[i] == nullptr) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::grouped_gather_rotate: entry {} has a null operand", i);
        }
        auto const  &ci = c_list[i]->impl();
        auto const  &xi = x_list[i]->impl();
        size_t const nq = q_list[i].size(), nu = u_list[i].size();
        if (ci.rank() != 3 || xi.rank() != 2) {
            EINSUMS_THROW_EXCEPTION(RankError, "cg::grouped_gather_rotate: entry {} wants ranks (C, X) = (3, 2); got ({}, {})", i,
                                    ci.rank(), xi.rank());
        }
        size_t const nt = xi.dim(1);
        if (xi.dim(0) != nu || ci.dim(0) != nq || ci.dim(1) != nt || ci.dim(2) != nt) {
            EINSUMS_THROW_EXCEPTION(DimensionError,
                                    "cg::grouped_gather_rotate: entry {}'s shapes disagree: {} q indices, {} u indices, X ({}, {}), "
                                    "C ({}, {}, {})",
                                    i, nq, nu, xi.dim(0), xi.dim(1), ci.dim(0), ci.dim(1), ci.dim(2));
        }
        if (nu != 0 && nt != 0 && !detail::matrix_address(xi)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::grouped_gather_rotate: entry {}'s X must step by one element along one axis, which is what BLAS "
                                    "can address",
                                    i);
        }
        for (size_t p : q_list[i]) {
            if (p >= NQ) {
                EINSUMS_THROW_EXCEPTION(std::out_of_range,
                                        "cg::grouped_gather_rotate: entry {} selects auxiliary index {} from a source of extent {}", i, p,
                                        NQ);
            }
        }
        for (size_t p : u_list[i]) {
            if (p >= NU1 || p >= NU2) {
                EINSUMS_THROW_EXCEPTION(std::out_of_range,
                                        "cg::grouped_gather_rotate: entry {} selects index {} from source axes of extent ({}, {})", i, p,
                                        NU1, NU2);
            }
        }
    }

    // Two members sharing a destination race, because the run gives no ordering
    // between them - the same contract @ref grouped_batched_gemm carries, and
    // the same reason: it merges separate calls.
    detail::require_distinct_destinations(c_list, "cg::grouped_gather_rotate");

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::grouped_gather_rotate", c_list, src, x_list)) {
        auto const c = detail::impls_of(c_list);
        auto const x = detail::impls_of(x_list);
        detail::eager_grouped_gather_rotate<T>(c, src.impl(), x, q_list, u_list);
        return;
    }
    auto const s_ref      = ctx.get_slot(src);
    auto [x_refs, c_refs] = detail::slot_lists(ctx, count, {}, x_list, c_list);
    detail::capture_grouped_gather_rotate<T>(ctx, c_refs, s_ref, x_refs, q_list, u_list);
}

// ─────────────────────────────────────────────────────────────────────────────
// norm
// ─────────────────────────────────────────────────────────────────────────────

template <TensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto norm(linear_algebra::Norm norm_type, AType const &A) -> RemoveComplexT<typename AType::ValueType> {
    detail::reject_if_capturing("cg::norm() returning scalar cannot be used during graph capture.", "cg::norm", A);
    // A reduction's summation order is its thread count's, so an unfenced norm is a function of the machine as well as of
    // the operands. See @ref blas::SerialVendorScope.
    blas::SerialVendorScope const serial;
    return linear_algebra::norm(norm_type, A);
}

/// Graph-aware norm writing result to a pre-allocated scalar.
template <TensorConcept AType>
void norm(RemoveComplexT<typename AType::ValueType> *result, linear_algebra::Norm norm_type, AType const &A) {
    if constexpr (CoreBasicTensorConcept<AType>) {
        using T   = typename AType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::norm", A)) {
            *result = detail::eager_norm<T>(static_cast<char>(norm_type), A.impl());
            return;
        }
        auto const     a_ref = ctx.get_slot(A);
        TensorId const r_id  = ctx.get_or_register_scalar(result, "norm_result");
        detail::capture_norm<T>(ctx, static_cast<char>(norm_type), a_ref, r_id);
    } else {
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::norm", A)) {
            WAGGLE_ZONE("norm eager");
            // A reduction's summation order is its thread count's, so the fence is what makes this a function of the operands alone.
            blas::SerialVendorScope const serial;
            *result = linear_algebra::norm(norm_type, A);
            return;
        }

        WAGGLE_ZONE("norm capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        TensorId r_id       = ctx.get_or_register_scalar(result, "norm_result");

        auto executor = [result, norm_type, a_slot]() {
            WAGGLE_ZONE("norm execute");
            blas::SerialVendorScope const serial;
            *result = linear_algebra::norm(norm_type, *static_cast<AType const *>(a_slot->ptr));
        };

        ctx.record(OpKind::Norm, "norm", {a_id}, {r_id}, std::move(executor));
    }
}

/// Python-friendly graph-aware norm: writes the result into ``result->data()[0]``.
///
/// For complex inputs the result is real-valued (e.g. complex<double> input
/// requires a ``double`` result tensor). Use ``Norm::ONE``, ``Norm::TWO``,
/// ``Norm::INFINITY_``, ``Norm::FROBENIUS``, etc.
template <CoreBasicTensorConcept ResultType, typename AType>
    requires std::is_same_v<typename ResultType::ValueType, RemoveComplexT<typename AType::ValueType>> && DenseOrTiled<AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 4 combinations of (Result, A) x (owning, view), per dtype mapping. Norm
// returns a real value, so for complex inputs the result must be the
// corresponding real dtype (float for complex<float>, double for complex<double>).
//
// float input -> float result
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>,  einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>,  einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<float>,                             einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<float>,                             einsums::RuntimeTensorView<float>)
// double input -> double result
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<double>,                            einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<double>,                            einsums::RuntimeTensorView<double>)
// complex<float> input -> float result
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<float>,                             einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<float>,                             einsums::RuntimeTensorView<std::complex<float>>)
// complex<double> input -> double result
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<double>,                            einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("norm", einsums::RuntimeTensorView<double>,                            einsums::RuntimeTensorView<std::complex<double>>)
// tiled operand, real scalar result (RemoveComplexT of operand's type)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("norm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void norm_python(ResultType *result, linear_algebra::Norm norm_type, AType const &A) {
    using R = RemoveComplexT<typename AType::ValueType>;
    if (result->size() < 1) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::norm: result tensor must have at least one element");
    }

    if constexpr (!TiledTensorConcept<AType>) {
        using T   = typename AType::ValueType;
        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::norm", result, A)) {
            result->data()[0] = detail::eager_norm<T>(static_cast<char>(norm_type), A.impl());
            return;
        }
        auto const a_ref = ctx.get_slot(A);
        auto const r_ref = ctx.get_slot(*result);
        detail::capture_norm_into<T>(ctx, static_cast<char>(norm_type), a_ref, r_ref, detail::tensor_rank(*result));
    } else {
        auto compute = [](linear_algebra::Norm nt, AType const &a) -> R {
            // A reduction's summation order is its thread count's, so the fence is what makes this a function of the operands alone.
            blas::SerialVendorScope const serial;
            if constexpr (TiledTensorConcept<AType>) {
                return detail::tiled_norm<typename AType::ValueType>(nt, a);
            } else {
                return linear_algebra::norm(nt, a);
            }
        };

        auto &ctx = CaptureContext::current();
        if (detail::runs_eagerly(ctx, "cg::norm", result, A)) {
            WAGGLE_ZONE("norm_python eager");
            result->data()[0] = compute(norm_type, A);
            return;
        }

        WAGGLE_ZONE("norm_python capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [r_id, r_slot] = ctx.get_slot(*result);

        auto executor = [norm_type, a_slot, r_slot, compute]() {
            WAGGLE_ZONE("norm_python execute");
            auto *r_ptr      = static_cast<ResultType *>(r_slot->ptr);
            r_ptr->data()[0] = compute(norm_type, *static_cast<AType const *>(a_slot->ptr));
        };
        ctx.record(OpKind::Norm, "norm", {a_id}, {r_id}, std::move(executor));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// trace
// ─────────────────────────────────────────────────────────────────────────────
//
// ``cg::trace`` records the diagonal sum of a square rank-2 tensor:
//   tr(A) = Σᵢ A(i,i)
//
// Two forms, mirroring the dot/norm pattern:
//   - eager:    ``auto t = cg::trace(A);``, executes immediately. Throws if
//               called during graph capture (capture has no scalar return).
//   - recorded: ``cg::trace(&t, A);``, records into the active graph. ``t``
//               is read at execute time and is the destination scalar.
//
// Trace doesn't need a dedicated OpKind, it lowers to a one-liner inside an
// ``OpKind::Custom`` node. Passes that want to recognize the pattern can
// pattern-match by node label (``"trace"``).

template <MatrixConcept AType>
auto trace(AType const &A) -> typename AType::ValueType {
    detail::reject_if_capturing("cg::trace(A) returning scalar cannot be used during graph capture. "
                                "Use cg::trace(&result, A) instead.",
                                "cg::trace", A);
    if (A.dim(0) != A.dim(1))
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::trace: input must be square");
    return detail::diagonal_sum(A);
}

/// Trace of a square matrix: ``sum(A_ii)``. Returns the scalar.
///
/// Cannot be used during graph capture (returns by value, so there is no
/// destination slot). For the in-graph form use the four-argument
/// ``cg::trace(&result, A)`` with a pre-allocated scalar.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto trace(AType const &A) -> typename AType::ValueType {
    detail::reject_if_capturing("cg::trace(A) returning scalar cannot be used during graph capture. "
                                "Use cg::trace(&result, A) instead.",
                                "cg::trace", A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::trace: input must be rank-2; got rank {}.", A.rank());
    }
    if (A.dim(0) != A.dim(1)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::trace: input must be square");
    }
    return detail::diagonal_sum(A);
}

/// Graph-aware trace writing the result to a pre-allocated scalar.
///
/// @tparam AType A square rank-2 tensor type satisfying @c MatrixConcept.
/// @param[out] result Pointer to the destination scalar; populated at execute.
/// @param[in]  A      Source tensor; ``A.dim(0) == A.dim(1)`` is required.
template <MatrixConcept AType>
void trace(typename AType::ValueType *result, AType const &A) {
    using T = typename AType::ValueType;

    auto &ctx = CaptureContext::current();

    // Dense operands only: a block or tiled matrix has no single buffer for the
    // rank-erased diagonal walk, and keeps the typed sum and a capture-baked closure.
    static_assert(CoreBasicTensorConcept<AType>, "the dense-operand path is the only one; non-dense operands cannot be captured");
    if (detail::runs_eagerly(ctx, "cg::trace", A)) {
        *result = detail::eager_trace<T>(A.impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const r_id = ctx.get_or_register_scalar(result, "trace_result");
    // Rank is keyed on the destination, which is a registered scalar: 0.
    detail::capture_trace<T>(ctx, a_id, r_id, 0);
}

/// Python-friendly graph-aware trace: writes the diagonal sum into
/// ``result->data()[0]``. Runtime-rank input must be a square rank-2 tensor.
template <CoreBasicTensorConcept ResultType, typename AType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType> && DenseOrTiled<AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
// All 4 combinations of (Result, A) x (owning, view), per dtype. Same-dtype
// across operands is enforced by the requires clause above.
//
// float
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                              einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<float, std::allocator<float>>,                              einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<float>,                                                        einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<float>,                                                        einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,                            einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<double, std::allocator<double>>,                            einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<double>,                                                       einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<double>,                                                       einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<std::complex<float>>,                                          einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<std::complex<float>>,                                          einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>,einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("trace", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::RuntimeTensorView<std::complex<double>>)
// tiled operand, dense scalar result, per dtype
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("trace", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// clang-format on
void trace_python(ResultType *result, AType const &A) {
    using T = typename AType::ValueType;

    if (result->size() < 1) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::trace: result tensor must have at least one element");
    }
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::trace: input must be rank-2; got rank {}.", A.rank());
    }
    if (A.dim(0) != A.dim(1)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::trace: input must be square");
    }

    auto &ctx = CaptureContext::current();
    if constexpr (TiledTensorConcept<AType>) {
        if (detail::runs_eagerly(ctx, "cg::trace", result, A)) {
            WAGGLE_ZONE("trace_python eager");
            result->data()[0] = detail::tiled_trace<T>(A);
            return;
        }

        WAGGLE_ZONE("trace_python capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [r_id, r_slot] = ctx.get_slot(*result);

        auto executor = [a_slot, r_slot]() {
            WAGGLE_ZONE("trace_python execute");
            auto *r_ptr      = static_cast<ResultType *>(r_slot->ptr);
            r_ptr->data()[0] = detail::tiled_trace<T>(*static_cast<AType const *>(a_slot->ptr));
        };

        ctx.record(OpKind::Trace, "trace", {a_id}, {r_id}, std::move(executor));
    } else {
        if (detail::runs_eagerly(ctx, "cg::trace", result, A)) {
            result->data()[0] = detail::eager_trace<T>(A.impl());
            return;
        }
        // Same node the scalar-writing cg::trace records; the destination is a
        // rank-1 tensor rather than a bare scalar and resolves to one address
        // either way.
        TensorId const a_id = ctx.get_slot(A).first;
        TensorId const r_id = ctx.get_slot(*result).first;
        detail::capture_trace<T>(ctx, a_id, r_id, detail::tensor_rank(*result));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// symm_gemm: C = op(B)^T * op(A) * op(B)
// ─────────────────────────────────────────────────────────────────────────────

/// Graph-aware ``C = op(B)^T op(A) op(B)``, or ``op(B)^H op(A) op(B)`` with @p conjugate. A, B and C
/// may be compile-time-rank matrices or runtime-rank tensors, as in @ref gemm.
template <bool TransA, bool TransB, MatrixOperand AType, MatrixOperand BType, MatrixOperand CType>
    requires InSamePlace<AType, BType, CType> && SameUnderlying<AType, BType, CType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_TEMPLATE_KWARGS("trans_a", "trans_b")
// All 8 combinations of (A, B, C) x (owning, view), per dtype, per
// (TransA, TransB) bool pair. INSTANTIATE_BOOLS expands each line to 4
// entries.
//
// float
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_BOOLS("symm_gemm", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void symm_gemm(AType const &A, BType const &B, CType *C, bool conjugate = false) {
    // Folds away for an operand whose type fixes rank 2, as in gemm.
    if (detail::tensor_rank(A) != 2 || detail::tensor_rank(B) != 2 || detail::tensor_rank(*C) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::symm_gemm requires rank-2 tensors; got ranks {}, {}, {}.", detail::tensor_rank(A),
                                detail::tensor_rank(B), detail::tensor_rank(*C));
    }
    // conjugate=true computes the Hermitian congruence op(B)^H op(A) op(B); the
    // default is the bilinear op(B)^T op(A) op(B). For real dtypes they coincide.
    auto run = [conjugate](AType const &a, BType const &b, CType *c) {
        if (conjugate) {
            linear_algebra::hermitian_symm_gemm<TransA, TransB>(a, b, c);
        } else {
            linear_algebra::symm_gemm<TransA, TransB>(a, b, c);
        }
    };
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::symm_gemm", A, B, C)) {
        WAGGLE_ZONE("symm_gemm eager");
        run(A, B, C);
        return;
    }
    WAGGLE_ZONE("symm_gemm capture");
    // The node is data, built by build_executor from the descriptor, and reaches the same
    // rank-erased kernel the eager call above does. It is handed no symmetry declaration for B,
    // as a captured gemm is not, so a replay never switches to symm or hemm on one.
    using T                          = typename AType::ValueType;
    std::vector<TensorId> const ids  = {ctx.get_slot(A).first, ctx.get_slot(B).first};
    TensorId const              c_id = ctx.get_slot(*C).first;
    ctx.record_built(OpKind::SymmGemm, "symm_gemm", packed_gemm::get_scalar_type<T>(), 2,
                     SymmGemmDescriptor{.trans_a = TransA ? 't' : 'n', .trans_b = TransB ? 't' : 'n', .conjugate = conjugate}, ids,
                     std::span<TensorId const>{&c_id, 1}, ids, {c_id});
}

// ═══════════════════════════════════════════════════════════════════════════
// LAPACK-level operations (return-value)
//
// These eagerly execute during capture so that returned tensors exist for
// subsequent captured operations to reference. They are recorded as nodes
// so that on replay they re-execute.
// ═══════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// syev (in-place form): eigendecompose A, store eigenvalues in W
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// The dense body behind cg::syev and cg::heev. One library entry serves both: eager_syev and
/// capture_syev choose syev or heev from the element type. @p who names the caller in errors.
template <bool ComputeEigenvectors, typename AType, typename WType>
void eigh_dense(char const *who, AType *A, WType *W) {
    if (tensor_rank(*A) != 2 || tensor_rank(*W) != 1) {
        EINSUMS_THROW_EXCEPTION(RankError, "{} requires A rank-2 and W rank-1; got {}, {}.", who, tensor_rank(*A), tensor_rank(*W));
    }
    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<WType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, who, A, W)) {
        eager_syev<T>(ComputeEigenvectors, A->impl(), W->impl());
        return;
    }
    auto const a_ref = ctx.get_slot(*A);
    auto const w_ref = ctx.get_slot(*W);
    capture_syev<T>(ctx, ComputeEigenvectors, a_ref, w_ref);
}

/// The tiled body behind cg::syev (@p Hermitian false) and cg::heev: each diagonal block of a
/// block-diagonal tiled matrix is diagonalized independently.
template <bool ComputeEigenvectors, bool Hermitian, typename AType, typename WType>
void eigh_tiled(AType *A, WType *W) {
    using T           = typename AType::ValueType;
    auto const kernel = [](AType *a, WType *w) {
        if constexpr (Hermitian) {
            tiled_heev<ComputeEigenvectors, T>(a, w);
        } else {
            tiled_syev<ComputeEigenvectors, T>(a, w);
        }
    };
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, Hermitian ? "cg::heev" : "cg::syev", A, W)) {
        WAGGLE_ZONE(Hermitian ? "heev eager" : "syev eager");
        kernel(A, W);
        return;
    }
    WAGGLE_ZONE(Hermitian ? "heev capture" : "syev capture");
    auto [a_id, a_slot] = ctx.get_slot(*A);
    auto [w_id, w_slot] = ctx.get_slot(*W);
    auto executor       = [a_slot, w_slot, kernel]() {
        WAGGLE_ZONE(Hermitian ? "heev execute" : "syev execute");
        kernel(static_cast<AType *>(a_slot->ptr), static_cast<WType *>(w_slot->ptr));
    };
    // No SyevDescriptor, deliberately. A tiled operand is a grid of buffers rather than one,
    // so the dense builder cannot rebuild this node and the absent descriptor is what tells
    // reconstruction_blocker so. Recording one would claim a save this kind cannot honor.
    ctx.record(Hermitian ? OpKind::Heev : OpKind::Syev, Hermitian ? "heev" : "syev", {a_id}, {a_id, w_id}, std::move(executor));
}

} // namespace detail

/// Real symmetric eigendecomposition (in-place): ``A = V * diag(W) * V^T``.
///
/// On return, when ``compute_eigenvectors=True`` (the default), ``A``
/// holds the eigenvectors as columns; ``W`` holds the eigenvalues in
/// ascending order. ``A`` must be rank 2 and square; ``W`` must be
/// rank 1 with size ``A.dim(0)``. For the returning form (allocates
/// fresh outputs) see ``syev_eig``.
template <bool ComputeEigenvectors = true, MatrixOperand AType, VectorOperand WType>
    requires(InSamePlace<AType, WType> && SameUnderlying<AType, WType> && !Complex<AType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_TEMPLATE_KWARGS("compute_eigenvectors")
APIARY_INSTANTIATE_BOOLS("syev", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>,  einsums::GeneralRuntimeTensor<float,  std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("syev", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_BOOLS("syev", einsums::RuntimeTensorView<float>,  einsums::GeneralRuntimeTensor<float,  std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("syev", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
// clang-format on
void syev(AType *A, WType *W) {
    detail::eigh_dense<ComputeEigenvectors>("cg::syev", A, W);
}

// ─────────────────────────────────────────────────────────────────────────────
// syev (returning form): returns (eigenvectors, eigenvalues)
// NOTE: Not supported during capture. Use the in-place form syev(&A, &W) instead.
// ─────────────────────────────────────────────────────────────────────────────

template <bool ComputeEigenvectors = true, MatrixConcept AType>
    requires(NotComplex<AType>)
auto syev(AType const &A) -> std::tuple<RemoveViewT<AType>, BasicTensorLike<AType, typename AType::ValueType, 1>> {
    detail::reject_if_capturing("cg::syev(A) returning form cannot be used during graph capture. "
                                "Use the in-place form cg::syev(&A, &W) with pre-allocated tensors instead.",
                                "cg::syev", A);
    return linear_algebra::syev<ComputeEigenvectors>(A);
}

/// Real symmetric eigendecomposition (returning): ``(V, W) = syev_eig(A)``.
///
/// Allocates fresh tensors for the eigenvectors and eigenvalues and
/// returns them as a tuple. Cannot be used during graph capture; for
/// the in-graph form use the in-place ``cg::syev(A, W)`` with
/// pre-allocated outputs. ``A`` is left unmodified.
template <bool ComputeEigenvectors = true, RuntimeRankTensorConcept AType>
    requires NotComplex<AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_TEMPLATE_KWARGS("compute_eigenvectors")
APIARY_INSTANTIATE_BOOLS("syev_eig", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("syev_eig", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
// clang-format on
std::tuple<einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>,
           einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>> syev_eig(AType const &A) {
    detail::reject_if_capturing("cg::syev(A) returning form cannot be used during graph capture. "
                                "Use the in-place form cg::syev(&A, &W) instead.",
                                "cg::syev", A);
    if (A.rank() != 2 || A.dim(0) != A.dim(1)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::syev requires square rank-2 input; got dims ({}, {}).", A.rank() >= 1 ? A.dim(0) : 0,
                                A.rank() >= 2 ? A.dim(1) : 0);
    }

    using T  = typename AType::ValueType;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;
    RT a     = A;
    RT w{"eigenvalues", std::vector<size_t>{A.dim(0)}};
    syev<ComputeEigenvectors>(&a, &w);
    return std::make_tuple(std::move(a), std::move(w));
}

// ─────────────────────────────────────────────────────────────────────────────
// heev: Hermitian eigendecomposition (in-place)
// ─────────────────────────────────────────────────────────────────────────────

/// Hermitian eigendecomposition (in-place): ``A = V * diag(W) * V^H``.
///
/// Complex analogue of ``syev``. On return ``A`` holds eigenvectors as
/// columns (when ``compute_eigenvectors=True``); ``W`` holds the
/// eigenvalues in ascending order. ``W`` is real even though ``A`` is
/// complex.
template <bool ComputeEigenvectors = true, MatrixOperand AType, VectorOperand WType>
    requires(InSamePlace<AType, WType> && Complex<AType> && NotComplex<WType> &&
             std::is_same_v<typename WType::ValueType, RemoveComplexT<typename AType::ValueType>>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_TEMPLATE_KWARGS("compute_eigenvectors")
APIARY_INSTANTIATE_BOOLS("heev", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<float,  std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("heev", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_BOOLS("heev", einsums::RuntimeTensorView<std::complex<float>>,  einsums::GeneralRuntimeTensor<float,  std::allocator<float>>)
APIARY_INSTANTIATE_BOOLS("heev", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
// clang-format on
void heev(AType *A, WType *W) {
    detail::eigh_dense<ComputeEigenvectors>("cg::heev", A, W);
}

/// Tiled real-symmetric eigendecomposition: independently diagonalize each
/// diagonal block of a block-diagonal tiled matrix. A is overwritten in place
/// with the per-block eigenvectors; W (tiled rank-1, partitioned like A's rows)
/// receives each block's eigenvalues. Off-diagonal tiles are rejected (the op is
/// only meaningful for a block-diagonal operator).
template <bool ComputeEigenvectors = true, TiledTensorConcept AType, TiledTensorConcept WType>
    requires(std::is_same_v<typename AType::ValueType, typename WType::ValueType> && !IsComplexV<typename AType::ValueType>)
void syev(AType *A, WType *W) {
    detail::eigh_tiled<ComputeEigenvectors, false>(A, W);
}

/// Tiled Hermitian eigendecomposition (complex analogue of the tiled syev). W
/// holds the real eigenvalues.
template <bool ComputeEigenvectors = true, TiledTensorConcept AType, TiledTensorConcept WType>
    requires(IsComplexV<typename AType::ValueType> && std::is_same_v<typename WType::ValueType, RemoveComplexT<typename AType::ValueType>>)
void heev(AType *A, WType *W) {
    detail::eigh_tiled<ComputeEigenvectors, true>(A, W);
}

/// Python-facing syev: real-symmetric eigendecomposition (in place; A receives
/// eigenvectors, W the eigenvalues).
///
/// A wrapper because the templated syev has a leading non-type
/// ``bool ComputeEigenvectors`` parameter the pybind codegen can't pin via
/// INSTANTIATE_AS; this fixes it to true and presents a clean, type-only signature. Accepts dense (RuntimeTensor) or tiled operands; the
/// inner syev<true>() dispatches accordingly.
template <typename AType, typename WType>
    requires(std::is_same_v<typename AType::ValueType, typename WType::ValueType> && !IsComplexV<typename AType::ValueType> &&
             DenseOrTiled<AType> && DenseOrTiled<WType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("syev", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("syev", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("syev", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("syev", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
// clang-format on
void syev_python(AType *A, WType *W) {
    syev<true>(A, W);
}

/// Python-facing heev: Hermitian eigendecomposition (complex A, real W). See
/// syev_python for why this wrapper exists.
template <typename AType, typename WType>
    requires(IsComplexV<typename AType::ValueType> &&
             std::is_same_v<typename WType::ValueType, RemoveComplexT<typename AType::ValueType>> && DenseOrTiled<AType> &&
             DenseOrTiled<WType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("heev", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("heev", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("heev", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("heev", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<double>)
// clang-format on
void heev_python(AType *A, WType *W) {
    heev<true>(A, W);
}

// ─────────────────────────────────────────────────────────────────────────────
// gesv: solve AX = B
// ─────────────────────────────────────────────────────────────────────────────

/// Solve the linear system ``A * X = B`` in place.
///
/// On return ``B`` holds ``X`` and ``A`` holds its LU factorization.
/// ``B`` may be rank 1 (single right-hand side) or rank 2 (multiple
/// right-hand-side columns). Returns 0; a singular ``A`` throws, both
/// here and when a captured graph replays.
template <MatrixOperand AType, MatrixOrVectorOperand BType>
    requires SameUnderlying<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("gesv", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("gesv", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("gesv", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gesv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto gesv(AType *A, BType *B) -> int {
    if (detail::tensor_rank(*A) != 2 || (detail::tensor_rank(*B) != 1 && detail::tensor_rank(*B) != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gesv requires A rank-2 and B rank-1 or rank-2; got {}, {}.", detail::tensor_rank(*A),
                                detail::tensor_rank(*B));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gesv", A, B)) {
        return detail::eager_gesv<T>(A->impl(), B->impl());
    }
    auto const a_ref = ctx.get_slot(*A);
    auto const b_ref = ctx.get_slot(*B);
    detail::capture_gesv<T>(ctx, a_ref, b_ref);
    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// getrf / getrs: factor once, solve many
//
// The pivots are not a tensor (a BLAS integer array is none of the dtypes a
// tensor may carry), so they are captured as an LU pivot OPERAND: getrf lists
// them as its second output and getrs as its second input. The schedulers see
// the factorization's edge to its solves through those lists, on the pivots as
// well as on the factorization tensor, even when the solve's A is a different
// tensor than the one getrf wrote.
// ─────────────────────────────────────────────────────────────────────────────

/// LU-factorize ``A`` in place, recording the row interchanges in ``pivots``.
///
/// On return ``A`` holds ``L`` and ``U`` in the LAPACK packing (the unit
/// diagonal of ``L`` is not stored) and ``pivots`` holds the interchanges,
/// sized to the order of ``A``. Unlike ``gesv``, the factorization survives
/// every solve made against it, so one ``getrf`` feeds any number of
/// ``getrs`` calls. Returns the LAPACK info code: 0 on success, positive
/// ``i`` if ``U(i,i)`` is exactly zero - the factorization is still complete,
/// but a solve against it is meaningless.
///
/// The same ``pivots`` object must be handed to the matching ``getrs``. In a
/// captured graph the pivots are an operand, so the solve is ordered after the
/// factorization through them, and a replay that meets a singular ``A``
/// throws, since no caller is there to read a returned code.
template <MatrixOperand AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("getrf", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("getrf", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("getrf", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("getrf", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("getrf", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("getrf", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("getrf", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("getrf", einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto getrf(AType *A, LuPivots *pivots) -> int {
    if (detail::tensor_rank(*A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::getrf requires a rank-2 tensor; got rank {}.", detail::tensor_rank(*A));
    }

    static_assert(CoreBasicTensorConcept<AType>, "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::getrf", A)) {
        return detail::eager_getrf<T>(A->impl(), *pivots);
    }
    detail::capture_getrf<T>(ctx, ctx.get_slot(*A), *pivots);
    return 0;
}

/// Solve ``A * X = B`` in place against a factorization ``getrf`` produced.
///
/// ``A`` is the LU factorization and ``pivots`` the interchanges the matching
/// ``getrf`` left; both are READ, so the pair serves any number of
/// right-hand sides and any number of replays. ``B`` may be rank 1 (a single
/// right-hand side) or rank 2 (one per column), and on return holds ``X``.
/// Returns the LAPACK info code, which is 0 unless an argument was invalid.
template <MatrixOperand AType, MatrixOrVectorOperand BType>
    requires SameUnderlying<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>,                einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>,               einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>,  einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("getrs", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto getrs(AType const &A, LuPivots const &pivots, BType *B) -> int {
    if (detail::tensor_rank(A) != 2 || (detail::tensor_rank(*B) != 1 && detail::tensor_rank(*B) != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::getrs requires A rank-2 and B rank-1 or rank-2; got {}, {}.", detail::tensor_rank(A),
                                detail::tensor_rank(*B));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::getrs", A, B)) {
        return detail::eager_getrs<T>(A.impl(), pivots, B->impl());
    }
    auto const a_ref = ctx.get_slot(A);
    auto const b_ref = ctx.get_slot(*B);
    detail::capture_getrs<T>(ctx, a_ref, pivots, b_ref);
    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// posv / potrf / potrs / trtrs: the positive-definite and triangular solves
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {
/// Drop the symmetry @p A declares, because a Cholesky factor is about to replace it: an eager gemm
/// trusts the declaration and would mirror the factor's lower triangle over its zeros. A capture
/// calls this after registering @p A, so the graph keeps the declaration for the nodes before this one.
template <typename AType>
void forget_symmetry(AType &A) {
    if constexpr (requires { A.clear_symmetry(); }) {
        A.clear_symmetry();
    }
}
} // namespace detail

/// Solve ``A * X = B`` in place for a positive-definite ``A``.
///
/// The positive-definite counterpart of ``gesv``, at about half the
/// arithmetic. ``A`` is symmetric, or Hermitian for a complex type, and only
/// its lower triangle is read. On return ``B`` holds ``X`` and ``A`` holds its
/// lower Cholesky factor, as ``potrf`` leaves it. ``B`` may be rank 1 (a
/// single right-hand side) or rank 2 (one per column).
///
/// Returns 0. An ``A`` that is not numerically positive definite throws and
/// leaves ``B`` untouched, both here and when a captured graph replays.
template <MatrixOperand AType, MatrixOrVectorOperand BType>
    requires SameUnderlying<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("posv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("posv", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto posv(AType *A, BType *B) -> int {
    if (detail::tensor_rank(*A) != 2 || (detail::tensor_rank(*B) != 1 && detail::tensor_rank(*B) != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::posv requires A rank-2 and B rank-1 or rank-2; got {}, {}.", detail::tensor_rank(*A),
                                detail::tensor_rank(*B));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::posv", A, B)) {
        int const info = detail::eager_posv<T>(A->impl(), B->impl());
        detail::forget_symmetry(*A);
        if (info > 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                    "cg::posv: '{}' is not positive definite; its leading minor of order {} is not positive", A->name(),
                                    info);
        }
        return 0;
    }
    auto const a_ref = ctx.get_slot(*A);
    auto const b_ref = ctx.get_slot(*B);
    detail::capture_posv<T>(ctx, a_ref, b_ref);
    detail::forget_symmetry(*A);
    return 0;
}

/// Factor a positive-definite ``A = L * L^H`` in place.
///
/// ``A`` is symmetric, or Hermitian for a complex type, and only its lower
/// triangle is read. On return ``A`` holds the lower factor ``L`` with zeros
/// above the diagonal, so it can go straight into a product; LAPACK leaves the
/// old elements there. One ``potrf`` feeds any number of ``potrs`` calls.
///
/// Returns the LAPACK info code: 0 on success, positive ``i`` if the leading
/// minor of order ``i`` is not positive, in which case ``A`` is not positive
/// definite and its contents are unspecified. A replay of a captured graph
/// throws instead, since no caller is there to read a returned code.
template <MatrixOperand AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("potrf", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("potrf", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("potrf", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("potrf", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("potrf", einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("potrf", einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("potrf", einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("potrf", einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto potrf(AType *A) -> int {
    if (detail::tensor_rank(*A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::potrf requires a rank-2 tensor; got rank {}.", detail::tensor_rank(*A));
    }

    static_assert(CoreBasicTensorConcept<AType>, "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::potrf", A)) {
        int const info = detail::eager_potrf<T>(A->impl());
        detail::forget_symmetry(*A);
        return info;
    }
    detail::capture_potrf<T>(ctx, ctx.get_slot(*A));
    detail::forget_symmetry(*A);
    return 0;
}

/// Solve ``A * X = B`` in place against the factor ``potrf`` produced.
///
/// ``A`` is the lower Cholesky factor and is only read, so it serves any
/// number of right-hand sides. ``B`` may be rank 1 (a single right-hand side)
/// or rank 2 (one per column), and on return holds ``X``. Returns 0.
template <MatrixOperand AType, MatrixOrVectorOperand BType>
    requires SameUnderlying<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("potrs", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("potrs", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto potrs(AType const &A, BType *B) -> int {
    if (detail::tensor_rank(A) != 2 || (detail::tensor_rank(*B) != 1 && detail::tensor_rank(*B) != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::potrs requires A rank-2 and B rank-1 or rank-2; got {}, {}.", detail::tensor_rank(A),
                                detail::tensor_rank(*B));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::potrs", A, B)) {
        detail::eager_potrs<T>(A.impl(), B->impl());
        return 0;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const b_ref = ctx.get_slot(*B);
    detail::capture_potrs<T>(ctx, a_ref, b_ref);
    return 0;
}

/// Solve ``op(A) * X = B`` in place for a triangular ``A``.
///
/// ``lower`` says which triangle ``A`` is; the other one is not read. ``trans``
/// selects ``A``, its transpose or its conjugate transpose. With ``unit`` the
/// diagonal is taken to be one and is not read either. ``A`` is unchanged.
/// ``B`` may be rank 1 or rank 2, and on return holds ``X``.
///
/// Returns 0. A zero on the diagonal throws and leaves ``B`` untouched, both
/// here and when a captured graph replays.
template <MatrixOperand AType, MatrixOrVectorOperand BType>
    requires SameUnderlying<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("trtrs", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
auto trtrs(AType const &A, BType *B, bool lower = true, linear_algebra::Transpose trans = linear_algebra::Transpose::N, bool unit = false)
    -> int {
    char const op = static_cast<char>(trans);
    if (detail::tensor_rank(A) != 2 || (detail::tensor_rank(*B) != 1 && detail::tensor_rank(*B) != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::trtrs requires A rank-2 and B rank-1 or rank-2; got {}, {}.", detail::tensor_rank(A),
                                detail::tensor_rank(*B));
    }

    static_assert(CoreBasicTensorConcept<AType> && CoreBasicTensorConcept<BType>,
                  "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::trtrs", A, B)) {
        int const info = detail::eager_trtrs<T>(lower, op, unit, A.impl(), B->impl());
        if (info > 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "cg::trtrs: '{}' is singular; its diagonal element {} is exactly zero", A.name(),
                                    info - 1);
        }
        return 0;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const b_ref = ctx.get_slot(*B);
    detail::capture_trtrs<T>(ctx, lower, op, unit, a_ref, b_ref);
    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// diis_add_pair / diis_step: Pulay extrapolation as ONE node
//
// The accelerator's history is not tensor dataflow - it is a private list of
// snapshots the object owns - so like the LU pivots it rides outside the graph,
// in a DiisAccelerator whose shared_ptr the executor bakes in at capture time.
// The object therefore survives however long the graph does, and every replay
// steps the same history.
//
// What orders the node is the PAIR TENSORS. diis_step records every amplitude
// and every step tensor as an input and every amplitude as an output, which is
// exactly what the step does to them, so the hazard scan puts it after the body
// that computed the step and before whatever reads the extrapolated
// amplitudes. The operands must be the ones the accelerator was given: an
// accelerator holding tensors no captured op touches has nothing tying its node
// to the iteration and is a bug in the caller.
// ─────────────────────────────────────────────────────────────────────────────

/// Register one ``(amplitude, step)`` pair with a DIIS accelerator.
///
/// ``amplitude`` is the tensor the iteration updates and ``step`` is the update
/// the body computed, which DIIS also uses as the error vector. Both are bound
/// by storage, so they must outlive the accelerator, and every pair has to be
/// added before the first step - the snapshots are shaped for the pair list.
///
/// This is bookkeeping, not an operation: it records nothing into an active
/// capture and works the same inside and outside one.
template <RuntimeRankTensorConcept AmpType, RuntimeRankTensorConcept StepType>
    requires SameUnderlying<AmpType, StepType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
// The 4 owning/view combinations per dtype: a DLPNO amplitude store is an
// owning tensor, a padded block of one is a view, and the pair may mix them.
//
// float
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<double>,                           einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<double>,                           einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<std::complex<float>>,                                        einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<std::complex<float>>,                                        einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("diis_add_pair", einsums::RuntimeTensorView<std::complex<double>>,                                         einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void diis_add_pair(DiisAccelerator<typename AmpType::ValueType> *accelerator, AmpType *amplitude, StepType *step) {
    using T = typename AmpType::ValueType;
    if (accelerator == nullptr || amplitude == nullptr || step == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::diis_add_pair: null accelerator or operand");
    }

    // The registrars run at capture time, where the operand's static type is
    // needed to reach get_slot; that type is only available here.
    accelerator->add_pair(
        RuntimeTensorView<T>(*amplitude), RuntimeTensorView<T>(*step),
        [amplitude]() { return CaptureContext::current().get_slot(*amplitude).first; },
        [step]() { return CaptureContext::current().get_slot(*step).first; });
}

/// Take one DIIS step over an accelerator's registered pairs.
///
/// Outside capture this extrapolates immediately, which is how a host-side
/// convergence loop uses it. Inside capture it records one node whose executor
/// holds the accelerator, so a replay of the graph steps the same history; the
/// node reads every amplitude and step tensor and writes every amplitude, which
/// is what orders it against the body around it.
template <typename T>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_INSTANTIATE_AS("diis_step", float)
APIARY_INSTANTIATE_AS("diis_step", double)
APIARY_INSTANTIATE_AS("diis_step", std::complex<float>)
APIARY_INSTANTIATE_AS("diis_step", std::complex<double>)
// clang-format on
void diis_step(std::shared_ptr<DiisAccelerator<T>> const &accelerator) {
    if (!accelerator) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::diis_step: null accelerator");
    }
    if (accelerator->num_pairs() == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::diis_step: the accelerator has no (amplitude, step) pairs");
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::diis_step")) {
        WAGGLE_ZONE("diis_step eager");
        accelerator->step();
        return;
    }

    WAGGLE_ZONE("diis_step capture");
    std::vector<TensorId> inputs, outputs;
    inputs.reserve(2 * accelerator->num_pairs());
    outputs.reserve(accelerator->num_pairs());
    for (auto const &registrar : accelerator->amplitude_ids()) {
        TensorId const id = registrar();
        inputs.push_back(id);
        outputs.push_back(id);
    }
    for (auto const &registrar : accelerator->step_ids()) {
        inputs.push_back(registrar());
    }

    auto executor = [accelerator]() {
        WAGGLE_ZONE("diis_step execute");
        accelerator->step();
    };
    ctx.record(OpKind::DiisStep, fmt::format("diis x{}", accelerator->num_pairs()), std::move(inputs), std::move(outputs),
               std::move(executor));
}

// ─────────────────────────────────────────────────────────────────────────────
// invert: in-place matrix inverse
// ─────────────────────────────────────────────────────────────────────────────

/// In-place matrix inverse: ``A := A^-1``.
///
/// ``A`` must be rank 2 and square. Internally calls ``getrf`` followed
/// by ``getri``; raises ``RankError`` if the input rank is wrong and
/// the LAPACK kernel raises if ``A`` is singular.
template <MatrixOperand AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("invert", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("invert", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("invert", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("invert", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
void invert(AType *A) {
    if (detail::tensor_rank(*A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::invert requires rank-2 tensor; got rank {}.", detail::tensor_rank(*A));
    }

    static_assert(CoreBasicTensorConcept<AType>, "the dense-operand path is the only one; non-dense operands cannot be captured");
    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::invert", A)) {
        detail::eager_invert<T>(A->impl());
        return;
    }
    detail::capture_invert<T>(ctx, ctx.get_slot(*A));
}

// ─────────────────────────────────────────────────────────────────────────────
// sygv / hegv / gels: the generalized eigenproblem and the least-squares solve
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {
/// The body sygv and hegv share.
template <typename AType, typename BType, typename WType>
void generalized_eigen(char const *operation, AType *A, BType *B, WType *W, bool vectors) {
    if (tensor_rank(*A) != 2 || tensor_rank(*B) != 2 || tensor_rank(*W) != 1) {
        EINSUMS_THROW_EXCEPTION(RankError, "{} requires A and B rank-2 and W rank-1; got {}, {}, {}.", operation, tensor_rank(*A),
                                tensor_rank(*B), tensor_rank(*W));
    }
    refuse_shared_results(operation, *A, *B, *W);

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (runs_eagerly(ctx, operation, A, B, W)) {
        eager_sygv<T>(vectors, A->impl(), B->impl(), W->impl(), B->name());
    } else {
        auto const a_ref = ctx.get_slot(*A);
        auto const b_ref = ctx.get_slot(*B);
        auto const w_ref = ctx.get_slot(*W);
        capture_sygv<T>(ctx, vectors, a_ref, b_ref, w_ref);
    }
    // Neither the eigenvectors nor the factor has the symmetry of the matrix it replaces.
    forget_symmetry(*A);
    forget_symmetry(*B);
}
} // namespace detail

/// Solve ``A * V = B * V * diag(W)`` for a symmetric ``A`` and a positive-definite ``B``.
///
/// The Roothaan-Hall equations ``F C = S C e`` have this form. Only the lower
/// triangles are read. On return ``A`` holds the eigenvectors as columns,
/// normalized so that ``V^T * B * V`` is the identity, ``W`` the eigenvalues in
/// ascending order, and ``B`` its lower Cholesky factor, as ``potrf`` leaves
/// it. With ``compute_eigenvectors`` false the contents of ``A`` are
/// unspecified.
///
/// A ``B`` that is not numerically positive definite throws, both here and
/// when a captured graph replays; ``A`` and ``B`` are then unspecified.
template <MatrixOperand AType, MatrixOperand BType, VectorOperand WType>
    requires(SameUnderlying<AType, BType> && NotComplex<AType> &&
             std::is_same_v<typename WType::ValueType, RemoveComplexT<typename AType::ValueType>>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("sygv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sygv", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sygv", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sygv", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("sygv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("sygv", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("sygv", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("sygv", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
// clang-format on
void sygv(AType *A, BType *B, WType *W, bool compute_eigenvectors = true) {
    detail::generalized_eigen("cg::sygv", A, B, W, compute_eigenvectors);
}

/// Solve ``A * V = B * V * diag(W)`` for a Hermitian ``A`` and a positive-definite ``B``.
///
/// The complex counterpart of ``sygv``: ``V^H * B * V`` is the identity and
/// ``W`` is real. Everything else is as there.
template <MatrixOperand AType, MatrixOperand BType, VectorOperand WType>
    requires(SameUnderlying<AType, BType> && Complex<AType> &&
             std::is_same_v<typename WType::ValueType, RemoveComplexT<typename AType::ValueType>>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("hegv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("hegv", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("hegv", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("hegv", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("hegv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("hegv", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("hegv", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("hegv", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
// clang-format on
void hegv(AType *A, BType *B, WType *W, bool compute_eigenvectors = true) {
    detail::generalized_eigen("cg::hegv", A, B, W, compute_eigenvectors);
}

/// Solve ``A * X = B`` in the least-squares sense, or with the smallest solution.
///
/// ``A`` is ``m`` by ``n`` with full rank. When ``m >= n`` each column of
/// ``X`` minimizes the norm of ``A * x - b``; when ``m < n`` it is the exact
/// solution of smallest norm.
///
/// As in LAPACK, ``B`` holds both the right-hand sides and the solutions, so it
/// has ``max(m, n)`` rows: the first ``m`` are the right-hand sides, and on
/// return the first ``n`` are ``X``. When ``m > n`` the squares of the
/// remaining rows sum, column by column, to the squared residual. ``B`` may be
/// rank 1 (a single right-hand side) or rank 2 (one per column). ``A`` is
/// overwritten with its factorization.
///
/// An ``A`` found rank deficient throws and leaves ``B`` untouched, both here
/// and when a captured graph replays. Only an exactly zero pivot is found.
template <MatrixOperand AType, MatrixOrVectorOperand BType>
    requires SameUnderlying<AType, BType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gels", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("gels", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void gels(AType *A, BType *B) {
    if (detail::tensor_rank(*A) != 2 || (detail::tensor_rank(*B) != 1 && detail::tensor_rank(*B) != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::gels requires A rank-2 and B rank-1 or rank-2; got {}, {}.", detail::tensor_rank(*A),
                                detail::tensor_rank(*B));
    }
    detail::refuse_shared_results("cg::gels", *A, *B);

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::gels", A, B)) {
        detail::eager_gels<T>(A->impl(), B->impl(), A->name());
    } else {
        auto const a_ref = ctx.get_slot(*A);
        auto const b_ref = ctx.get_slot(*B);
        detail::capture_gels<T>(ctx, a_ref, b_ref);
    }
    detail::forget_symmetry(*A);
}

// ─────────────────────────────────────────────────────────────────────────────
// pow / qr / svd / det into tensors the caller has, which a capture records
// ─────────────────────────────────────────────────────────────────────────────

/// Matrix power into ``out``: ``out = A^alpha`` for a symmetric or Hermitian ``A``.
///
/// The recordable form of ``pow(A, alpha)``. ``out`` has the shape of ``A``
/// and may be ``A`` itself. With a negative ``alpha``, eigenvalues whose
/// magnitude is below ``cutoff * max|eig|`` contribute nothing (``cutoff``
/// is the machine epsilon of the element type unless given); so does one
/// whose power is not a finite real number, such as the square root of a
/// negative eigenvalue.
template <MatrixOperand OutType, MatrixOperand AType>
    requires SameUnderlying<OutType, AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("pow", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void pow(OutType *out, AType const &A, double alpha, std::optional<double> cutoff = std::nullopt) {
    if (detail::tensor_rank(*out) != 2 || detail::tensor_rank(A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::pow requires rank-2 tensors.");
    }

    using T                = typename AType::ValueType;
    auto        &ctx       = CaptureContext::current();
    double const tolerance = cutoff.value_or(std::numeric_limits<RemoveComplexT<T>>::epsilon());
    if (detail::runs_eagerly(ctx, "cg::pow", out, A)) {
        detail::eager_pow<T>(out->impl(), A.impl(), alpha, tolerance);
        return;
    }
    auto const a_ref   = ctx.get_slot(A);
    auto const out_ref = ctx.get_slot(*out);
    detail::capture_pow<T>(ctx, out_ref, a_ref, alpha, tolerance);
}

/// QR decomposition into ``Q`` and ``R``: ``A = Q * R``.
///
/// The recordable form of ``qr(A)``. For an ``m`` by ``n`` matrix the shapes
/// choose the form: the thin one has ``Q`` ``m`` by ``k`` and ``R`` ``k`` by
/// ``n`` with ``k = min(m, n)``, and the full one ``Q`` ``m`` by ``m`` and
/// ``R`` ``m`` by ``n``. ``A`` is left unmodified.
template <MatrixOperand QType, MatrixOperand RType, MatrixOperand AType>
    requires SameUnderlying<QType, RType, AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void qr(QType *Q, RType *R, AType const &A) {
    if (detail::tensor_rank(*Q) != 2 || detail::tensor_rank(*R) != 2 || detail::tensor_rank(A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::qr requires rank-2 tensors.");
    }

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    detail::refuse_shared_results("cg::qr", *Q, *R);
    if (detail::runs_eagerly(ctx, "cg::qr", Q, R, A)) {
        detail::eager_qr<T>(Q->impl(), R->impl(), A.impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const q_ref = ctx.get_slot(*Q);
    auto const r_ref = ctx.get_slot(*R);
    detail::capture_qr<T>(ctx, q_ref, r_ref, a_ref);
}

/// Singular value decomposition into ``U``, ``S`` and ``Vt``: ``A = U * diag(S) * Vt``.
///
/// The recordable form of ``svd(A)``. For an ``m`` by ``n`` matrix ``S`` holds
/// ``k = min(m, n)`` real values, largest first. ``U`` is ``m`` by ``k`` or
/// ``m`` by ``m``, and ``Vt`` is ``k`` by ``n`` or ``n`` by ``n``; each shape
/// chooses the thin or the full form. ``A`` is left unmodified.
template <MatrixOperand UType, VectorOperand SType, MatrixOperand VtType, MatrixOperand AType>
    requires(SameUnderlying<UType, VtType, AType> && std::is_same_v<typename SType::ValueType, RemoveComplexT<typename AType::ValueType>>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void svd(UType *U, SType *S, VtType *Vt, AType const &A) {
    if (detail::tensor_rank(*U) != 2 || detail::tensor_rank(*S) != 1 || detail::tensor_rank(*Vt) != 2 || detail::tensor_rank(A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::svd requires a rank-1 S and rank-2 U, Vt and A.");
    }

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    detail::refuse_shared_results("cg::svd", *U, *S, *Vt);
    if (detail::runs_eagerly(ctx, "cg::svd", U, S, Vt, A)) {
        detail::eager_svd<T>(U->impl(), S->impl(), Vt->impl(), A.impl());
        return;
    }
    auto const a_ref  = ctx.get_slot(A);
    auto const u_ref  = ctx.get_slot(*U);
    auto const s_ref  = ctx.get_slot(*S);
    auto const vt_ref = ctx.get_slot(*Vt);
    detail::capture_svd<T>(ctx, u_ref, s_ref, vt_ref, a_ref);
}

/// Determinant of a square matrix into the scalar ``result``, which a replay writes.
template <MatrixOperand AType>
void det(typename AType::ValueType *result, AType const &A) {
    if (detail::tensor_rank(A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::det requires a rank-2 matrix.");
    }

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::det", A)) {
        *result = detail::eager_det<T>(A.impl());
        return;
    }
    auto const     a_ref = ctx.get_slot(A);
    TensorId const r_id  = ctx.get_or_register_scalar(result, "det_result");
    detail::capture_det<T>(ctx, r_id, a_ref, 0);
}

/// Determinant of a square matrix into the first element of ``result``.
///
/// The recordable form of ``det(A)``; ``result`` is usually a one-element
/// tensor of the element type of ``A``.
template <CoreBasicTensorConcept ResultType, MatrixOperand AType>
    requires std::is_same_v<typename ResultType::ValueType, typename AType::ValueType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("det", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// clang-format on
void det(ResultType *result, AType const &A) {
    if (result->size() < 1) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::det: result tensor must have at least one element");
    }
    if (detail::tensor_rank(A) != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::det requires a rank-2 matrix.");
    }

    using T   = typename AType::ValueType;
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::det", result, A)) {
        result->data()[0] = detail::eager_det<T>(A.impl());
        return;
    }
    auto const a_ref = ctx.get_slot(A);
    auto const r_ref = ctx.get_slot(*result);
    detail::capture_det<T>(ctx, r_ref.first, a_ref, detail::tensor_rank(*result));
}

// ─────────────────────────────────────────────────────────────────────────────
// svd: singular value decomposition (returning)
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
auto svd(AType const &A) {
    detail::reject_if_capturing("cg::svd(A) returning form cannot be used during graph capture. Use cg::svd(&U, &S, &Vt, A) instead.",
                                "cg::svd", A);
    return linear_algebra::svd(A);
}

/// Singular value decomposition (returning): ``A = U * diag(S) * Vt``.
///
/// Returns the tuple ``(U, S, Vt)``. ``S`` is real even for complex
/// inputs. ``U`` and ``Vt`` are always present, and the user can post-
/// filter for the "no vectors" case if needed. Cannot be used during
/// graph capture (returns by value); ``A`` is left unmodified.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("svd", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto svd(AType const &A) -> std::tuple<
    einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>,
    einsums::GeneralRuntimeTensor<RemoveComplexT<typename AType::ValueType>, std::allocator<RemoveComplexT<typename AType::ValueType>>>,
    einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>> {
    detail::reject_if_capturing("cg::svd(A) returning form cannot be used during graph capture. Use cg::svd(&U, &S, &Vt, A) instead.",
                                "cg::svd", A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::svd requires rank-2 input; got rank {}.", A.rank());
    }

    using T  = typename AType::ValueType;
    using R  = RemoveComplexT<T>;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;
    using RR = einsums::GeneralRuntimeTensor<R, std::allocator<R>>;

    std::size_t const m = A.dim(0), n = A.dim(1);
    RT                U("U", {m, m});
    RR                S("S", {std::min(m, n)});
    RT                Vt("Vt", {n, n});
    detail::eager_svd<T>(U.impl(), S.impl(), Vt.impl(), A.impl());
    return std::make_tuple(std::move(U), std::move(S), std::move(Vt));
}

// ─────────────────────────────────────────────────────────────────────────────
// svd_dd: SVD with divide-and-conquer (returning)
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
auto svd_dd(AType const &A, linear_algebra::Vectors job = linear_algebra::Vectors::ALL) {
    detail::reject_if_capturing("cg::svd_dd(A) returning form cannot be used during graph capture.", "cg::svd_dd", A);
    return linear_algebra::svd_dd(A, job);
}

/// Divide-and-conquer singular value decomposition (returning): ``A = U * diag(S) * Vt``.
///
/// Faster than ``svd`` for large matrices; uses LAPACK's ``gesdd`` driver.
/// Returns ``(U, S, Vt)`` like ``svd``. ``job`` controls whether the
/// singular vectors are computed (``ALL``, ``SOME``, or ``NONE``).
/// Cannot be used during graph capture (returns by value); ``A`` is left
/// unmodified.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("svd_dd", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("svd_dd", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("svd_dd", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("svd_dd", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto svd_dd(AType const &A, linear_algebra::Vectors job = linear_algebra::Vectors::ALL) -> std::tuple<
    einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>,
    einsums::GeneralRuntimeTensor<RemoveComplexT<typename AType::ValueType>, std::allocator<RemoveComplexT<typename AType::ValueType>>>,
    einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>> {
    detail::reject_if_capturing("cg::svd_dd(A) returning form cannot be used during graph capture.", "cg::svd_dd", A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::svd_dd requires rank-2 input; got rank {}.", A.rank());
    }

    using T  = typename AType::ValueType;
    using R  = RemoveComplexT<T>;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;
    using RR = einsums::GeneralRuntimeTensor<R, std::allocator<R>>;

    auto a_static = detail::to_static_matrix(A);

    auto [U_opt, S_static, Vt_opt] = linear_algebra::svd_dd(a_static, job);
    if (!U_opt || !Vt_opt) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "cg::svd_dd: SVD computation did not return U and V^T as expected.");
    }
    return std::make_tuple(RT{std::move(*U_opt)}, RR{std::move(S_static)}, RT{std::move(*Vt_opt)});
}

// ─────────────────────────────────────────────────────────────────────────────
// truncated_svd
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
auto truncated_svd(AType const &A, size_t k) {
    detail::reject_if_capturing("cg::truncated_svd(A, k) returning form cannot be used during graph capture.", "cg::truncated_svd", A);
    return linear_algebra::truncated_svd(A, k);
}

/// Rank-``k`` truncated SVD (returning): keeps the top ``k`` singular
/// triples of ``A``. Returns ``(U_k, S_k, Vt_k)`` with ``U_k`` of shape
/// ``(m, k)``, ``S_k`` of shape ``(k,)``, and ``Vt_k`` of shape ``(k, n)``.
///
/// Randomized algorithm with over-sampling factor 5, which requires
/// ``A.dim(0) >= k + 5``. Smaller inputs raise ``IndexError`` from the
/// projection step. Results are approximate; expect small drift versus a
/// full ``svd``.
///
/// Cannot be used during graph capture (returns by value); ``A`` is left
/// unmodified.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("truncated_svd", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("truncated_svd", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("truncated_svd", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("truncated_svd", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto truncated_svd(AType const &A, size_t k) -> std::tuple<
    einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>,
    einsums::GeneralRuntimeTensor<RemoveComplexT<typename AType::ValueType>, std::allocator<RemoveComplexT<typename AType::ValueType>>>,
    einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>> {
    detail::reject_if_capturing("cg::truncated_svd(A, k) returning form cannot be used during graph capture.", "cg::truncated_svd", A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::truncated_svd requires rank-2 input; got rank {}.", A.rank());
    }

    using T  = typename AType::ValueType;
    using R  = RemoveComplexT<T>;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;
    using RR = einsums::GeneralRuntimeTensor<R, std::allocator<R>>;

    auto a_static = detail::to_static_matrix(A);

    auto [U_static, S_static, Vt_static] = linear_algebra::truncated_svd(a_static, k);
    return std::make_tuple(RT{std::move(U_static)}, RR{std::move(S_static)}, RT{std::move(Vt_static)});
}

// ─────────────────────────────────────────────────────────────────────────────
// truncated_syev
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
    requires(NotComplex<AType>)
auto truncated_syev(AType const &A, size_t k) {
    detail::reject_if_capturing("cg::truncated_syev(A, k) returning form cannot be used during graph capture.", "cg::truncated_syev", A);
    return linear_algebra::truncated_syev(A, k);
}

/// Rank-``k`` truncated symmetric eigendecomposition (returning): keeps the
/// top ``k`` eigenpairs of a real symmetric ``A``. Returns
/// ``(eigenvectors, eigenvalues)`` where eigenvectors has shape ``(n, k)``
/// and eigenvalues has shape ``(k,)``.
///
/// Randomized algorithm with over-sampling factor 5, which requires
/// ``A.dim(0) >= k + 5``. Smaller inputs raise ``IndexError`` from the
/// projection step. Results are approximate top-``k`` eigenpairs; expect
/// small drift versus a full ``syev``, especially for tightly clustered
/// eigenvalues.
///
/// Cannot be used during graph capture (returns by value); ``A`` is left
/// unmodified.
template <RuntimeRankTensorConcept AType>
    requires(NotComplex<AType>)
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("truncated_syev", einsums::GeneralRuntimeTensor<float,  std::allocator<float>>)
APIARY_INSTANTIATE_AS("truncated_syev", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
// clang-format on
auto truncated_syev(AType const &A, size_t k)
    -> std::tuple<einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>,
                  einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>> {
    detail::reject_if_capturing("cg::truncated_syev(A, k) returning form cannot be used during graph capture.", "cg::truncated_syev", A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::truncated_syev requires rank-2 input; got rank {}.", A.rank());
    }

    using T  = typename AType::ValueType;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;

    auto a_static = detail::to_static_matrix(A);

    auto [V_static, W_static] = linear_algebra::truncated_syev(a_static, k);
    return std::make_tuple(RT{std::move(V_static)}, RT{std::move(W_static)});
}

// ─────────────────────────────────────────────────────────────────────────────
// qr: QR decomposition (returning)
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
auto qr(AType const &A) {
    detail::reject_if_capturing("cg::qr(A) returning form cannot be used during graph capture. Use cg::qr(&Q, &R, A) instead.", "cg::qr",
                                A);
    return linear_algebra::qr(A);
}

/// QR decomposition (returning): ``A = Q * R``.
///
/// Returns the tuple ``(Q, R)`` where ``Q`` is orthogonal (or unitary
/// for complex inputs) and ``R`` is upper-triangular. Cannot be used
/// during graph capture; ``A`` is left unmodified.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("qr", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto qr(AType const &A) -> std::tuple<einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>,
                                      einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>>> {
    detail::reject_if_capturing("cg::qr(A) returning form cannot be used during graph capture. Use cg::qr(&Q, &R, A) instead.", "cg::qr",
                                A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::qr requires rank-2 input; got rank {}.", A.rank());
    }

    using T  = typename AType::ValueType;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;

    std::size_t const m = A.dim(0), n = A.dim(1);
    RT                Q("Q", {m, m});
    RT                R("R", {m, n});
    detail::eager_qr<T>(Q.impl(), R.impl(), A.impl());
    return std::make_tuple(std::move(Q), std::move(R));
}

// ─────────────────────────────────────────────────────────────────────────────
// pow: matrix power (returning)
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
auto pow(AType const &A, typename AType::ValueType alpha,
         typename AType::ValueType cutoff = std::numeric_limits<typename AType::ValueType>::epsilon()) -> RemoveViewT<AType> {
    detail::reject_if_capturing(
        "cg::pow(A, alpha) returning form cannot be used during graph capture. Use cg::pow(&out, A, alpha) instead.", "cg::pow", A);
    return linear_algebra::pow(A, alpha, cutoff);
}

/// Matrix power: ``A^alpha`` via eigendecomposition.
///
/// Returns a freshly-allocated square matrix. ``alpha`` may be negative; an
/// optional ``cutoff`` zeros out eigenvalues whose magnitude is below
/// ``cutoff * max|eig|`` before exponentiation (guards against near-singular
/// inputs when ``alpha < 0``). Cannot be used during graph capture (returns
/// by value); ``A`` is left unmodified.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("pow", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto pow(AType const &A, double alpha, std::optional<double> cutoff = std::nullopt)
    -> einsums::GeneralRuntimeTensor<typename AType::ValueType, std::allocator<typename AType::ValueType>> {
    detail::reject_if_capturing(
        "cg::pow(A, alpha) returning form cannot be used during graph capture. Use cg::pow(&out, A, alpha) instead.", "cg::pow", A);
    if (A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::pow requires rank-2 input; got rank {}.", A.rank());
    }

    using T  = typename AType::ValueType;
    using RT = einsums::GeneralRuntimeTensor<T, std::allocator<T>>;

    RT result("pow result", {A.dim(0), A.dim(1)});
    detail::eager_pow<T>(result.impl(), A.impl(), alpha, cutoff.value_or(std::numeric_limits<RemoveComplexT<T>>::epsilon()));
    return result;
}

// ─────────────────────────────────────────────────────────────────────────────
// det: matrix determinant (returning scalar)
// ─────────────────────────────────────────────────────────────────────────────

template <MatrixConcept AType>
auto det(AType const &A) -> typename AType::ValueType {
    detail::reject_if_capturing("cg::det(A) returning scalar cannot be used during graph capture. Use cg::det(&result, A) instead.",
                                "cg::det", A);
    return linear_algebra::det(A);
}

/// Determinant of a square matrix (returning scalar).
///
/// Cannot be used during graph capture (returns by value, so there is
/// no destination slot). For complex inputs the determinant is itself
/// complex.
template <RuntimeRankTensorConcept AType>
// clang-format off
APIARY_EXPOSE
APIARY_MODULE("linalg")
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<float,                std::allocator<float>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<double,               std::allocator<double>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<std::complex<float>,  std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("det", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
auto det(AType const &A) -> typename AType::ValueType {
    detail::reject_if_capturing("cg::det(A) returning scalar cannot be used during graph capture. Use cg::det(&result, A) instead.",
                                "cg::det", A);
    if (A.rank() != 2 || A.dim(0) != A.dim(1)) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::det requires square rank-2 input; got rank {}.", A.rank());
    }

    return detail::eager_det<typename AType::ValueType>(A.impl());
}

// ═══════════════════════════════════════════════════════════════════════════
// String-based einsum API
//
// A contraction's spec is data: parsed once into index lists that live on the
// node, where optimization passes rewrite them in place.
// Supports both "ij <- ik ; kj" (arrow) and "ik;kj -> ij" (NumPy) formats.
// Single-char and multi-char indices auto-detected.
// Dispatches to DOT, GER, GEMV, GEMM, direct product, or generic fallback.
// ═══════════════════════════════════════════════════════════════════════════

namespace detail {

/// Every index name must denote ONE size wherever it appears. Checking at
/// capture (and on the eager path) puts the failure in the user's own stack
/// frame with names attached, instead of a garbage-dimension BLAS error, or
/// silent corruption, at execute time.
template <typename AType, typename BType, typename CType>
void validate_einsum_dims(ParsedEinsumSpec const &parsed, AType const &A, BType const &B, CType const &C) {
    // A handful of letters, so a flat table searched linearly: a hash map here allocated a node per
    // letter on every eager call, which for a small contraction cost more than its arithmetic.
    struct Extent {
        std::string_view letter;
        size_t           dim;
        char             who;
    };
    constexpr size_t            kInline = 24;
    std::array<Extent, kInline> inline_sizes{};
    std::vector<Extent>         spill;
    size_t                      count = 0;
    auto const                  find  = [&](std::string_view letter) -> Extent const                   *{
        for (size_t i = 0; i < std::min(count, kInline); ++i) {
            if (inline_sizes[i].letter == letter) {
                return &inline_sizes[i];
            }
        }
        for (auto const &e : spill) {
            if (e.letter == letter) {
                return &e;
            }
        }
        return nullptr;
    };

    auto scan = [&](std::vector<std::string> const &idx, auto const &t, char who) {
        size_t const rank = detail::tensor_rank(t);
        for (size_t d = 0; d < idx.size() && d < rank; d++) {
            size_t const dim = t.dim(static_cast<int>(d));
            if (Extent const *seen = find(idx[d])) {
                if (seen->dim != dim) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                            "cg::einsum: index '{}' spans {} elements in operand {} but {} in operand {} - the operand "
                                            "shapes disagree for spec '{}'",
                                            idx[d], seen->dim, seen->who, dim, who, parsed.raw);
                }
                continue;
            }
            Extent const entry{std::string_view{idx[d]}, dim, who};
            if (count < kInline) {
                inline_sizes[count] = entry;
            } else {
                spill.push_back(entry);
            }
            ++count;
        }
    };
    scan(parsed.a_indices, A, 'A');
    scan(parsed.b_indices, B, 'B');
    scan(parsed.c_indices, C, 'C');

    // A permutation operator swaps output axes, so every axis it names has to be
    // the same length. Checked here, where the letter-to-extent map already
    // exists, rather than at parse time, which sees no tensors. The parser has
    // already established that each letter is an output index appearing once.
    for (auto const &op : parsed.operators) {
        auto const letters = op.letters();
        for (std::size_t i = 1; i < letters.size(); ++i) {
            Extent const *first = find(std::string_view{letters[0]});
            Extent const *other = find(std::string_view{letters[i]});
            if (first == nullptr || other == nullptr || first->dim == other->dim) {
                continue;
            }
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::einsum: operator '{}' permutes index '{}' ({} elements) with '{}' ({} elements) - a "
                                    "permutation operator requires equal extents, for spec '{}'",
                                    op.render(), letters[0], first->dim, letters[i], other->dim, parsed.raw);
        }
    }
}

/// @p spec parsed, or std::invalid_argument carrying the parser's message.
inline ParsedEinsumSpec parse_einsum_or_throw(std::string_view spec) {
    auto parse_result = parse_einsum_spec(spec);
    if (!parse_result) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}", parse_result.error().message);
    }
    return std::move(parse_result.value());
}

/**
 * @brief @p spec parsed, from a per-thread cache of recent specs.
 *
 * A parse depends on nothing but the string, so a loop that issues the same few contractions
 * parses each once. Shared and immutable, so a holder keeps its spec alive while the cache
 * recycles the entry; a spec that fails to parse is never cached and throws as the parser says.
 *
 * @param[in] spec The einsum spec.
 * @return The parsed spec.
 * @throws std::invalid_argument When @p spec does not parse.
 */
inline std::shared_ptr<ParsedEinsumSpec const> parse_einsum_cached(std::string_view spec) {
    struct Entry {
        std::string                             text;
        std::shared_ptr<ParsedEinsumSpec const> parsed;
    };
    constexpr std::size_t                    kEntries = 16;
    thread_local std::array<Entry, kEntries> entries{};
    thread_local std::size_t                 next = 0;
    for (auto const &entry : entries) {
        if (entry.parsed != nullptr && entry.text == spec) {
            return entry.parsed;
        }
    }
    auto   parsed = std::make_shared<ParsedEinsumSpec const>(parse_einsum_or_throw(spec));
    Entry &slot   = entries[next];
    next          = (next + 1) % kEntries;
    slot.text.assign(spec);
    slot.parsed = parsed;
    return parsed;
}

/// @brief The checks of @ref check_einsum, without writing the conjugation flags into @p parsed.
///
/// For a spec shared with a cache, which must not be modified. ORs the spec's conj(...) wrappers into
/// @p conj_a and @p conj_b, and clears the flag of a real operand in both.
template <typename AType, typename BType, typename CType>
void check_einsum_shapes(ParsedEinsumSpec const &parsed, AType const &A, BType const &B, CType const &C, bool &conj_a, bool &conj_b) {
    // Each operand's rank has to match its index count. Checked for every spec, however it was built: a spec
    // that arrives as data (Python, a pass) is the common case, and a rank-3 A under "ij <- ik ; kj" otherwise
    // runs to completion reading the wrong elements.
    std::size_t const a_rank = tensor_rank(A);
    std::size_t const b_rank = tensor_rank(B);
    std::size_t const c_rank = tensor_rank(C);
    if (a_rank != parsed.a_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: operand A has rank {} but spec '{}' gives A {} indices", a_rank,
                                parsed.raw, parsed.a_indices.size());
    }
    if (b_rank != parsed.b_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: operand B has rank {} but spec '{}' gives B {} indices", b_rank,
                                parsed.raw, parsed.b_indices.size());
    }
    // Scalar-output convention: an empty C (``" <- i ; i"``) accepts a rank-0 or a rank-1 single-element tensor.
    if (parsed.c_indices.empty() ? c_rank > 1 : c_rank != parsed.c_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: operand C has rank {} but spec '{}' gives C {} indices", c_rank,
                                parsed.raw, parsed.c_indices.size());
    }

    // A ``conj(...)`` wrapper in the spec ORs with the conj_a / conj_b kwargs. Conjugating a real operand
    // is the identity, so its flag is dropped here: the recorded node and every pass that declines a
    // conjugated contraction then see the plain contraction it is.
    conj_a = IsComplexV<typename AType::ValueType> && (conj_a || parsed.conj_a);
    conj_b = IsComplexV<typename BType::ValueType> && (conj_b || parsed.conj_b);

    validate_einsum_dims(parsed, A, B, C);
}

/// The checks every cg::einsum runs on its index lists before it records or computes anything:
/// operand ranks against the spec, conjugation spelled in the spec, and one size per index name.
/// Shared by the single-type and the mixed-precision overloads and by a spec a pass hands over in
/// lists, so all of them reject the same mistakes the same way. ORs the spec's conj(...) wrappers
/// into @p conj_a and @p conj_b, and clears the flag of a real operand in both.
template <typename AType, typename BType, typename CType>
void check_einsum(ParsedEinsumSpec &parsed, AType const &A, BType const &B, CType const &C, bool &conj_a, bool &conj_b) {
    check_einsum_shapes(parsed, A, B, C, conj_a, conj_b);
    parsed.conj_a = conj_a;
    parsed.conj_b = conj_b;
}

/// @ref check_einsum on @p spec, parsed. Returns the parsed spec.
template <typename AType, typename BType, typename CType>
ParsedEinsumSpec prepare_einsum(EinsumFormatString const &spec, AType const &A, BType const &B, CType const &C, bool &conj_a,
                                bool &conj_b) {
    auto parsed = parse_einsum_or_throw(spec);
    check_einsum(parsed, A, B, C, conj_a, conj_b);
    return parsed;
}

/// cg::einsum of one element type on a spec already in index lists, for the reason
/// @ref permute_parsed gives. The string form parses its spec and comes here.
template <typename AType, typename BType, typename CType>
void einsum_parsed(ParsedEinsumSpec const &spec, typename AType::ValueType c_pf, CType *C, typename AType::ValueType ab_pf, AType const &A,
                   BType const &B, bool conj_a = false, bool conj_b = false) {
    using T = typename AType::ValueType;

    // The spec may be shared with the parse cache, so it is copied only when the effective
    // conjugation differs from what it spells, which a real operand or a plain spec never does.
    check_einsum_shapes(spec, A, B, *C, conj_a, conj_b);
    std::optional<ParsedEinsumSpec> adjusted;
    if (spec.conj_a != conj_a || spec.conj_b != conj_b) {
        adjusted.emplace(spec);
        adjusted->conj_a = conj_a;
        adjusted->conj_b = conj_b;
    }
    ParsedEinsumSpec const &parsed = adjusted ? *adjusted : spec;

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::einsum", C, A, B)) {
        WAGGLE_ZONE("einsum eager");
        // Through the library, on the operands' TensorImpls: this file compiles no einsum engine.
        dispatch::erased_string_einsum<T>(parsed, c_pf, C->impl(), ab_pf, A.impl(), B.impl(), conj_a, conj_b);
        return;
    }

    WAGGLE_ZONE("einsum capture");
    // Registering the operands is what depends on their tensor types; recording the node is done
    // in the library, on the slots and TensorImpls, so this file compiles none of it.
    auto [a_id, a_slot] = ctx.get_slot(A);
    auto [b_id, b_slot] = ctx.get_slot(B);
    auto [c_id, c_slot] = ctx.get_slot(*C);
    detail::capture_string_einsum<T>(ctx, parsed, c_pf, ab_pf, conj_a, conj_b, {a_id, a_slot, &A.impl()}, {b_id, b_slot, &B.impl()},
                                     {c_id, c_slot, &C->impl()});
}

} // namespace detail

/**
 * @brief String-based einsum with explicit prefactors.
 *
 * The spec names each operand's indices in a string:
 * @code
 * cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);     // GEMM
 * cg::einsum("ij <- ki ; kj", 0.0, &C, 1.0, A, B);     // GEMM with transposed A
 * cg::einsum("i <- ij ; j", 0.0, &y, 1.0, A, x);       // GEMV
 * cg::einsum(" <- i ; i", 0.0, &dot, 1.0, x, y);        // DOT product
 * cg::einsum("ij <- i ; j", 0.0, &C, 1.0, x, y);       // GER (outer product)
 * cg::einsum("ij <- ij ; ij", 0.0, &C, 1.0, A, B);     // Element-wise (direct product)
 * cg::einsum("mu,nu <- mu,rho ; rho,nu", 0.0, &C, 1.0, A, B);  // Multi-char indices
 * @endcode
 *
 * During graph capture, records the operation as a node. Outside capture,
 * dispatches to the appropriate BLAS routine based on the contraction pattern.
 *
 * @tparam AType First input tensor type (must satisfy BasicTensorConcept).
 * @tparam BType Second input tensor type.
 * @tparam CType Output tensor type.
 * @param[in] spec Einsum specification string.
 * @param[in] c_pf Scalar prefactor for C accumulation: C = c_pf * C + ab_pf * contract(A, B).
 * @param[in,out] C Output tensor.
 * @param[in] ab_pf Scalar prefactor for the A*B contraction.
 * @param[in] A First input tensor.
 * @param[in] B Second input tensor.
 * @param[in] conj_a Conjugate A; a no-op on a real one. ORed with a ``conj(...)`` wrapper in the spec.
 * @param[in] conj_b Conjugate B; a no-op on a real one. ORed with a ``conj(...)`` wrapper in the spec.
 */
template <BasicTensorConcept AType, BasicTensorConcept BType, BasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType> && (!detail::any_tiled_v<AType, BType, CType>)
void einsum(EinsumFormatString spec, typename AType::ValueType c_pf, CType *C, typename AType::ValueType ab_pf, AType const &A,
            BType const &B, bool conj_a = false, bool conj_b = false) {
    detail::einsum_parsed(*detail::parse_einsum_cached(spec), c_pf, C, ab_pf, A, B, conj_a, conj_b);
}

namespace detail {

/// Record a copy between a tiled view and @p copy, a tiled tensor over its extents: into the copy,
/// or, when @p into_parent, from it into the view's slices of the parent. The node reads and writes
/// whole tiled tensors and rebuilds the view from the parent and the recorded ranges at replay.
template <typename T>
void capture_tiled_view_copy(CaptureContext &ctx, TiledRuntimeTensorView<T> const &view, TiledRuntimeTensor<T> &copy, bool into_parent) {
    auto [parent_id, parent_slot] = ctx.get_slot(view.parent());
    auto [copy_id, copy_slot]     = ctx.get_slot(copy);

    TiledViewCopyDescriptor desc;
    desc.ranges      = ranges_of(view);
    desc.into_parent = into_parent;

    auto executor = [ranges = desc.ranges, into_parent, parent_slot, copy_slot]() {
        WAGGLE_ZONE("tiled view copy");
        auto                     &parent = *static_cast<TiledRuntimeTensor<T> *>(parent_slot->ptr);
        auto                     &copy   = *static_cast<TiledRuntimeTensor<T> *>(copy_slot->ptr);
        TiledRuntimeTensorView<T> view(parent, index_spaces_of(ranges), parent.name() + " (view)");
        if (into_parent) {
            tiled_view_copy_out(copy, view);
        } else {
            tiled_view_copy_in(view, copy);
        }
    };
    auto label = fmt::format("tiled view copy: {} {} {}", view.parent().name(), into_parent ? "<-" : "->", copy.name());
    // Copying out writes only the view's sub-blocks of the parent, so it reads it: the destination,
    // listed last.
    std::vector<TensorId> inputs  = into_parent ? std::vector<TensorId>{copy_id, parent_id} : std::vector<TensorId>{parent_id};
    std::vector<TensorId> outputs = {into_parent ? parent_id : copy_id};
    ctx.record(OpKind::Custom, std::move(label), std::move(inputs), std::move(outputs), std::move(executor), std::move(desc));
}

/// The tensor a captured contraction reads for the input view @p view: the copy an earlier node of
/// this graph made of the same slices, when neither the parent nor that copy has been written since,
/// or else a new copy. Two views naming one block, as ERI[o, o, v, v] read under two names does, then
/// cost one copy per replay instead of two. "Written" is judged by buffer, through each node's
/// effective outputs, so a write inside a loop or through an alias counts.
template <typename T>
TiledRuntimeTensor<T> const &capture_tiled_view_input(CaptureContext &ctx, Graph &graph, TiledRuntimeTensorView<T> const &view,
                                                      char const *role) {
    TensorId const parent_id  = ctx.get_slot(view.parent()).first;
    TensorId const parent_buf = graph.buffer_of(parent_id);
    auto const     ranges     = ranges_of(view);
    auto const    &nodes      = graph.nodes();
    for (size_t i = nodes.size(); i-- > 0;) {
        auto const &node = nodes[i];
        auto const *copy = node.op_data.get_if<TiledViewCopyDescriptor>();
        if (copy == nullptr || copy->into_parent || node.inputs.size() != 1 || node.inputs[0] != parent_id || node.outputs.size() != 1 ||
            copy->ranges != ranges) {
            continue;
        }
        TensorId const copy_id  = node.outputs[0];
        TensorId const copy_buf = graph.buffer_of(copy_id);
        bool           written  = false;
        for (size_t j = i + 1; j < nodes.size() && !written; ++j) {
            for (TensorId const out : graph.effective_io(nodes[j]).second) {
                TensorId const buf = graph.buffer_of(out);
                written            = written || buf == parent_buf || buf == copy_buf;
            }
        }
        if (!written) {
            return *static_cast<TiledRuntimeTensor<T> const *>(graph.live_tensor_ptr(copy_id));
        }
        break; // the latest copy of these slices is stale, and any earlier one is older still
    }
    auto &copy = graph.declare_zero_tiled_tensor<T>(fmt::format("{} [view copy, {}]", view.parent().name(), role), view.tile_sizes(),
                                                    /*intermediate=*/true);
    capture_tiled_view_copy<T>(ctx, view, copy, /*into_parent=*/false);
    return copy;
}

} // namespace detail

namespace detail {

/**
 * @brief The all-tiled einsum on a parsed spec: what cg::einsum runs once it has parsed and checked
 *        its spec, and what it calls again for the pieces it splits a call into.
 *
 * A spec with permutation operators is split here, eager or captured, into the contraction without
 * them, written into a tiled temporary shaped like C, and one signed tiled permute per term of the
 * expansion from that temporary into C, the first carrying @p c_pf. That is the dense engine's
 * expansion, and every piece it records is one TiledExpansion already lowers. Each permute creates
 * C's tile at the permuted coordinate, so C ends with the tiles every term reaches.
 */
template <typename T, typename AType, typename BType, typename CType>
void tiled_einsum_parsed(ParsedEinsumSpec const &parsed, T c_pf, CType *C, T ab_pf, AType const &A, BType const &B) {
    constexpr bool c_view = std::is_same_v<CType, TiledRuntimeTensorView<T>>;
    constexpr bool any_view =
        std::is_same_v<AType, TiledRuntimeTensorView<T>> || std::is_same_v<BType, TiledRuntimeTensorView<T>> || c_view;

    if (parsed.c_indices.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::einsum (tiled) '{}': a full reduction has no tiles to write; pass a dense one-element tensor as the "
                                "output",
                                parsed.raw);
    }

    auto &ctx = CaptureContext::current();

    if (!parsed.operators.empty()) {
        if constexpr (c_view) {
            // The permutes write whole tiled tensors, so a view output gets a whole stand-in: its
            // slices copied in, the operator applied to the stand-in, and the stand-in copied back.
            // Copied in whatever c_pf is, so a tile no term reaches is still scaled, as the view's
            // own slices are by a call without an operator.
            if (!ctx.is_capturing()) {
                TiledRuntimeTensor<T> c(fmt::format("{} [view copy, C]", C->parent().name()), C->tile_sizes());
                tiled_view_copy_in(*C, c);
                tiled_einsum_parsed(parsed, c_pf, &c, ab_pf, A, B);
                tiled_view_copy_out(c, *C);
                return;
            }
            Graph &graph = *ctx.graph();
            auto  &c     = graph.declare_zero_tiled_tensor<T>(fmt::format("{} [view copy, C]", C->parent().name()), C->tile_sizes(),
                                                              /*intermediate=*/true);
            capture_tiled_view_copy<T>(ctx, *C, c, /*into_parent=*/false);
            tiled_einsum_parsed(parsed, c_pf, &c, ab_pf, A, B);
            capture_tiled_view_copy<T>(ctx, *C, c, /*into_parent=*/true);
            return;
        } else {
            ParsedEinsumSpec base = parsed;
            base.operators.clear();

            // c_pf = 0: the contraction is the temporary's whole content, so the permutes below are
            // the only writes to C.
            auto const run = [&](TiledRuntimeTensor<T> &temp) {
                tiled_einsum_parsed(base, T{0}, &temp, ab_pf, A, B);

                auto const        terms = expand_permutation_operators(parsed.c_indices, parsed.operators);
                ParsedPermuteSpec term_spec;
                term_spec.a_indices = parsed.c_indices; // the temporary carries C's letters in C's order
                term_spec.raw       = parsed.raw;
                // ab_pf was applied by the contraction, so a term carries only its sign.
                for (std::size_t t = 0; t < terms.size(); ++t) {
                    term_spec.c_indices = terms[t].c_indices;
                    permute_parsed(term_spec, t == 0 ? c_pf : T{1}, C, static_cast<T>(terms[t].sign), temp);
                }
            };
            auto const name = fmt::format("{} [permutation operator temporary]", C->name());
            if (ctx.is_capturing()) {
                run(ctx.graph()->declare_zero_tiled_tensor<T>(name, C->tile_sizes(), /*intermediate=*/true));
            } else {
                TiledRuntimeTensor<T> temp(name, C->tile_sizes());
                run(temp);
            }
            return;
        }
    }

    if constexpr (any_view) {
        if (!ctx.is_capturing()) {
            WAGGLE_ZONE("einsum eager");
            detail::tiled_runtime_einsum<T>(parsed, c_pf, C, ab_pf, A, B);
            return;
        }
        // Captured, a view becomes a copy: an input's slices are copied into a graph-owned tiled
        // tensor of its extents, and an output is contracted into one and copied back into its
        // parent's slices. The graph then sees only whole tiled tensors (see TiledViewCopyDescriptor).
        Graph &graph   = *ctx.graph();
        auto   copy_of = [&](TiledRuntimeTensorView<T> const &view, char const *role) -> TiledRuntimeTensor<T>   &{
            return graph.declare_zero_tiled_tensor<T>(fmt::format("{} [view copy, {}]", view.parent().name(), role), view.tile_sizes(),
                                                      /*intermediate=*/true);
        };
        auto as_tensor = [&](auto const &X, char const *role) -> TiledRuntimeTensor<T> const & {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(X)>, TiledRuntimeTensorView<T>>) {
                return detail::capture_tiled_view_input<T>(ctx, graph, X, role);
            } else {
                return X;
            }
        };
        TiledRuntimeTensor<T> const &a = as_tensor(A, "A");
        TiledRuntimeTensor<T> const &b = as_tensor(B, "B");
        if constexpr (c_view) {
            // Copied in whatever c_pf is: the eager call scales the view's slice of every tile its
            // parent stores, zeroing it when c_pf is 0, and the copy must hold those tiles for the
            // contraction to scale them and the copy back to write them.
            auto &c = copy_of(*C, "C");
            detail::capture_tiled_view_copy<T>(ctx, *C, c, /*into_parent=*/false);
            tiled_einsum_parsed(parsed, c_pf, &c, ab_pf, a, b);
            detail::capture_tiled_view_copy<T>(ctx, *C, c, /*into_parent=*/true);
        } else {
            tiled_einsum_parsed(parsed, c_pf, C, ab_pf, a, b);
        }
        return;
    } else {
        if (detail::runs_eagerly(ctx, "cg::einsum", C, A, B)) {
            WAGGLE_ZONE("einsum eager");
            detail::tiled_runtime_einsum<T>(parsed, c_pf, C, ab_pf, A, B);
            return;
        }

        WAGGLE_ZONE("einsum capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [b_id, b_slot] = ctx.get_slot(B);
        auto [c_id, c_slot] = ctx.get_slot(*C);

        EinsumParams const  params{.c_pf = c_pf, .ab_pf = ab_pf};
        EinsumIndices const indices{.spec = parsed, .link_indices = {}};

        auto label = fmt::format("tiled einsum: C[{}] = A[{}] * B[{}]", fmt::join(parsed.c_indices, ","), fmt::join(parsed.a_indices, ","),
                                 fmt::join(parsed.b_indices, ","));

        // Per tile, not priced: in a graph the lowering is TiledExpansion's to choose, and this opaque
        // node is what runs when it declines, the reference its lowerings reproduce exactly.
        auto executor = [indices, params, a_slot, b_slot, c_slot]() {
            WAGGLE_ZONE("einsum execute");
            detail::tiled_runtime_einsum<T>(indices.spec, as<T>(params.c_pf), static_cast<CType *>(c_slot->ptr), as<T>(params.ab_pf),
                                            *static_cast<AType const *>(a_slot->ptr), *static_cast<BType const *>(b_slot->ptr),
                                            detail::TiledLowering::PerTile);
        };

        // OpKind::Custom on purpose: the node participates in dependency ordering and
        // lifecycle, but stays invisible to the einsum-rewriting passes (contraction
        // planning, GEMM batching, stream fusion), which would otherwise synthesize
        // *dense* intermediates for operands that have no single buffer.
        //
        // It DOES carry a TiledEinsumDescriptor holding the indices and prefactors
        // the executor runs with, so a pass that explicitly asks for a tiled einsum
        // can inspect it -- the tile-expansion pass needs the spec and the
        // prefactors, and a bare closure hides both. The descriptor type is distinct
        // from EinsumDescriptor precisely so that no dense-einsum pass picks it up.
        TiledEinsumDescriptor tdesc;
        tdesc.indices = indices;
        tdesc.params  = params;
        ctx.record(OpKind::Custom, std::move(label), {a_id, b_id}, {c_id}, std::move(executor), std::move(tdesc));
    }
}

} // namespace detail

/**
 * @brief Tiled einsum: einsum over TiledRuntimeTensor operands, or views of them.
 *
 * Selected when every operand is tiled. Composes dense per-tile contractions over the
 * stored tile pairs (see detail::tiled_runtime_einsum). A full reduction, with no output
 * letters, takes the overload with a dense one-element output instead. Permutation
 * operators in the spec expand as on dense operands (see detail::tiled_einsum_parsed).
 * Each operand may be a TiledRuntimeTensorView, such as ``ERI[v, v, v, v]`` over
 * irrep-blocked integrals. Captured, a view operand is recorded as a copy of its
 * slices into a graph-owned tiled tensor and a view output as a contraction into
 * one copied back into its parent (see TiledViewCopyDescriptor). A captured
 * contraction is recorded as a single opaque
 * ``Custom`` node so the einsum-rewriting passes don't try to synthesize dense
 * intermediates for it.
 */
template <TiledTensorConcept AType, TiledTensorConcept BType, TiledTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>
void einsum(EinsumFormatString spec, typename AType::ValueType c_pf, CType *C, typename AType::ValueType ab_pf, AType const &A,
            BType const &B, bool conj_a = false, bool conj_b = false) {
    using T = typename AType::ValueType;
    if (conj_a || conj_b) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: conjugation (conj_a/conj_b) is not yet supported for tiled operands");
    }
    static_assert(TiledTensorConcept<AType> && TiledTensorConcept<BType> && TiledTensorConcept<CType>,
                  "cg::einsum with a tiled operand requires all of A, B, C to be TiledRuntimeTensor or "
                  "TiledRuntimeTensorView, except a full reduction, which writes a dense one-element C");

    auto const  parsed_ptr = detail::parse_einsum_cached(static_cast<std::string_view>(spec));
    auto const &parsed     = *parsed_ptr;
    if (parsed.conj_a || parsed.conj_b) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::einsum: conjugation (conj(...) in the spec) is not yet supported for tiled operands");
    }
    detail::tiled_einsum_parsed<T>(parsed, c_pf, C, ab_pf, A, B);
}

/**
 * @brief Tiled full reduction into a dense one-element output.
 *
 * @code
 * cg::einsum("<- a,b,i,j ; i,j,a,b", 0.0, &E, 1.0, T2, ERI);  // E a one-element dense tensor
 * @endcode
 *
 * The one mix of tiled and dense operands einsum accepts: A and B tiled (or views of tiled tensors),
 * no output letters, and C a dense tensor of one element. It computes
 * ``C = c_pf C + ab_pf sum over pairs of tiles of contract(A tile, B tile)``, pairing a tile of A with
 * every tile of B at the same grid position on the letters they share, so the operands may list their
 * letters in different orders and neither is permuted. @p c_pf applies once, also when no pair of
 * tiles exists. See detail::tiled_runtime_reduction.
 *
 * Captured, it is recorded as one ``Custom`` node carrying a @ref TiledEinsumDescriptor, which
 * TiledExpansion lowers into a single reduction over the pairs' tile ids; a view operand is first
 * copied into a graph-owned tiled tensor, as for the all-tiled einsum.
 *
 * @throws std::invalid_argument If the spec has output letters, conjugates an operand, or C does not
 * hold one element, or if a letter's tile partition differs between the places it appears.
 *
 * @versionadded{2.0.0}
 */
template <TiledTensorConcept AType, TiledTensorConcept BType, BasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType> && (!TiledTensorConcept<CType>)
void einsum(EinsumFormatString spec, typename AType::ValueType c_pf, CType *C, typename AType::ValueType ab_pf, AType const &A,
            BType const &B, bool conj_a = false, bool conj_b = false) {
    using T = typename AType::ValueType;

    auto const  parsed_ptr = detail::parse_einsum_cached(static_cast<std::string_view>(spec));
    auto const &parsed     = *parsed_ptr;
    if (conj_a || conj_b || parsed.conj_a || parsed.conj_b) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum: conjugation is not yet supported for tiled operands");
    }
    if (!parsed.c_indices.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::einsum '{}': tiled operands take a dense output only for a full reduction (no output letters); "
                                "make the output tiled",
                                parsed.raw);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::einsum", C, A, B)) {
        WAGGLE_ZONE("einsum eager");
        detail::tiled_runtime_reduction<T>(parsed, c_pf, C, ab_pf, A, B);
        return;
    }

    constexpr bool any_view = std::is_same_v<AType, TiledRuntimeTensorView<T>> || std::is_same_v<BType, TiledRuntimeTensorView<T>>;
    if constexpr (any_view) {
        // As in the all-tiled einsum: a view input becomes a copy of its slices into a graph-owned
        // tiled tensor, so the graph holds only whole tiled tensors.
        Graph     &graph     = *ctx.graph();
        auto const as_tensor = [&](auto const &X, char const *role) -> TiledRuntimeTensor<T> const & {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(X)>, TiledRuntimeTensorView<T>>) {
                return detail::capture_tiled_view_input<T>(ctx, graph, X, role);
            } else {
                return X;
            }
        };
        einsum(spec, c_pf, C, ab_pf, as_tensor(A, "A"), as_tensor(B, "B"));
        return;
    } else {
        if (C->impl().size() != 1) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::einsum '{}': the output of a full reduction must hold one element, not {}",
                                    parsed.raw, C->impl().size());
        }
        if (auto const bad = detail::misaligned_reduction_letter(parsed.a_indices, A.tile_sizes(), parsed.b_indices, B.tile_sizes());
            !bad.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "cg::einsum (tiled) '{}': index '{}' does not carry one tile partition everywhere it appears; aligned "
                                    "tile partitions are required",
                                    parsed.raw, bad);
        }

        WAGGLE_ZONE("einsum capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [b_id, b_slot] = ctx.get_slot(B);
        auto [c_id, c_slot] = ctx.get_slot(*C);

        EinsumParams const  params{.c_pf = c_pf, .ab_pf = ab_pf};
        EinsumIndices const indices{.spec = parsed, .link_indices = {}};

        auto label = fmt::format("tiled reduction: C = A[{}] * B[{}]", fmt::join(parsed.a_indices, ","), fmt::join(parsed.b_indices, ","));

        // The reference TiledExpansion's lowering reproduces, and what runs when it declines.
        auto executor = [indices, params, a_slot, b_slot, c_slot]() {
            WAGGLE_ZONE("einsum execute");
            detail::tiled_runtime_reduction<T>(indices.spec, as<T>(params.c_pf), static_cast<CType *>(c_slot->ptr), as<T>(params.ab_pf),
                                               *static_cast<AType const *>(a_slot->ptr), *static_cast<BType const *>(b_slot->ptr));
        };

        // Custom with a TiledEinsumDescriptor for the reason the all-tiled einsum gives: no dense
        // einsum pass may read it as a contraction of single buffers, and TiledExpansion needs the
        // spec and the prefactors. The empty output index list is what marks it a reduction.
        TiledEinsumDescriptor tdesc;
        tdesc.indices = indices;
        tdesc.params  = params;
        ctx.record(OpKind::Custom, std::move(label), {a_id, b_id}, {c_id}, std::move(executor), std::move(tdesc));
    }
}

/**
 * @brief String-based einsum with default prefactors (c_pf=0, ab_pf=1).
 *
 * String literals are validated at compile time. For runtime strings,
 * use `EinsumFormatString(string_view)` explicitly.
 *
 * @code
 * cg::einsum("ij <- ik ; kj", &C, A, B);  // Compile-time validated
 *
 * std::string spec = build_spec();
 * cg::einsum(EinsumFormatString(spec), &C, A, B);  // Runtime string
 * @endcode
 */
template <BasicTensorConcept AType, BasicTensorConcept BType, BasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>
void einsum(EinsumFormatString spec, CType *C, AType const &A, BType const &B) {
    using T = typename AType::ValueType;
    einsum(spec, T{0}, C, T{1}, A, B);
}

/// Default-prefactor tiled einsum (delegates to the tiled prefactor overload).
template <TiledTensorConcept AType, TiledTensorConcept BType, TiledTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>
void einsum(EinsumFormatString spec, CType *C, AType const &A, BType const &B) {
    using T = typename AType::ValueType;
    einsum(spec, T{0}, C, T{1}, A, B);
}

/// Default-prefactor tiled full reduction into a dense one-element output (delegates to the prefactor overload).
template <TiledTensorConcept AType, TiledTensorConcept BType, BasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType> && (!TiledTensorConcept<CType>)
void einsum(EinsumFormatString spec, CType *C, AType const &A, BType const &B) {
    using T = typename AType::ValueType;
    einsum(spec, T{0}, C, T{1}, A, B);
}

/**
 * @brief Graph-aware einsum whose operands do not all share one element type.
 *
 * @code
 * cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);  // C double, A float, B complex<double>...
 * @endcode
 *
 * The products and the sum are formed in the type promoted from A and B, complex if either is and
 * at the wider of their precisions, and the result is rounded to C's type. Precision may narrow; a
 * complex result cannot be stored in a real C, and that does not compile. No BLAS or PackedGemm
 * routine takes mixed types, so these contractions always run the generic loop. Permutation
 * operators in the spec are not supported for them.
 *
 * @param spec The contraction, as for the single-type einsum.
 * @param c_pf Scale applied to C, in C's type.
 * @param C The output.
 * @param ab_pf Scale applied to the contraction, in the promoted type.
 * @param A,B The inputs.
 * @param conj_a,conj_b Conjugate an input; a no-op on a real one.
 *
 * @versionadded{2.0.0}
 */
template <BasicTensorConcept AType, BasicTensorConcept BType, BasicTensorConcept CType>
    requires detail::EinsumElement<typename AType::ValueType> && detail::EinsumElement<typename BType::ValueType> &&
             detail::EinsumElement<typename CType::ValueType> &&
             (!(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
                std::is_same_v<typename AType::ValueType, typename CType::ValueType>)) &&
             (!detail::any_tiled_v<AType, BType, CType>)
void einsum(EinsumFormatString spec, typename CType::ValueType c_pf, CType *C,
            detail::PromoteT<typename AType::ValueType, typename BType::ValueType> ab_pf, AType const &A, BType const &B,
            bool conj_a = false, bool conj_b = false) {
    static_assert(detail::storable_v<detail::PromoteT<typename AType::ValueType, typename BType::ValueType>, typename CType::ValueType>,
                  "cg::einsum: a complex operand makes the contraction complex, and a real output cannot hold it; make the output "
                  "complex");
    auto parsed = detail::prepare_einsum(spec, A, B, *C, conj_a, conj_b);

    if (!parsed.operators.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::einsum '{}': permutation operators are not supported when the operands' element types differ",
                                parsed.raw);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::einsum", C, A, B)) {
        WAGGLE_ZONE("einsum eager (mixed precision)");
        dispatch::erased_mixed_string_einsum<typename CType::ValueType, typename AType::ValueType, typename BType::ValueType>(
            parsed, c_pf, C->impl(), ab_pf, A.impl(), B.impl(), conj_a, conj_b);
        return;
    }

    // Captured as an ordinary einsum node: the same params, index state and index-space binding as
    // a single-type capture. What it leaves out is every fast path, the GEMM hint and the batched
    // GEMM recordings, since none of them takes mixed types. The executor reads each operand's
    // element type from its accessor and runs the mixed-precision generic loop.
    WAGGLE_ZONE("einsum capture (mixed precision)");
    auto [a_id, a_slot] = ctx.get_slot(A);
    auto [b_id, b_slot] = ctx.get_slot(B);
    auto [c_id, c_slot] = ctx.get_slot(*C);
    detail::capture_mixed_string_einsum<typename CType::ValueType, typename AType::ValueType, typename BType::ValueType>(
        ctx, parsed, c_pf, ab_pf, conj_a, conj_b, {a_id, a_slot, &A.impl()}, {b_id, b_slot, &B.impl()}, {c_id, c_slot, &C->impl()});
}

/// Mixed-precision einsum with the default prefactors: C is overwritten with the contraction.
///
/// @versionadded{2.0.0}
template <BasicTensorConcept AType, BasicTensorConcept BType, BasicTensorConcept CType>
    requires detail::EinsumElement<typename AType::ValueType> && detail::EinsumElement<typename BType::ValueType> &&
             detail::EinsumElement<typename CType::ValueType> &&
             (!(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
                std::is_same_v<typename AType::ValueType, typename CType::ValueType>)) &&
             (!detail::any_tiled_v<AType, BType, CType>)
void einsum(EinsumFormatString spec, CType *C, AType const &A, BType const &B) {
    using TR = detail::PromoteT<typename AType::ValueType, typename BType::ValueType>;
    einsum(spec, typename CType::ValueType{0}, C, TR{1}, A, B);
}

/// Graph-aware einsum: contract A and B according to ``spec``.
///
/// ``spec`` is a string of the form ``"<output> <- <a> ; <b>"``; e.g.
/// ``"ij <- ik ; kj"`` (matrix multiply), ``"i <- ij ; j"`` (matrix-
/// vector), ``" <- i ; i"`` (dot product). ``c_pf`` and ``ab_pf``
/// default to 0 and 1, giving ``C = A op B``, but can be set to
/// accumulate (``c_pf=1``) or scale.
///
/// Complex prefactors are fully supported for complex dtypes:
/// the einsum node's live params and its descriptor store PrefactorScalar (a
/// variant covering float/double/complex<float>/complex<double>), so a
/// complex ``c_pf``/``ab_pf`` round-trips through capture and replay
/// without narrowing.
///
/// ``conj_a`` / ``conj_b`` conjugate A / B inside the contraction for complex
/// dtypes, and are a no-op for real. They conjugate only the elements. A
/// conjugate-transpose is the conj flag combined with transposed index placement
/// in the spec, just like any transpose in einsum. To compute ``C = A^H @ B``,
/// store A as ``(k, i)`` so its row index k is the one contracted:
/// @code
/// // (A^H @ B)[i,j] = sum_k conj(A[k,i]) * B[k,j]
/// einsum("ij <- ki ; kj", C, A, B, conj_a=True);   // A^H @ B
/// einsum("ij <- ik ; jk", C, A, B, conj_b=True);   // A @ B^H
/// einsum("ij <- ik ; kj", C, A, B, conj_a=True);   // conj(A) @ B  (no transpose)
/// @endcode
/// Equivalently, wrap an operand in ``conj(...)`` directly in the spec; it ORs
/// with the kwargs, so ``einsum("ij <- conj(ki) ; kj", C, A, B)`` is also A^H @ B.
/// Native for GEMM-shaped contractions via PackedGemm, with no operand copy. The
/// generic loop conjugates per element otherwise. Not supported for tiled operands.
template <TensorConcept AType, TensorConcept BType, TensorConcept CType>
    requires(std::is_same_v<typename AType::ValueType, typename BType::ValueType> &&
             std::is_same_v<typename AType::ValueType, typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
// All 8 combinations of (A, B, C) x (owning, view), per dtype. Same-dtype
// across operands is enforced by the requires clause above. Plus the all-tiled
// case (TiledRuntimeTensor), TensorConcept (not BasicTensorConcept) so a tiled
// operand is admitted; the body's einsum() dispatches to the tiled tile-walk.
//
// float: OOO/OOV/OVO/OVV/VOO/VOV/VVO/VVV in (A, B, C) order, the template parameters' order
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>,                          einsums::RuntimeTensorView<float>)
// double
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>,                          einsums::RuntimeTensorView<double>)
// complex<float>
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>,                                            einsums::RuntimeTensorView<std::complex<float>>)
// complex<double>
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>,                                          einsums::RuntimeTensorView<std::complex<double>>)
// all-tiled (TiledRuntimeTensor), per dtype
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
// tiled with views (TiledRuntimeTensorView, e.g. ERI[v, v, v, v]): the other 7 of the 8
// (A, B, C) x (tensor, view) combinations, per dtype. Eager only for now.
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>)
// a full reduction of tiled A and B into a dense one-element C, per dtype (A, B, C order)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
void einsum_python(std::string const &spec, CType *C, AType const &A, BType const &B,
                   typename CType::ValueType c_pf  = typename CType::ValueType{0},
                   typename AType::ValueType ab_pf = typename AType::ValueType{1}, bool conj_a = false, bool conj_b = false) {
    einsum(EinsumFormatString(std::string_view{spec}), c_pf, C, ab_pf, A, B, conj_a, conj_b);
}

// ─────────────────────────────────────────────────────────────────────────────
// one-operand einsum: diagonals, traces, partial traces, axis sums
// ─────────────────────────────────────────────────────────────────────────────

namespace detail {

/// @p spec parsed as a one-operand einsum, or std::invalid_argument carrying the parser's message.
inline ParsedUnaryEinsumSpec parse_unary_einsum_or_throw(std::string_view spec) {
    auto parse_result = parse_unary_einsum_spec(spec);
    if (!parse_result) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}", parse_result.error().message);
    }
    return std::move(parse_result.value());
}

/// Check @p C and @p A against @p parsed: each rank against its index count, and every axis a
/// letter names against the one extent that letter has.
template <typename AType, typename CType>
void check_unary_einsum(ParsedUnaryEinsumSpec const &parsed, AType const &A, CType const &C) {
    if (tensor_rank(A) != parsed.a_indices.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::einsum '{}': the operand has rank {} but the spec names {} indices", parsed.raw,
                                tensor_rank(A), parsed.a_indices.size());
    }
    // A scalar output may be a rank-0 tensor or a one-element rank-1 one, as for the two-operand einsum.
    bool const scalar_sink = parsed.c_indices.empty() && tensor_rank(C) == 1 && C.dim(0) == 1;
    if (tensor_rank(C) != parsed.c_indices.size() && !scalar_sink) {
        EINSUMS_THROW_EXCEPTION(RankError, "cg::einsum '{}': the output has rank {} but the spec names {} indices", parsed.raw,
                                tensor_rank(C), parsed.c_indices.size());
    }
    for (std::size_t p = 0; p < parsed.a_indices.size(); ++p) {
        for (std::size_t q = p + 1; q < parsed.a_indices.size(); ++q) {
            if (parsed.a_indices[p] == parsed.a_indices[q] && A.dim(p) != A.dim(q)) {
                EINSUMS_THROW_EXCEPTION(DimensionError,
                                        "cg::einsum '{}': index '{}' has extent {} on axis {} of the operand and {} on axis {}", parsed.raw,
                                        parsed.a_indices[p], A.dim(p), p, A.dim(q), q);
            }
        }
    }
    for (std::size_t k = 0; k < parsed.c_indices.size(); ++k) {
        auto const p = static_cast<std::size_t>(std::ranges::find(parsed.a_indices, parsed.c_indices[k]) - parsed.a_indices.begin());
        if (C.dim(k) != A.dim(p)) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "cg::einsum '{}': index '{}' has extent {} in the output and {} in the operand",
                                    parsed.raw, parsed.c_indices[k], C.dim(k), A.dim(p));
        }
    }
}

} // namespace detail

/**
 * @brief Graph-aware einsum over ONE operand: a diagonal, trace, partial trace or axis sum.
 *
 * ``C = c_pf * C + a_pf * einsum(A)``. A letter repeated in A's indices walks those axes
 * together, and a letter of A absent from C is summed:
 * @code
 * cg::einsum("i,j <- i,j,i,j", 0.0, &D, 1.0, X);  // D(i,j) = X(i,j,i,j), numpy "ijij->ij"
 * cg::einsum("i,j <- i,j,j,i", 0.0, &E, 1.0, X);  // E(i,j) = X(i,j,j,i), numpy "ijji->ij"
 * cg::einsum("p,q <- p,i,q,i", 0.0, &J, 1.0, G);  // J(p,q) = sum_i G(p,i,q,i), numpy "piqi->pq"
 * cg::einsum(" <- i,i", 0.0, &t, 1.0, M);         // the trace of M, into a rank-0 t
 * @endcode
 *
 * Each output element is summed by one thread, in a fixed order, so the result does not depend
 * on the thread count. With @p c_pf zero, C is overwritten without being read. A zero extent in C
 * makes the call a no-op; a zero extent on a summed letter makes every sum zero, so C is scaled
 * by @p c_pf exactly once. Recorded as an @ref OpKind::UnaryEinsum node under capture.
 *
 * @param[in]     spec   ``"<output> <- <operand>"``, with no ``;``. The operand may be wrapped in
 *                       ``conj(...)``. Permutation operators are not supported here.
 * @param[in]     c_pf   Prefactor on C.
 * @param[in,out] C      The output; its letters are distinct and each appears in A. A scalar output
 *                       may be a rank-0 tensor or a one-element rank-1 one.
 * @param[in]     a_pf   Prefactor on the reduced operand.
 * @param[in]     A      The operand.
 * @param[in]     conj_a Conjugate A; a no-op on a real one. ORed with a ``conj(...)`` wrapper.
 * @throws std::invalid_argument When the spec is malformed, or when C provably overlaps A
 *         without the spec being the identity on the same layout.
 * @throws RankError When a rank differs from its index count.
 * @throws DimensionError When the axes a letter names disagree on its extent.
 * @versionadded{2.0.0}
 */
template <BasicTensorConcept AType, BasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename CType::ValueType> &&
             (!TiledTensorConcept<AType> && !TiledTensorConcept<CType>)
void einsum(UnaryEinsumFormatString spec, typename AType::ValueType c_pf, CType *C, typename AType::ValueType a_pf, AType const &A,
            bool conj_a = false) {
    using T                      = typename AType::ValueType;
    ParsedUnaryEinsumSpec parsed = detail::parse_unary_einsum_or_throw(spec);
    parsed.conj_a                = IsComplexV<T> && (parsed.conj_a || conj_a);
    detail::check_unary_einsum(parsed, A, *C);
    // Each output element is written once, after its whole sum is read, so only an identity on the
    // very same layout may run in place; anything else would read elements it has already written.
    if (detail::provably_overlap(*C, A) && !(detail::same_layout(*C, A) && parsed.c_indices == parsed.a_indices)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "cg::einsum '{}': the output overlaps the operand; a one-operand einsum runs in place only as the "
                                "identity on the very same tensor",
                                parsed.raw);
    }

    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::einsum", C, A)) {
        detail::eager_unary_einsum<T>(parsed, c_pf, C->impl(), a_pf, A.impl());
        return;
    }
    TensorId const a_id = ctx.get_slot(A).first;
    TensorId const c_id = ctx.get_slot(*C).first;
    detail::capture_unary_einsum<T>(ctx, parsed, c_pf, a_pf, a_id, c_id, detail::tensor_rank(*C));
}

/// One-operand einsum with the default prefactors: C is overwritten with einsum(A).
/// @versionadded{2.0.0}
template <BasicTensorConcept AType, BasicTensorConcept CType>
    requires std::is_same_v<typename AType::ValueType, typename CType::ValueType> &&
             (!TiledTensorConcept<AType> && !TiledTensorConcept<CType>)
void einsum(UnaryEinsumFormatString spec, CType *C, AType const &A) {
    using T = typename AType::ValueType;
    einsum(spec, T{0}, C, T{1}, A);
}

namespace detail {

/**
 * @brief The tiled one-operand einsum on a parsed spec, eager or captured.
 *
 * Captured, a view is handled as by the two-operand tiled einsum: an input view becomes a copy of its
 * slices into a graph-owned tiled tensor, and an output view a graph-owned copy that is filled from
 * the view, written, and copied back into the parent's slices. What remains is recorded as one
 * ``Custom`` node that runs @ref tiled_runtime_unary_einsum and carries a
 * @ref TiledUnaryEinsumDescriptor, which TiledExpansion lowers into one dense one-operand einsum per
 * tile.
 */
template <typename T, typename AType, typename CType>
void tiled_unary_einsum_parsed(ParsedUnaryEinsumSpec const &parsed, T c_pf, CType *C, T a_pf, AType const &A) {
    constexpr bool a_view = std::is_same_v<AType, TiledRuntimeTensorView<T>>;
    constexpr bool c_view = std::is_same_v<CType, TiledRuntimeTensorView<T>>;

    auto &ctx = CaptureContext::current();
    if constexpr (a_view || c_view) {
        if (!ctx.is_capturing()) {
            WAGGLE_ZONE("unary einsum eager");
            tiled_runtime_unary_einsum<T>(parsed, c_pf, C, a_pf, A);
            return;
        }
        Graph                       &graph = *ctx.graph();
        TiledRuntimeTensor<T> const &a     = [&]() -> TiledRuntimeTensor<T> const     &{
            if constexpr (a_view) {
                return capture_tiled_view_input<T>(ctx, graph, A, "A");
            } else {
                return A;
            }
        }();
        if constexpr (c_view) {
            // Copied in whatever c_pf is, as for the two-operand einsum: the eager call scales the
            // view's slice of every tile its parent stores, so the copy must hold those tiles.
            auto &c = graph.declare_zero_tiled_tensor<T>(fmt::format("{} [view copy, C]", C->parent().name()), C->tile_sizes(),
                                                         /*intermediate=*/true);
            capture_tiled_view_copy<T>(ctx, *C, c, /*into_parent=*/false);
            tiled_unary_einsum_parsed<T>(parsed, c_pf, &c, a_pf, a);
            capture_tiled_view_copy<T>(ctx, *C, c, /*into_parent=*/true);
        } else {
            tiled_unary_einsum_parsed<T>(parsed, c_pf, C, a_pf, a);
        }
        return;
    } else {
        if (runs_eagerly(ctx, "cg::einsum", C, A)) {
            WAGGLE_ZONE("unary einsum eager");
            tiled_runtime_unary_einsum<T>(parsed, c_pf, C, a_pf, A);
            return;
        }

        WAGGLE_ZONE("unary einsum capture");
        auto [a_id, a_slot] = ctx.get_slot(A);
        auto [c_id, c_slot] = ctx.get_slot(*C);

        // The reference TiledExpansion's lowering reproduces, and what runs when it declines.
        auto executor = [parsed, c_pf, a_pf, a_slot, c_slot]() {
            WAGGLE_ZONE("unary einsum execute");
            tiled_runtime_unary_einsum<T>(parsed, c_pf, static_cast<CType *>(c_slot->ptr), a_pf, *static_cast<AType const *>(a_slot->ptr));
        };
        // Custom, with a TiledUnaryEinsumDescriptor rather than the dense UnaryEinsumDescriptor, for the
        // reason the two-operand tiled einsum gives: no dense pass may read it as an einsum of single
        // buffers, while TiledExpansion and DestinationRead need the spec and the prefactors. The
        // descriptor is what lists C as the trailing input when c_pf makes the node read it.
        TiledUnaryEinsumDescriptor desc;
        desc.c_prefactor = PrefactorScalar{c_pf};
        desc.a_prefactor = PrefactorScalar{a_pf};
        desc.c_indices   = parsed.c_indices;
        desc.a_indices   = parsed.a_indices;
        desc.conj_a      = parsed.conj_a;
        ctx.record(OpKind::Custom, fmt::format("tiled einsum: {}", parsed.render()), {a_id}, {c_id}, std::move(executor), std::move(desc));
    }
}

} // namespace detail

/**
 * @brief One-operand einsum over a tiled operand: a relabelling, diagonal, trace, partial trace or
 *        axis sum of a @ref TiledRuntimeTensor or a view of one.
 *
 * @code
 * cg::einsum("a,b <- i,i,a,b", 0.0, &J, 1.0, G);  // J(a,b) = sum_i G(i,i,a,b), J tiled
 * cg::einsum(" <- i,j,i,j", 0.0, &e, 1.0, G);      // e a dense rank-0 tensor
 * @endcode
 *
 * ``C = c_pf * C + a_pf * einsum(A)``, with the dense one-operand einsum's semantics applied tile by
 * tile (see detail::tiled_runtime_unary_einsum): an output tile sums every stored tile of A that
 * matches it on C's letters, a letter repeated in A reads only the tiles on that diagonal of tiles and
 * the diagonal inside each, and absent tiles are zero. Every letter must carry one tile partition
 * wherever it appears. C is tiled, or, when the spec has no output letters, a dense tensor of one
 * element. Captured, it is recorded as one ``Custom`` node carrying a @ref TiledUnaryEinsumDescriptor,
 * which TiledExpansion lowers into one dense one-operand einsum per tile of A, with a view first
 * copied into a graph-owned tiled tensor as for the two-operand tiled einsum.
 *
 * @param[in]     spec   ``"<output> <- <operand>"``, with no ``;``. The operand may be wrapped in
 *                       ``conj(...)``.
 * @param[in]     c_pf   Prefactor on C.
 * @param[in,out] C      The output: tiled, or a dense one-element tensor for a full reduction.
 * @param[in]     a_pf   Prefactor on the reduced operand.
 * @param[in]     A      The tiled operand.
 * @param[in]     conj_a Conjugate A; a no-op on a real one. ORed with a ``conj(...)`` wrapper.
 * @throws std::invalid_argument When the spec is malformed, a rank differs from its index count, a
 *         letter's tile partition differs between the places it appears, a dense C has output letters
 *         or more than one element, or C and A are the same tiled tensor.
 * @versionadded{2.0.0}
 */
template <TiledTensorConcept AType, typename CType>
    requires(TiledTensorConcept<CType> || BasicTensorConcept<CType>) && std::is_same_v<typename AType::ValueType, typename CType::ValueType>
void einsum(UnaryEinsumFormatString spec, typename AType::ValueType c_pf, CType *C, typename AType::ValueType a_pf, AType const &A,
            bool conj_a = false) {
    using T                      = typename AType::ValueType;
    ParsedUnaryEinsumSpec parsed = detail::parse_unary_einsum_or_throw(spec);
    parsed.conj_a                = IsComplexV<T> && (parsed.conj_a || conj_a);
    detail::tiled_unary_einsum_parsed<T>(parsed, c_pf, C, a_pf, A);
}

/// One-operand einsum over a tiled operand with the default prefactors: C is overwritten with einsum(A).
/// @versionadded{2.0.0}
template <TiledTensorConcept AType, typename CType>
    requires(TiledTensorConcept<CType> || BasicTensorConcept<CType>) && std::is_same_v<typename AType::ValueType, typename CType::ValueType>
void einsum(UnaryEinsumFormatString spec, CType *C, AType const &A) {
    using T = typename AType::ValueType;
    einsum(spec, T{0}, C, T{1}, A);
}

/// Graph-aware one-operand einsum, as ``einsums.einsum(spec, C, A)`` reaches it.
///
/// ``einsums.einsum`` routes here when it is given one operand; see the C++ ``cg::einsum`` with a
/// single operand for the semantics. A letter may repeat in the operand, as
/// ``einsum("i,j <- i,j,i,j", D, X)``, numpy's ``"ijij->ij"``. The operand may be tiled, a
/// ``TiledRuntimeTensor`` or a view of one; the output is then tiled too, or a dense one-element
/// tensor when the spec has no output letters, as ``einsum("<- i,j,i,j", e, G)``.
/// @versionadded{2.0.0}
template <TensorConcept AType, TensorConcept CType>
    requires(std::is_same_v<typename AType::ValueType, typename CType::ValueType>)
// clang-format off
APIARY_EXPOSE
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<float, std::allocator<float>>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<float>, einsums::RuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<double, std::allocator<double>>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<double>, einsums::RuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<std::complex<float>>, einsums::RuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>, einsums::RuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::RuntimeTensorView<std::complex<double>>, einsums::RuntimeTensorView<std::complex<double>>)
// a tiled operand (A, C order): a tiled output, or a dense one-element output for a full reduction
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<float>, einsums::TiledRuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensor<float>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<float>, einsums::TiledRuntimeTensorView<float>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<float>, einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<double>, einsums::TiledRuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensor<double>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<double>, einsums::TiledRuntimeTensorView<double>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<double>, einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensor<std::complex<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::TiledRuntimeTensorView<std::complex<float>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<std::complex<float>>, einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensor<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensor<std::complex<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::TiledRuntimeTensorView<std::complex<double>>)
APIARY_INSTANTIATE_AS("unary_einsum", einsums::TiledRuntimeTensorView<std::complex<double>>, einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
void unary_einsum_python(std::string const &spec, CType *C, AType const &A, typename CType::ValueType c_pf = typename CType::ValueType{0},
                         typename AType::ValueType a_pf = typename AType::ValueType{1}, bool conj_a = false) {
    einsum(UnaryEinsumFormatString(std::string_view{spec}), c_pf, C, a_pf, A, conj_a);
}

// ─────────────────────────────────────────────────────────────────────────────
// parallel_for: graph-capturable data-parallel loop via TaskPool
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Graph-aware parallel_for that captures into the computation graph.
///
/// During capture, records a ParallelFor node with the specified input/output
/// tensor dependencies. At execution time, delegates to TaskPool::parallel_for().
///
/// The user must declare which tensors the body reads (inputs) and writes (outputs)
/// so that the graph's topological sort can order this node correctly relative to
/// other operations.
///
/// @param name   Label for profiling and debugging.
/// @param begin  Start of the index range [begin, end).
/// @param end    End of the index range.
/// @param body   Callable with signature void(size_t index).
/// @param reads  Tensors read by the body (used for dependency tracking).
/// @param writes Tensors written by the body (used for dependency tracking).
///
/// @code
/// cg::CaptureGuard guard(graph);
/// cg::parallel_for("J_build", 0, n_pairs,
///     [&](size_t pair) { compute_integrals(pair, J_mat, K_mat); },
///     {&D_mat, &eri},    // reads
///     {&J_mat, &K_mat}   // writes
/// );
/// cg::einsum("...", &F, ...);  // Automatically ordered after J_build
/// @endcode
template <typename F, CoreBasicTensorConcept... ReadTensors, CoreBasicTensorConcept... WriteTensors>
void parallel_for(std::string name, size_t begin, size_t end, F &&body, std::tuple<ReadTensors const *...> reads,
                  std::tuple<WriteTensors *...> writes) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::parallel_for", reads, writes)) {
        WAGGLE_ZONE("parallel_for eager");
        task_pool::TaskPool::get_singleton().parallel_for(name, begin, end, std::forward<F>(body));
        return;
    }

    WAGGLE_ZONE("parallel_for capture");
    // Collect input tensor IDs
    std::vector<TensorId> input_ids;
    std::apply([&](auto *...ptrs) { (input_ids.push_back(ctx.get_or_register(*ptrs)), ...); }, reads);

    // Collect output tensor IDs
    std::vector<TensorId> output_ids;
    std::apply([&](auto *...ptrs) { (output_ids.push_back(ctx.get_or_register(*ptrs)), ...); }, writes);

    auto executor = [name, begin, end, body = std::forward<F>(body)]() mutable {
        WAGGLE_ZONE("parallel_for execute");
        task_pool::TaskPool::get_singleton().parallel_for(name, begin, end, body);
    };

    ctx.record(OpKind::ParallelFor, std::move(name), std::move(input_ids), std::move(output_ids), std::move(executor));
}

/// @brief Simplified parallel_for with variadic output tensors.
///
/// Convenience overload: all listed tensors are treated as both inputs AND outputs.
/// This is the common case for accumulation patterns where the body both reads and
/// writes the same tensors.
///
/// @code
/// cg::parallel_for("J_build", 0, n_pairs,
///     [&](size_t pair) { compute_integrals(pair); },
///     &J_mat, &K_mat   // Both read and written
/// );
/// @endcode
template <typename F, CoreBasicTensorConcept... TensorTypes>
void parallel_for(std::string name, size_t begin, size_t end, F &&body, TensorTypes *...tensors) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::parallel_for", tensors...)) {
        WAGGLE_ZONE("parallel_for eager");
        task_pool::TaskPool::get_singleton().parallel_for(name, begin, end, std::forward<F>(body));
        return;
    }

    WAGGLE_ZONE("parallel_for capture");
    // All listed tensors are both inputs and outputs
    std::vector<TensorId> tensor_ids;
    (tensor_ids.push_back(ctx.get_or_register(*tensors)), ...);

    auto executor = [name, begin, end, body = std::forward<F>(body)]() mutable {
        WAGGLE_ZONE("parallel_for execute");
        task_pool::TaskPool::get_singleton().parallel_for(name, begin, end, body);
    };

    ctx.record(OpKind::ParallelFor, std::move(name), tensor_ids, tensor_ids, std::move(executor));
}

/// @brief Graph-aware parallel_reduce that captures into the computation graph.
///
/// During capture, records a ParallelReduce node. At execution time, delegates
/// to TaskPool::parallel_reduce() and stores the result.
///
/// @code
/// double energy = 0.0;
/// cg::CaptureGuard guard(graph);
/// cg::parallel_reduce<double>("energy", 0, N, &energy,
///     []() { return 0.0; },
///     [&](size_t i, double &acc) { acc += contrib(i); },
///     [](double &g, double const &l) { g += l; },
///     &D_mat, &F_mat  // Tensors read during the reduction
/// );
/// @endcode
template <typename Acc, typename InitFactory, typename Body, typename Combiner, CoreBasicTensorConcept... TensorTypes>
void parallel_reduce(std::string name, size_t begin, size_t end, Acc *result, InitFactory &&init, Body &&body, Combiner &&combine,
                     TensorTypes *...tensors) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::parallel_reduce", tensors...)) {
        WAGGLE_ZONE("parallel_reduce eager");
        *result = task_pool::TaskPool::get_singleton().parallel_reduce<Acc>(name, begin, end, std::forward<InitFactory>(init),
                                                                            std::forward<Body>(body), std::forward<Combiner>(combine));
        return;
    }

    WAGGLE_ZONE("parallel_reduce capture");
    // Input tensors
    std::vector<TensorId> tensor_ids;
    (tensor_ids.push_back(ctx.get_or_register(*tensors)), ...);

    auto executor = [name, begin, end, result, init = std::forward<InitFactory>(init), body = std::forward<Body>(body),
                     combine = std::forward<Combiner>(combine)]() mutable {
        WAGGLE_ZONE("parallel_reduce execute");
        *result = task_pool::TaskPool::get_singleton().parallel_reduce<Acc>(name, begin, end, init, body, combine);
    };

    // Result scalar is not a tensor, so no output TensorId.
    // The input tensors establish the dependency ordering.
    ctx.record(OpKind::ParallelReduce, std::move(name), std::move(tensor_ids), {}, std::move(executor));
}

// ===========================================================================
// Custom operations and disk I/O
// ===========================================================================

/**
 * @brief Tag that declares a @ref custom operation pure.
 *
 * The graph cannot see inside a custom closure. It may read state the graph does not
 * track (a variable captured by reference, a loop parameter, a file) or act outside the
 * tensors it writes (print, store, signal), so a custom node is recorded with
 * @ref opaque_effects: it is never hoisted out of a loop, never removed because nothing
 * reads its outputs, and keeps its place relative to other custom nodes, parameter
 * writes, and disk reads and writes. Passing
 * @c cg::pure first declares that the closure reads only the tensors it lists and does
 * nothing but write the tensors it lists, which gives those optimizations back.
 *
 * @code
 * cg::custom(cg::pure, "build_fock", std::tie(ERI, D), std::tie(F), [&]() { build_fock_matrix(ERI, D, F); });
 * @endcode
 */
struct PureTag {
    explicit PureTag() = default;
};

/// @brief The @ref PureTag value: @c cg::custom(cg::pure, ...) records a pure custom node.
inline constexpr PureTag pure{};

namespace detail {

template <typename F, CoreBasicTensorConcept... Outputs>
void record_custom_outputs(NodeEffects effects, std::string label, F &&executor, Outputs *...outputs) {
    auto &ctx = CaptureContext::current();

    std::vector<TensorId> output_ids;
    (output_ids.push_back(ctx.get_or_register(*outputs)), ...);

    ctx.record(OpKind::Custom, std::move(label), {}, std::move(output_ids), std::forward<F>(executor), {}, effects);
}

template <typename F, typename... Inputs, CoreBasicTensorConcept... Outputs>
void record_custom_io(NodeEffects effects, std::string label, std::tuple<Inputs &...> inputs, std::tuple<Outputs &...> outputs,
                      F &&executor) {
    auto &ctx = CaptureContext::current();

    std::vector<TensorId> input_ids;
    std::apply([&](auto const &...ts) { (input_ids.push_back(ctx.get_or_register(ts)), ...); }, inputs);

    std::vector<TensorId> output_ids;
    std::apply([&](auto &...ts) { (output_ids.push_back(ctx.get_or_register(ts)), ...); }, outputs);

    ctx.record(OpKind::Custom, std::move(label), std::move(input_ids), std::move(output_ids), std::forward<F>(executor), {}, effects);
}

} // namespace detail

/**
 * @brief Record a custom (user-defined) operation that writes the given tensors.
 *
 * Use this for operations that have no built-in graph wrapper, such as
 * computing integrals or applying a transformation the library does not model.
 * The node declares no inputs, so use the tuple form below whenever the
 * operation reads a tensor the graph also produces.
 *
 * The node is recorded with @ref opaque_effects; see @ref PureTag for what that
 * prevents and how to declare the operation pure instead.
 *
 * @param label     Human-readable name for profiling and debugging.
 * @param executor  Lambda that performs the computation.
 * @param outputs   Tensors written by this operation.
 *
 * @code
 * cg::Graph graph("scf");
 * {
 *     cg::CaptureGuard guard(graph);
 *
 *     cg::custom("compute_ERI", [&]() { compute_two_electron_integrals(basis, ERI); }, &ERI);
 *
 *     cg::einsum("ijkl;kl->ij", 0.0, &F, 1.0, ERI, D);
 * }
 * @endcode
 */
template <typename F, CoreBasicTensorConcept... Outputs>
void custom(std::string label, F &&executor, Outputs *...outputs) {
    detail::record_custom_outputs(opaque_effects, std::move(label), std::forward<F>(executor), outputs...);
}

/**
 * @brief Record a pure custom operation that writes the given tensors.
 *
 * As the untagged form, but declared pure (see @ref PureTag): the node may be hoisted out of
 * a loop, and is removed when nothing reads the tensors it writes.
 */
template <typename F, CoreBasicTensorConcept... Outputs>
void custom(PureTag /*pure*/, std::string label, F &&executor, Outputs *...outputs) {
    detail::record_custom_outputs(NodeEffects{}, std::move(label), std::forward<F>(executor), outputs...);
}

/**
 * @brief Record a custom operation with typed input and output tensors.
 *
 * The inputs tuple may hold const or non-const references, so both
 * ``std::tie(A, B)`` and ``std::make_tuple(std::cref(A), std::cref(B))``
 * work; either way the node only reads them. Pass ``std::tuple<>{}`` for
 * an operation that writes no tensor.
 *
 * The node is recorded with @ref opaque_effects; see @ref PureTag for what that
 * prevents and how to declare the operation pure instead.
 *
 * @code
 * cg::custom("build_fock", std::tie(ERI, D), std::tie(F), [&]() { build_fock_matrix(ERI, D, F); });
 * @endcode
 */
template <typename F, typename... Inputs, CoreBasicTensorConcept... Outputs>
    requires(CoreBasicTensorConcept<std::remove_const_t<Inputs>> && ...)
void custom(std::string label, std::tuple<Inputs &...> inputs, std::tuple<Outputs &...> outputs, F &&executor) {
    detail::record_custom_io(opaque_effects, std::move(label), inputs, outputs, std::forward<F>(executor));
}

/**
 * @brief Record a pure custom operation with typed input and output tensors.
 *
 * As the untagged form, but declared pure (see @ref PureTag).
 */
template <typename F, typename... Inputs, CoreBasicTensorConcept... Outputs>
    requires(CoreBasicTensorConcept<std::remove_const_t<Inputs>> && ...)
void custom(PureTag /*pure*/, std::string label, std::tuple<Inputs &...> inputs, std::tuple<Outputs &...> outputs, F &&executor) {
    detail::record_custom_io(NodeEffects{}, std::move(label), inputs, outputs, std::forward<F>(executor));
}

/**
 * @brief No-dependency custom node, Python-friendly overload.
 *
 * Records a graph node that runs ``executor`` with no declared
 * input/output tensor dependencies. Outside a capture context the
 * executor runs immediately. Use the tensor-tagged overload below for
 * read-modify-write patterns where the optimizer should see the
 * dependency.
 *
 * A node with no tensors acts only through its effects, so it is recorded with
 * @ref opaque_effects unless @p pure is true (see @ref PureTag).
 *
 * @param label     Human-readable name for profiling and debugging.
 * @param executor  Callable that performs the operation.
 * @param pure      True to declare the operation pure.
 *
 * @code
 * cg::custom("debug_print", []() { fmt::print("hello\n"); });
 * @endcode
 */
APIARY_EXPOSE APIARY_MODULE("graph") inline void custom(std::string label, std::function<void()> executor, bool pure = false) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::custom")) {
        executor();
        return;
    }
    ctx.record(OpKind::Custom, std::move(label), {}, {}, std::move(executor), {}, pure ? NodeEffects{} : opaque_effects);
}

/**
 * @brief Single-tensor read-modify-write custom node, Python-friendly.
 *
 * Records a graph node whose executor mutates @p target in place.
 * @p target is registered as both an input and an output, so the
 * optimizer treats this node as a read-modify-write barrier on that
 * tensor. Outside a capture context the executor runs immediately.
 *
 * The node is recorded with @ref opaque_effects unless @p pure is true
 * (see @ref PureTag).
 *
 * @param label     Human-readable name for profiling and debugging.
 * @param executor  Callable that performs the operation.
 * @param target    Tensor the operation reads and rewrites.
 * @param pure      True to declare the operation pure.
 *
 * @code
 * // Body of a graph-driven loop: read slab, transform, write slab.
 * einsums::tensor_io::read_slice_etn(path, "A", slab, &block);
 * cg::custom("scale_x10", [&]() { block *= 10.0; }, &block);
 * einsums::tensor_io::write_slice_etn(path, "A", slab, &block);
 * @endcode
 */
// clang-format off
template <CoreBasicTensorConcept TensorType>
APIARY_EXPOSE
APIARY_MODULE("graph")
APIARY_INSTANTIATE_AS("custom", einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
APIARY_INSTANTIATE_AS("custom", einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
APIARY_INSTANTIATE_AS("custom", einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
APIARY_INSTANTIATE_AS("custom", einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
// clang-format on
void custom(std::string label, std::function<void()> executor, TensorType *target, bool pure = false) {
    auto &ctx = CaptureContext::current();
    if (detail::runs_eagerly(ctx, "cg::custom", target)) {
        executor();
        return;
    }
    auto id = ctx.get_or_register(*target);
    ctx.record(OpKind::Custom, std::move(label), {id}, {id}, std::move(executor), {}, pure ? NodeEffects{} : opaque_effects);
}

/**
 * @brief Record a disk read operation: load tensor data from a file.
 *
 * The executor should read data from the specified file into the tensor.
 * The graph tracks the output dependency so downstream operations wait
 * for the read to complete.
 *
 * @param label      Human-readable name.
 * @param file_path  Path to the file.
 * @param dataset    Dataset/key name within the file (for HDF5).
 * @param output     Tensor to populate with data from disk.
 * @param executor   Lambda that performs the actual read.
 *
 * @code
 * cg::read("load integrals", "integrals.h5", "/eri", &ERI, [&]() {
 *     h5file.read("/eri", ERI);
 * });
 * @endcode
 */
template <CoreBasicTensorConcept TensorType, typename F>
void read(std::string label, std::string file_path, std::string dataset, TensorType *output, F &&executor) {
    auto &ctx    = CaptureContext::current();
    auto  out_id = ctx.get_or_register(*output);

    DiskIODescriptor desc;
    desc.file_path    = std::move(file_path);
    desc.dataset_name = std::move(dataset);
    desc.tensor_id    = out_id;
    desc.size_bytes   = output->size() * sizeof(typename std::remove_cvref_t<TensorType>::ValueType);

    ctx.record(OpKind::DiskRead, std::move(label), {}, {out_id}, std::forward<F>(executor), std::move(desc));
}

/**
 * @brief Record a disk write operation: save tensor data to a file.
 *
 * The executor should write the tensor data to the specified file.
 * The graph tracks the input dependency so the write waits for the
 * tensor to be computed.
 *
 * @param label      Human-readable name.
 * @param file_path  Path to the file.
 * @param dataset    Dataset/key name within the file (for HDF5).
 * @param input      Tensor to write to disk.
 * @param executor   Lambda that performs the actual write.
 *
 * @code
 * cg::write("checkpoint F", "checkpoint.h5", "/fock", &F, [&]() {
 *     h5file.write("/fock", F);
 * });
 * @endcode
 */
template <CoreBasicTensorConcept TensorType, typename F>
void write(std::string label, std::string file_path, std::string dataset, TensorType const *input, F &&executor) {
    auto &ctx   = CaptureContext::current();
    auto  in_id = ctx.get_or_register(*input);

    DiskIODescriptor desc;
    desc.file_path    = std::move(file_path);
    desc.dataset_name = std::move(dataset);
    desc.tensor_id    = in_id;
    desc.size_bytes   = input->size() * sizeof(typename std::remove_cvref_t<TensorType>::ValueType);

    ctx.record(OpKind::DiskWrite, std::move(label), {in_id}, {}, std::forward<F>(executor), std::move(desc));
}

/**
 * @brief Record an async-capable disk read operation.
 *
 * The DataflowExecutor calls @p start_fn to begin the read as soon as
 * predecessors complete, then calls @p finish_fn before any consumer runs.
 * Independent compute nodes can execute between start and finish, overlapping
 * I/O with computation.
 *
 * SequentialExecutor and OpenMPExecutor call @p sync_fn (the synchronous
 * fallback) and ignore the async lambdas.
 *
 * @param label      Human-readable name.
 * @param file_path  Path to the file.
 * @param dataset    Dataset/key name within the file.
 * @param output     Tensor to populate with data from disk.
 * @param start_fn   Lambda that begins the async read (should return quickly).
 * @param finish_fn  Lambda that waits for the read to complete and finalizes the tensor.
 * @param sync_fn    Lambda that performs the full synchronous read (fallback).
 *
 * @code
 * std::future<void> io_future;
 * cg::read_async("load ERI", "integrals.h5", "/eri", &ERI,
 *     [&]() { io_future = std::async(std::launch::async, [&]{ load(ERI); }); },
 *     [&]() { io_future.get(); },
 *     [&]() { load(ERI); }
 * );
 * @endcode
 */
template <CoreBasicTensorConcept TensorType, typename StartFn, typename FinishFn, typename SyncFn>
void read_async(std::string label, std::string file_path, std::string dataset, TensorType *output, StartFn &&start_fn, FinishFn &&finish_fn,
                SyncFn &&sync_fn) {
    auto &ctx    = CaptureContext::current();
    auto  out_id = ctx.get_or_register(*output);

    DiskIODescriptor desc;
    desc.file_path    = std::move(file_path);
    desc.dataset_name = std::move(dataset);
    desc.tensor_id    = out_id;
    desc.size_bytes   = output->size() * sizeof(typename std::remove_cvref_t<TensorType>::ValueType);

    ctx.record_async(OpKind::DiskRead, std::move(label), {}, {out_id}, std::forward<SyncFn>(sync_fn), std::forward<StartFn>(start_fn),
                     std::forward<FinishFn>(finish_fn), std::move(desc));
}

/**
 * @brief Record an async-capable disk write operation.
 *
 * Same async semantics as read_async() but for writing tensor data to disk.
 *
 * @param label      Human-readable name.
 * @param file_path  Path to the file.
 * @param dataset    Dataset/key name within the file.
 * @param input      Tensor to write to disk.
 * @param start_fn   Lambda that begins the async write (should return quickly).
 * @param finish_fn  Lambda that waits for the write to complete.
 * @param sync_fn    Lambda that performs the full synchronous write (fallback).
 */
template <CoreBasicTensorConcept TensorType, typename StartFn, typename FinishFn, typename SyncFn>
void write_async(std::string label, std::string file_path, std::string dataset, TensorType const *input, StartFn &&start_fn,
                 FinishFn &&finish_fn, SyncFn &&sync_fn) {
    auto &ctx   = CaptureContext::current();
    auto  in_id = ctx.get_or_register(*input);

    DiskIODescriptor desc;
    desc.file_path    = std::move(file_path);
    desc.dataset_name = std::move(dataset);
    desc.tensor_id    = in_id;
    desc.size_bytes   = input->size() * sizeof(typename std::remove_cvref_t<TensorType>::ValueType);

    ctx.record_async(OpKind::DiskWrite, std::move(label), {in_id}, {}, std::forward<SyncFn>(sync_fn), std::forward<StartFn>(start_fn),
                     std::forward<FinishFn>(finish_fn), std::move(desc));
}

EINSUMS_NAMESPACE_END(compute_graph)
