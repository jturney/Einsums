//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/ComputeGraph/BoundExpr.hpp>
#include <Einsums/ComputeGraph/DescriptorRegistry.hpp>
#include <Einsums/ComputeGraph/Detail/BlasAddressable.hpp>
#include <Einsums/ComputeGraph/Detail/GroupedBatchedGemm.hpp>
#include <Einsums/ComputeGraph/Detail/GroupedMembers.hpp>
#include <Einsums/ComputeGraph/Detail/ImplLayout.hpp>
#include <Einsums/ComputeGraph/Detail/OperandOverlap.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/ElementOps.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/InterfaceManifest.hpp>
#include <Einsums/ComputeGraph/LaplaceQuadrature.hpp>
#include <Einsums/ComputeGraph/StringDispatch.hpp>
#include <Einsums/ComputeGraph/TensorExpr.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>
#include <Einsums/TensorPermute/Permute.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "BackingIoExecutors.hpp"
#include "BodyReplay.hpp"
#include "LifecycleExecutors.hpp"
#include "Operations/BlockWalk.hpp"
#include "Operations/DenominatorEinsumKernels.hpp"
#include "Operations/ElementExprKernels.hpp"
#include "Operations/ExtremaKernels.hpp"
#include "Operations/MaskKernels.hpp"
#include "Operations/ScanKernels.hpp"
#include "Operations/UnaryEinsumKernels.hpp"
#include "StridedBatchedEinsum.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph)

namespace {

/// @ref build_executor's own diagnostic wording for @p kind.
std::string scalar_context(OpKind kind) {
    return fmt::format("build_executor({})", kind);
}

/// Resolve one operand under @ref build_executor's own diagnostic wording.
OperandAccessor resolve_operand(Graph &graph, TensorId id, OpKind kind, char const *role) {
    return resolve_operand(graph, id, scalar_context(kind), role);
}

// ── Per-kind builders ───────────────────────────────────────────────────────
//
// Every one of these takes the RANK-ERASED route: the kernel is the
// ``TensorImpl<T>`` overload the typed entry points reduce to, so the built
// executor runs the same code the capture-baked lambda ran and one dtype
// dispatch covers every rank. See ExecutorBuilder.hpp for why `rank` is
// nonetheless part of the key.

/// ``A *= factor``. Rank-erased; the kernel is ``linear_algebra::detail::scale``.
std::function<void()> build_scale(packed_gemm::ScalarType dtype, ScaleDescriptor const &desc, OperandAccessor const &a) {
    PrefactorScalar const factor = desc.factor;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [factor, a]() {
            WAGGLE_ZONE("scale execute");
            linear_algebra::detail::scale(as<T>(factor), a.impl<T>());
        };
    });
}

/// ``C = beta*C + alpha*permute(A)``. Rank-erased; the kernel is
/// @ref dispatch::string_permute_impl, which is the same body the tensor-object
/// overload forwards to, so the eager path and this one cannot diverge.
std::function<void()> build_permute(packed_gemm::ScalarType dtype, PermuteDescriptor const &desc, OperandAccessor const &a,
                                    OperandAccessor const &c) {
    PrefactorScalar const alpha = desc.alpha;
    PrefactorScalar const beta  = desc.beta;

    // Built once. The index lists are a structural field: a pass that rewrites
    // them rebuilds the executor rather than mutating it under a replay.
    ParsedPermuteSpec parsed;
    parsed.c_indices = desc.c_indices;
    parsed.a_indices = desc.a_indices;
    parsed.operators = desc.operators;
    parsed.raw       = parsed.render();

    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [alpha, beta, parsed, a, c]() {
            WAGGLE_ZONE("permute execute");
            dispatch::string_permute_impl<T>(parsed, as<T>(beta), c.impl<T>(), as<T>(alpha), *a.impl<T>());
        };
    });
}

/// ``C = A^T``. Rank-erased, through ``tensor_permute::transpose``, the same
/// kernel the eager ``cg::transpose`` calls, so capture and eager share one
/// implementation and one dimension check.
///
/// A transpose carries NO descriptor, deliberately. It is a fixed permutation
/// with no scalars, so (kind, dtype, rank, operand ids) is its complete
/// content; an empty descriptor alternative would record nothing and reusing
/// @ref PermuteDescriptor would invent index letters capture never had, which
/// PermuteFusion and CSE would then reason about as a user-written permute.
std::function<void()> build_transpose(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &c) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, c]() {
            WAGGLE_ZONE("transpose execute");
            // transpose checks the ranks and that the output can hold the result on every replay:
            // a rebind validates dims against the slot, not against the operand this node pairs.
            tensor_permute::transpose(c.impl<T>(), *a.impl<T>());
        };
    });
}

/// ``Y = alpha*X + beta*Y``. Rank-erased; the kernels are
/// ``linear_algebra::detail::axpy`` / ``axpby``.
///
/// The ``beta == 1`` arm is the BLAS axpy fast path, matching the capture-time
/// axpy executor: a pass may rewrite beta
/// away from 1, so the choice belongs to the executor rather than to the kind.
std::function<void()> build_axpby(packed_gemm::ScalarType dtype, AxpbyDescriptor const &desc, OperandAccessor const &x,
                                  OperandAccessor const &y) {
    PrefactorScalar const alpha_pf = desc.alpha;
    PrefactorScalar const beta_pf  = desc.beta;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [alpha_pf, beta_pf, x, y]() {
            WAGGLE_ZONE("axpby execute");
            auto const  alpha  = as<T>(alpha_pf);
            auto const  beta   = as<T>(beta_pf);
            auto const *source = x.impl<T>();
            auto       *target = y.impl<T>();
            if (beta == T{1}) {
                linear_algebra::detail::axpy(alpha, *source, target);
            } else {
                linear_algebra::detail::axpby(alpha, *source, beta, target);
            }
        };
    });
}

/// ``C = alpha*(A*B) + beta*C`` and ``C = alpha*(A/B) + beta*C``, element-wise.
/// Rank-erased; the kernels are ``linear_algebra::detail::direct_product`` /
/// ``direct_division``. One builder for the two kinds, matching the one
/// descriptor they share.
std::function<void()> build_elementwise_binary(OpKind kind, packed_gemm::ScalarType dtype, ElementwiseBinaryDescriptor const &desc,
                                               OperandAccessor const &a, OperandAccessor const &b, OperandAccessor const &c) {
    PrefactorScalar const alpha  = desc.alpha;
    PrefactorScalar const beta   = desc.beta;
    bool const            divide = kind == OpKind::DirectDivision;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if (divide) {
            return [alpha, beta, a, b, c]() {
                WAGGLE_ZONE("direct_division execute");
                auto *out = c.impl<T>();
                WAGGLE_ANNOTATE("size", static_cast<std::int64_t>(out->size()));
                linear_algebra::detail::direct_division<T, T, T>(as<T>(alpha), *a.impl<T>(), *b.impl<T>(), as<T>(beta), out);
            };
        }
        return [alpha, beta, a, b, c]() {
            WAGGLE_ZONE("direct_product execute");
            auto *out = c.impl<T>();
            WAGGLE_ANNOTATE("size", static_cast<std::int64_t>(out->size()));
            linear_algebra::detail::direct_product<T, T, T>(as<T>(alpha), *a.impl<T>(), *b.impl<T>(), as<T>(beta), out);
        };
    });
}

/// A strided-batch plan together with what it was planned against, and its pointer tables.
template <typename T>
struct StridedBatchState {
    detail::StridedBatchPlan      plan;
    std::vector<std::string>      c_indices, a_indices, b_indices;
    detail::OperandGeometry       a, b, c;
    detail::StridedBatchTables<T> tables;

    /// Whether @p plan is still the right reading of the contraction: the same index lists over
    /// operands of the same geometry.
    [[nodiscard]] bool still_applies(ParsedEinsumSpec const &spec, ::einsums::detail::TensorImpl<T> const &ai,
                                     ::einsums::detail::TensorImpl<T> const &bi, ::einsums::detail::TensorImpl<T> const &ci) const {
        return spec.c_indices == c_indices && spec.a_indices == a_indices && spec.b_indices == b_indices && spec.operators.empty() &&
               a.matches(ai) && b.matches(bi) && c.matches(ci);
    }
};

/// The strided-batch state for these operands, or null when the contraction is not a strided batch.
template <typename T>
std::shared_ptr<StridedBatchState<T>>
make_strided_batch_state(ParsedEinsumSpec const &spec, std::vector<std::string> const &links, ::einsums::detail::TensorImpl<T> const &a,
                         ::einsums::detail::TensorImpl<T> const &b, ::einsums::detail::TensorImpl<T> const &c) {
    if (!spec.operators.empty()) {
        return nullptr;
    }
    auto plan = detail::plan_strided_batch(spec.c_indices, spec.a_indices, spec.b_indices, links, a, b, c);
    if (!plan) {
        return nullptr;
    }
    return std::make_shared<StridedBatchState<T>>(StridedBatchState<T>{.plan      = *plan,
                                                                       .c_indices = spec.c_indices,
                                                                       .a_indices = spec.a_indices,
                                                                       .b_indices = spec.b_indices,
                                                                       .a         = detail::OperandGeometry::of(a),
                                                                       .b         = detail::OperandGeometry::of(b),
                                                                       .c         = detail::OperandGeometry::of(c),
                                                                       .tables    = {}});
}

/**
 * @brief The executor for an einsum whose operands do not all share one element type.
 *
 * Typed by each operand's own dtype, read from its accessor, and run by the generic loop through
 * dispatch::mixed_string_einsum: no BLAS or PackedGemm routine takes mixed types. Views are built
 * once and re-seated per call, as in the single-type builder.
 */
std::function<void()> build_mixed_einsum(EinsumParams const &params, EinsumIndices const &indices, OperandAccessor const &a,
                                         OperandAccessor const &b, OperandAccessor const &c) {
    return detail::dispatch_scalar_type(c.dtype(), [&]<typename TC>(TC /*tag*/) -> std::function<void()> {
        return detail::dispatch_scalar_type(a.dtype(), [&]<typename TA>(TA /*tag*/) -> std::function<void()> {
            return detail::dispatch_scalar_type(b.dtype(), [&]<typename TB>(TB /*tag*/) -> std::function<void()> {
                using TR = detail::PromoteT<TA, TB>;
                if constexpr ((std::is_same_v<TA, TB> && std::is_same_v<TA, TC>) || !detail::storable_v<TR, TC>) {
                    // Unreachable: a single-type node never comes here, and capture and
                    // make_einsum_node reject a complex contraction into a real output. The branch
                    // exists because every combination is instantiated.
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Einsum): cannot store a {} contraction in a {} output",
                                            packed_gemm::get_scalar_type<TR>(), c.dtype());
                } else {
                    struct Views {
                        Views(::einsums::detail::TensorImpl<TA> const &ai, ::einsums::detail::TensorImpl<TB> const &bi,
                              ::einsums::detail::TensorImpl<TC> const &ci)
                            : a(ai), b(bi), c(ci) {}
                        RuntimeTensorView<TA> a;
                        RuntimeTensorView<TB> b;
                        RuntimeTensorView<TC> c;
                    };
                    auto views = std::make_shared<Views>(*a.impl<TA>(), *b.impl<TB>(), *c.impl<TC>());
                    return [params, indices, views, a, b, c]() {
                        WAGGLE_ZONE("einsum execute (mixed precision)");
                        views->a.impl() = *a.impl<TA>();
                        views->b.impl() = *b.impl<TB>();
                        views->c.impl() = *c.impl<TC>();
                        dispatch::mixed_string_einsum(indices.spec, as<TC>(params.c_pf), &views->c, as<TR>(params.ab_pf), views->a,
                                                      views->b, params.conj_a, params.conj_b, &indices.link_indices);
                    };
                }
            });
        });
    });
}

/**
 * @brief ``C = c_pf*C + ab_pf*contract(A, B)``, at any rank.
 *
 * Rank-erased through @ref RuntimeTensorView, which is the rank-erased ladder
 * @ref dispatch::string_einsum already carries for runtime-rank operands: one
 * dtype dispatch reaches every BLAS fast path, PackedGemm and the generic loop,
 * where a static-rank route would need an instantiation per (rank_a, rank_b,
 * rank_c) triple of the whole cascade.
 *
 * The three views are built HERE, once, and only re-seated on each call.
 * ``TensorImpl``'s copy assignment reuses the ``std::vector`` capacity its dims
 * and strides already hold, so a replay allocates nothing; constructing the
 * views per call - which is what the pass-built executor did - is six small
 * allocations a tiled expansion pays thousands of times.
 *
 * A node never runs concurrently with itself, which is what makes the scratch
 * views safe to hold; it is the same invariant the strided-batched fast path's
 * pointer-table memo relies on.
 */
std::function<void()> build_einsum(packed_gemm::ScalarType dtype, EinsumDescriptor const &desc, OperandAccessor const &a,
                                   OperandAccessor const &b, OperandAccessor const &c) {
    // The executor's own copies of the prefactors and index lists, taken from the descriptor's
    // fields. Nothing else holds them: a change to the node goes through Graph::edit, whose commit
    // builds a new executor from the new fields.
    EinsumParams const  params  = detail::einsum_params_of(desc);
    EinsumIndices const indices = detail::einsum_indices_of(desc);

    // The packed-GEMM memo. One per node, so per-tile nodes from a tiled
    // expansion never share one and a parallel executor needs no
    // synchronization around it.
    std::shared_ptr<packed_gemm::ContractionSite> site = desc.site;
    if (site == nullptr) {
        site = std::make_shared<packed_gemm::ContractionSite>();
    }

    // Operands of different element types take the mixed-precision generic loop. Each accessor
    // recorded its tensor's type when it was resolved, so this holds for a captured node, a node a
    // pass built and a loaded one alike.
    auto const known = [](OperandAccessor const &x) { return x.dtype() != packed_gemm::ScalarType::Unknown; };
    if (known(a) && known(b) && known(c) && !(a.dtype() == b.dtype() && a.dtype() == c.dtype())) {
        return build_mixed_einsum(params, indices, a, b, c);
    }

    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        // Scratch views, re-seated per call. Shared rather than captured by
        // value so the executor stays copyable without copying the geometry.
        //
        // Constructed, never assigned: RuntimeTensorView's assignment operators
        // copy the ELEMENTS through the view, which is the opposite of what is
        // wanted here. Re-seating goes through the impl below, whose assignment
        // really is "take these dims, strides and pointer".
        using Impl = ::einsums::detail::TensorImpl<T>;
        struct Views {
            Views(Impl const &ai, Impl const &bi, Impl const &ci) : a(ai), b(bi), c(ci) {}
            RuntimeTensorView<T> a, b, c;
        };
        auto views = std::make_shared<Views>(*a.impl<T>(), *b.impl<T>(), *c.impl<T>());

        // A batch of equal matrix products runs as one gemm_batch call. Planned here from the
        // operands the node has now, and re-checked on every call against the index lists and
        // geometry it was planned for, so a rebind or an index rewrite that invalidates it falls
        // back to the general dispatch rather than running a stale plan.
        auto batched = make_strided_batch_state(indices.spec, indices.link_indices, *a.impl<T>(), *b.impl<T>(), *c.impl<T>());

        return [params, indices, site, views, batched, a, b, c]() {
            WAGGLE_ZONE("einsum execute");
            if (batched != nullptr && !params.conj_a && !params.conj_b &&
                batched->still_applies(indices.spec, *a.impl<T>(), *b.impl<T>(), *c.impl<T>())) {
                WAGGLE_ANNOTATE("dispatch", "strided_batched_gemm");
                dispatch::last_dispatch_route() = "strided_batched_gemm";
                detail::run_strided_batch<T>(batched->plan, as<T>(params.ab_pf), as<T>(params.c_pf), a.impl<T>()->data(),
                                             b.impl<T>()->data(), c.impl<T>()->data(), batched->tables);
                return;
            }
            // Re-seat each view on its operand's LIVE impl: aliasing, so writes
            // to C land in the real tensor, and current, so rebind(),
            // Materialization and the MemoryPlanning arena are all honored.
            views->a.impl() = *a.impl<T>();
            views->b.impl() = *b.impl<T>();
            views->c.impl() = *c.impl<T>();
            WAGGLE_ANNOTATE("a_size", static_cast<std::int64_t>(views->a.size()));
            WAGGLE_ANNOTATE("b_size", static_cast<std::int64_t>(views->b.size()));
            WAGGLE_ANNOTATE("c_size", static_cast<std::int64_t>(views->c.size()));
            // The spec goes by reference to the executor's own copy, so a replay copies none of its
            // index lists. link_indices was computed once, so a replay spares three set builds.
            dispatch::string_einsum(indices.spec, as<T>(params.c_pf), &views->c, as<T>(params.ab_pf), views->a, views->b, params.conj_a,
                                    params.conj_b, &indices.link_indices, site.get());
        };
    });
}

/**
 * @brief ``result = sum_i A_i * B_i``, or ``sum_i conj(A_i) * B_i`` for a dotc.
 *
 * Rank-erased; the kernels are ``linear_algebra::detail::dot`` and
 * ``true_dot``, which are exactly what the typed entry points reduce to.
 *
 * The serial fence is not an optimization detail, it is the operation's
 * definition. A reduction's summation order is its thread count's, so an
 * unfenced dot is a function of the machine as well as of the operands, and
 * every capture site this builder replaces held the same scope for the same
 * reason. Dropping it here would make a replay stop matching its own capture
 * on a machine whose BLAS width changed between them.
 */
std::function<void()> build_dot(packed_gemm::ScalarType dtype, DotDescriptor const &desc, OperandAccessor const &a,
                                OperandAccessor const &b, ScalarAccessor const &result) {
    bool const conjugated = desc.conjugated;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if (conjugated) {
            return [a, b, result]() {
                WAGGLE_ZONE("dotc execute");
                blas::SerialVendorScope const serial;
                *result.address<T>() = linear_algebra::detail::true_dot(*a.impl<T>(), *b.impl<T>());
            };
        }
        return [a, b, result]() {
            WAGGLE_ZONE("dot execute");
            blas::SerialVendorScope const serial;
            *result.address<T>() = linear_algebra::detail::dot(*a.impl<T>(), *b.impl<T>());
        };
    });
}

/**
 * @brief ``result = sum_i A(i, i)``, over a square rank-2 operand.
 *
 * Rank-erased through ``TensorImpl::subscript``, which is what the typed
 * ``A(i, i)`` of the capture sites resolves to. The sum is sequential and in
 * index order, as it was there: a trace has no BLAS kernel and no fence to
 * take, so identity here is a matter of not reordering the additions.
 *
 * The square check travels with the executor rather than being settled at
 * capture, because a rebind validates dims against the SLOT and can seat a
 * differently shaped tensor under this node between replays.
 */
std::function<void()> build_trace(packed_gemm::ScalarType dtype, OperandAccessor const &a, ScalarAccessor const &result) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, result]() {
            WAGGLE_ZONE("trace execute");
            auto const *source = a.impl<T>();
            if (source->rank() != 2) {
                EINSUMS_THROW_EXCEPTION(RankError, "cg::trace: input must be rank-2; got rank {}.", source->rank());
            }
            if (source->dim(0) != source->dim(1)) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "cg::trace: input must be square");
            }
            T sum{};
            for (size_t i = 0; i < source->dim(0); ++i) {
                sum += source->subscript(i, i);
            }
            *result.address<T>() = sum;
        };
    });
}

/// Narrow one arithmetic scalar at @p source to the @c std::int64_t a
/// @ref ParamTable holds, decoding the storage by @p type.
std::int64_t read_param_source(ParamSourceType type, void const *source) {
    auto const load = [source]<typename T>(T /*tag*/) { return static_cast<std::int64_t>(*static_cast<T const *>(source)); };
    switch (type) {
    case ParamSourceType::Bool:
        return load(bool{});
    case ParamSourceType::Char:
        return load(char{});
    case ParamSourceType::SChar:
        return load(static_cast<signed char>(0));
    case ParamSourceType::UChar:
        return load(static_cast<unsigned char>(0));
    case ParamSourceType::Short:
        return load(short{});
    case ParamSourceType::UShort:
        return load(static_cast<unsigned short>(0));
    case ParamSourceType::Int:
        return load(int{});
    case ParamSourceType::UInt:
        return load(static_cast<unsigned int>(0));
    case ParamSourceType::Long:
        return load(long{});
    case ParamSourceType::ULong:
        return load(static_cast<unsigned long>(0));
    case ParamSourceType::LongLong:
        return load(static_cast<long long>(0));
    case ParamSourceType::ULongLong:
        return load(static_cast<unsigned long long>(0));
    case ParamSourceType::Float:
        return load(float{});
    case ParamSourceType::Double:
        return load(double{});
    case ParamSourceType::LongDouble:
        return load(static_cast<long double>(0));
    }
    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(WriteParam): unknown ParamSourceType {}", static_cast<int>(type));
}

/**
 * @brief ``C = op(C)``, element-wise, with the kernel looked up by NAME.
 *
 * Rank-erased through @ref detail::apply_block_kernel, which walks
 * the destination's live @ref einsums::detail::TensorImpl and so covers every
 * rank and every layout with one dtype dispatch.
 *
 * The registry is consulted ONCE, here. That is the whole point of the name
 * being in the descriptor: an op this process has not registered is refused at
 * BUILD time -- which is capture time today and load time when a loader exists
 * -- with the op named, instead of failing somewhere in the middle of a replay.
 *
 * A parameterized op's policy number is bound here too, from the descriptor or,
 * where the node carries none, from the default its registration documents. So
 * the built kernel is a plain unary map either way and the replay loop is the
 * same one an unparameterized op runs.
 */
std::function<void()> build_element_transform(packed_gemm::ScalarType dtype, ElementTransformDescriptor const &desc,
                                              OperandAccessor const &c) {
    if (desc.op_name.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(ElementTransform): the descriptor names no element op");
    }
    auto const &registry = element_ops::global_element_op_registry();
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        auto kernel = registry.block_kernel<T>(desc.op_name, desc.param);
        return [kernel = std::move(kernel), c]() {
            WAGGLE_ZONE("element_transform execute");
            detail::apply_block_kernel<T>(kernel, *c.impl<T>());
        };
    });
}

/// ``C = maximum(A, B)`` or ``minimum(A, B)``, element-wise, through the kernel the eager call
/// runs. Real types only; a complex node can only come from a corrupt or hand-edited file.
std::function<void()> build_elementwise_max_min(packed_gemm::ScalarType dtype, ElementwiseMaxMinDescriptor const &desc,
                                                OperandAccessor const &a, OperandAccessor const &b, OperandAccessor const &c) {
    MaxMinOp const op = desc.op;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (IsComplexV<T>) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(ElementwiseMaxMin): {} has no order; the op is real-only",
                                    dtype);
        } else {
            return [op, a, b, c]() {
                WAGGLE_ZONE(op == MaxMinOp::Max ? "maximum execute" : "minimum execute");
                auto *out = c.impl<T>();
                WAGGLE_ANNOTATE("size", static_cast<std::int64_t>(out->size()));
                detail::run_elementwise_max_min<T>(op, *a.impl<T>(), *b.impl<T>(), *out);
            };
        }
    });
}

/// The maximum or minimum of A over every axis not in the descriptor's kept list. Real types only.
std::function<void()> build_reduce_axes(packed_gemm::ScalarType dtype, ReduceAxesDescriptor const &desc, OperandAccessor const &a,
                                        OperandAccessor const &out) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (IsComplexV<T>) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(ReduceAxes): {} has no order; the op is real-only", dtype);
        } else {
            return [op = desc.op, kept = desc.kept, a, out]() {
                WAGGLE_ZONE(op == MaxMinOp::Max ? "max_axes execute" : "min_axes execute");
                auto const *src = a.impl<T>();
                WAGGLE_ANNOTATE("size", static_cast<std::int64_t>(src->size()));
                detail::run_reduce_axes<T>(op, *src, kept, *out.impl<T>());
            };
        }
    });
}

/// ``out = (A op B) ? 1 : 0``, or against the descriptor's scalar when it holds one. Real types only.
std::function<void()> build_compare(packed_gemm::ScalarType dtype, CompareDescriptor const &desc, OperandAccessor const &a,
                                    std::optional<OperandAccessor> const &b, OperandAccessor const &out) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (IsComplexV<T>) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Compare): {} has no order; the op is real-only", dtype);
        } else {
            if (desc.scalar.has_value()) {
                return [op = desc.op, scalar = *desc.scalar, a, out]() {
                    WAGGLE_ZONE("compare execute");
                    detail::run_compare_scalar<T>(op, *a.impl<T>(), scalar, *out.impl<T>());
                };
            }
            return [op = desc.op, a, b = *b, out]() {
                WAGGLE_ZONE("compare execute");
                detail::run_compare<T>(op, *a.impl<T>(), *b.impl<T>(), *out.impl<T>());
            };
        }
    });
}

/// ``out = (mask != 0) ? A : B``. Real types only.
std::function<void()> build_select(packed_gemm::ScalarType dtype, OperandAccessor const &mask, OperandAccessor const &a,
                                   OperandAccessor const &b, OperandAccessor const &out) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (IsComplexV<T>) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Select): {} has no order; the op is real-only", dtype);
        } else {
            return [mask, a, b, out]() {
                WAGGLE_ZONE("where execute");
                detail::run_select<T>(*mask.impl<T>(), *a.impl<T>(), *b.impl<T>(), *out.impl<T>());
            };
        }
    });
}

/// ``C = `` a formula over the operands, through the kernel the eager call runs. The formula is made
/// ready once, here, so one this process cannot run is refused when it is captured or loaded.
std::function<void()> build_elementwise(packed_gemm::ScalarType dtype, ElementwiseDescriptor const &desc,
                                        std::vector<OperandAccessor> operands, OperandAccessor const &c) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [desc, program = detail::ElementProgram<T>(desc.expr), operands = std::move(operands), c]() {
            WAGGLE_ZONE("elementwise execute");
            std::vector<::einsums::detail::TensorImpl<T> const *> impls;
            impls.reserve(operands.size());
            for (auto const &operand : operands) {
                impls.push_back(operand.impl<T>());
            }
            // Again here, where every operand has its storage and a view its final extents.
            detail::check_elementwise<T>(desc, *c.impl<T>(), impls);
            program.run(desc, *c.impl<T>(), impls);
        };
    });
}

/// ``C = c_pf*C + a_pf*einsum(A)``, through the kernel the eager call runs. The index lists are
/// structural: a pass that rewrites them rebuilds the executor.
std::function<void()> build_unary_einsum(packed_gemm::ScalarType dtype, UnaryEinsumDescriptor const &desc, OperandAccessor const &a,
                                         OperandAccessor const &c) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [c_pf = desc.c_prefactor, a_pf = desc.a_prefactor, c_indices = desc.c_indices, a_indices = desc.a_indices,
                conj_a = desc.conj_a, a, c]() {
            WAGGLE_ZONE("unary einsum execute");
            detail::run_unary_einsum<T>(c_indices, a_indices, conj_a, as<T>(c_pf), *c.impl<T>(), as<T>(a_pf), *a.impl<T>());
        };
    });
}

/// The fused einsum DenominatorFusion writes: its operands, then one energy vector per denominator letter.
std::function<void()> build_denominator_einsum(packed_gemm::ScalarType dtype, DenominatorEinsumDescriptor const &desc,
                                               std::vector<OperandAccessor> operands, std::vector<OperandAccessor> energies,
                                               OperandAccessor const &c) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [desc, operands, energies, c]() {
            WAGGLE_ZONE("denominator einsum execute");
            std::vector<::einsums::detail::TensorImpl<T> const *> vectors;
            vectors.reserve(energies.size());
            for (auto const &e : energies) {
                vectors.push_back(e.impl<T>());
            }
            detail::run_denominator_einsum<T>(desc, as<T>(desc.c_prefactor), *c.impl<T>(), as<T>(desc.prefactor), operands[0].impl<T>(),
                                              operands.size() > 1 ? operands[1].impl<T>() : nullptr, vectors);
        };
    });
}

/// The prefix fold the descriptor describes, through the kernel the eager call runs.
std::function<void()> build_scan(packed_gemm::ScalarType dtype, ScanDescriptor const &desc, OperandAccessor const &a,
                                 OperandAccessor const &out) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (IsComplexV<T>) {
            if (desc.op == ScanOp::Max || desc.op == ScanOp::Min) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Scan): a {} scan orders its elements and {} has no order",
                                        kScanOpNames.name(desc.op), dtype);
            }
        }
        return [desc, a, out]() {
            WAGGLE_ZONE("scan execute");
            auto const *src = a.impl<T>();
            WAGGLE_ANNOTATE("size", static_cast<std::int64_t>(src->size()));
            detail::run_scan<T>(desc, *src, *out.impl<T>());
        };
    });
}

/**
 * @brief ``if (predicate) then_branch else else_branch``.
 *
 * The predicate is @ref PredExpr data rather than a closure the capture site
 * baked, so a pass that rewrites it -- turning a callback into a flag test, say,
 * which is what the design's gate-flag materialization does at load -- changes
 * what the next replay evaluates.
 *
 * The @ref ParamTable is held by ``shared_ptr``, matching what the WriteParam
 * builder does and for the same reason: reading ``Graph::params_ptr()`` per call
 * would need a graph pointer that a graph move invalidates.
 */
std::function<void()> build_conditional(ConditionalDescriptor const &desc, std::shared_ptr<ParamTable> params) {
    if (!desc.then_branch) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Conditional): the descriptor carries no then branch");
    }
    return [predicate = desc.predicate, then_branch = desc.then_branch, else_branch = desc.else_branch, params = std::move(params)]() {
        if (predicate.resolve(params.get())) {
            detail::replay_body(*then_branch);
        } else if (else_branch && else_branch->num_nodes() > 0) {
            detail::replay_body(*else_branch);
        }
    };
}

/**
 * @brief ``do { body } while (condition)``, bounded by ``max_iterations``.
 *
 * The condition is evaluated AFTER each iteration, so the body always runs at
 * least once, and it sees the index of the iteration that just finished. A
 * default @ref PredExpr is an unconditional true, which reproduces exactly what
 * an absent ``std::function`` condition always did: run to the safety limit.
 *
 * The iteration count is written through the descriptor's shared
 * @ref LoopState, so it is observable on the node.
 *
 * Each iteration is a profiler zone, ``iteration:<k>``, under the zone the
 * replay opens for the node itself, so a profile shows how the loop's time
 * splits across iterations. The zone closes before the condition runs, so a
 * convergence check is not counted as body time.
 */
std::function<void()> build_loop(LoopDescriptor const &desc, std::shared_ptr<ParamTable> params) {
    if (!desc.body) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Loop): the descriptor carries no body");
    }
    // A node a pass assembled by hand carries no live state; a private block
    // keeps it running, and it simply reports no iteration count. Callers that
    // want the count populate `state` before building, as capture does.
    std::shared_ptr<LoopState> state = desc.state != nullptr ? desc.state : std::make_shared<LoopState>();
    return [condition = desc.condition, body = desc.body, max_iterations = desc.max_iterations, state = std::move(state),
            params = std::move(params)]() {
        state->last_iteration_count = 0;
        for (size_t iter = 0; iter < max_iterations; iter++) {
            {
                WAGGLE_ZONE("iteration:{}", iter);
                detail::replay_body(*body);
            }
            state->last_iteration_count = iter + 1;
            if (!condition.resolve(params.get(), iter)) {
                break;
            }
        }
    };
}

/**
 * @brief The body, once per bound problem, and a boolean on every replay after that.
 *
 * The whole of what makes a setup node different from a loop node with one iteration is
 * here: the two guards below. A replay that finds the body already computed returns without
 * touching it, which is what "executes once per bind" means once it is expressed as a node
 * in the ordinary schedule rather than as a phase beside it.
 *
 * The key guard is the cache of Part 6.3. @ref Graph::invalidate_setup clears
 * @ref SetupState::computed on every bind, because a bind is the only event that can change
 * what the body would produce; a caller that KNOWS the new bind is the same problem says so
 * with @ref Graph::set_setup_key, and the two keys agreeing is what lets the body be skipped
 * anyway. Nothing here validates the claim, which is the trade the design records: a
 * host-provided key is cheap and trusts the host, and the alternative is hashing every bound
 * input on every bind.
 */
std::function<void()> build_setup(SetupDescriptor const &desc) {
    if (!desc.body) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Setup): the descriptor carries no body");
    }
    // As build_loop does: a node a pass assembled by hand carries no live state, and a
    // private block keeps it running rather than making the omission a crash.
    std::shared_ptr<SetupState> state = desc.state != nullptr ? desc.state : std::make_shared<SetupState>();
    return [body = desc.body, state = std::move(state)]() {
        if (state->computed) {
            return;
        }
        if (!state->pending_key.empty() && state->pending_key == state->computed_key) {
            state->computed = true;
            return;
        }
        detail::replay_body(*body);
        state->computed     = true;
        state->computed_key = state->pending_key;
    };
}

/**
 * @brief The Laplace quadrature, refitted from whatever energies are bound now.
 *
 * Everything the node needs is either in the descriptor or in the operands, which is what
 * makes the kind saveable: the rule is a closed-form function of the spectral range, so a
 * loaded graph rebuilds exactly the rule the capture would have.
 *
 * The exponentials are written rather than the points alone because the points are useless on
 * their own. What the rewrite consumes is one matrix per axis, and forming those from the
 * points would need an outer product and an elementwise exponential per axis, which is four
 * more nodes per axis to compute what this already has in registers.
 */
std::function<void()> build_laplace_quadrature(packed_gemm::ScalarType dtype, LaplaceQuadratureDescriptor const &desc, Graph &graph,
                                               std::span<TensorId const> inputs, std::span<TensorId const> outputs) {
    std::size_t const axes = inputs.size();
    if (axes == 0 || desc.signs.size() != axes || outputs.size() != axes + 3) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(LaplaceQuadrature): {} energy vector(s), {} sign(s) and {} output(s); the node wants one "
                                "energy vector and one sign per axis, and points, weights, the measured error and one exponential "
                                "matrix per axis as outputs",
                                axes, desc.signs.size(), outputs.size());
    }
    if (desc.points < 2) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(LaplaceQuadrature): the descriptor asks for {} point(s); a "
                                "trapezoidal rule needs at least two",
                                desc.points);
    }

    std::vector<OperandAccessor> energies;
    std::vector<OperandAccessor> exponentials;
    energies.reserve(axes);
    exponentials.reserve(axes);
    for (std::size_t axis = 0; axis < axes; ++axis) {
        energies.push_back(resolve_operand(graph, inputs[axis], OpKind::LaplaceQuadrature, "energy"));
        exponentials.push_back(resolve_operand(graph, outputs[axis + 3], OpKind::LaplaceQuadrature, "exponentials"));
    }
    OperandAccessor const points  = resolve_operand(graph, outputs[0], OpKind::LaplaceQuadrature, "points");
    OperandAccessor const weights = resolve_operand(graph, outputs[1], OpKind::LaplaceQuadrature, "weights");
    OperandAccessor const error   = resolve_operand(graph, outputs[2], OpKind::LaplaceQuadrature, "error");

    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (!std::is_floating_point_v<T>) {
            // A complex denominator has no spectral range to bound and no exponential integral
            // representing its reciprocal. The refusal is at the BUILD rather than in the loop
            // so that a file describing one is rejected when it is read.
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "build_executor(LaplaceQuadrature): a complex element type reached the real-only quadrature");
        } else {
            return [desc, energies, exponentials, points, weights, error]() {
                WAGGLE_ZONE("laplace_quadrature execute");

                std::vector<double> low;
                std::vector<double> high;
                std::vector<int>    signs;
                low.reserve(energies.size());
                high.reserve(energies.size());
                signs.reserve(energies.size());
                for (std::size_t axis = 0; axis < energies.size(); ++axis) {
                    auto const *impl = energies[axis].impl<T>();
                    if (impl == nullptr || impl->rank() != 1 || impl->dim(0) == 0) {
                        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                                "laplace_quadrature: axis {}'s energy operand is not a non-empty vector", axis);
                    }
                    T const          *data     = impl->data();
                    std::size_t const inc      = impl->stride(0);
                    T                 smallest = data[0];
                    T                 largest  = data[0];
                    for (std::size_t i = 1; i < impl->dim(0); ++i) {
                        smallest = std::min(smallest, data[i * inc]);
                        largest  = std::max(largest, data[i * inc]);
                    }
                    low.push_back(static_cast<double>(smallest));
                    high.push_back(static_cast<double>(largest));
                    signs.push_back(desc.signs[axis] >= 0 ? 1 : -1);
                }

                laplace::SpectralRange const  range = laplace::spectral_range(low, high, signs);
                laplace::QuadratureGrid const grid  = laplace::build_quadrature(range, desc.epsilon, static_cast<std::size_t>(desc.points));

                auto *point_impl  = points.impl<T>();
                auto *weight_impl = weights.impl<T>();
                auto *error_impl  = error.impl<T>();
                if (point_impl == nullptr || weight_impl == nullptr || error_impl == nullptr) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "laplace_quadrature: an output tensor has no storage");
                }
                if (point_impl->size() != grid.points.size() || weight_impl->size() != grid.points.size() || error_impl->size() < 1) {
                    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                            "laplace_quadrature: the rule has {} point(s) and the outputs hold {} and {}",
                                            grid.points.size(), point_impl->size(), weight_impl->size());
                }
                for (std::size_t j = 0; j < grid.points.size(); ++j) {
                    point_impl->data()[j * point_impl->stride(0)]   = static_cast<T>(grid.points[j]);
                    weight_impl->data()[j * weight_impl->stride(0)] = static_cast<T>(grid.weights[j]);
                }
                error_impl->data()[0] = static_cast<T>(laplace::measure_quadrature_error(grid));

                for (std::size_t axis = 0; axis < energies.size(); ++axis) {
                    auto const *energy = energies[axis].impl<T>();
                    auto       *target = exponentials[axis].impl<T>();
                    if (target == nullptr || target->rank() != 2 || target->dim(0) != grid.points.size() ||
                        target->dim(1) != energy->dim(0)) {
                        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "laplace_quadrature: axis {}'s exponential matrix is not [{} x {}]",
                                                axis, grid.points.size(), energy == nullptr ? 0 : energy->dim(0));
                    }
                    // The sign the exponent carries is the one the rule was built with. A
                    // uniformly negative denominator is represented by the rule for its
                    // negation, so every axis flips with it and the minus sign rides on the
                    // weights, which is what keeps the caller's own sign convention.
                    double const      sign = (desc.signs[axis] >= 0 ? 1.0 : -1.0) * (grid.negated ? -1.0 : 1.0);
                    T const          *e    = energy->data();
                    std::size_t const einc = energy->stride(0);
                    for (std::size_t j = 0; j < grid.points.size(); ++j) {
                        // Only the FIRST axis carries the weights, so the product over axes
                        // applies each weight exactly once.
                        double const scale = axis == 0 ? grid.weights[j] : 1.0;
                        for (std::size_t i = 0; i < energy->dim(0); ++i) {
                            double const exponent = -sign * grid.points[j] * static_cast<double>(e[i * einc]);
                            target->data()[j * target->stride(0) + i * target->stride(1)] = static_cast<T>(scale * std::exp(exponent));
                        }
                    }
                }
            };
        }
    });
}

/**
 * @brief ``params[name] = int64(source)``, the TENSOR arm of ``cg::write_param``.
 *
 * The source address is read on every call rather than closed over, which is
 * the whole conversion: the captured executor held a ``T &`` to the caller's
 * variable, so repointing the graph's handle for that scalar moved what every
 * analysis believed and nothing about what the write actually read.
 *
 * The @ref ParamTable is held by ``shared_ptr``, matching what capture did.
 * Reading ``Graph::params_ptr()`` per call instead would follow a later
 * ``set_params_ptr``, which is a behavior change rather than a conversion, and
 * the executor would then need a graph pointer that a graph move invalidates.
 */
std::function<void()> build_write_param(WriteParamDescriptor const &desc, std::shared_ptr<ParamTable> params,
                                        ScalarAccessor const &source) {
    return [name = desc.name, type = desc.source_type, params = std::move(params), source]() {
        WAGGLE_ZONE("write_param execute");
        if (!params) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "cg::write_param executor: no ParamTable bound to graph");
        }
        // Any T decodes through the same address; the accessor's element type
        // only picks a pointer cast, and read_param_source performs the real one.
        params->set(name, read_param_source(type, source.address<char>()));
    };
}

/**
 * @brief ``params[name] = expr``, the EXPRESSION arm of ``cg::write_param``.
 *
 * The three @ref BoundExpr arms in one builder, because they are one operation
 * reading its value three ways: a literal, another parameter, or a callback.
 * Only the last blocks a save, and @ref reconstruction_blocker says which arm a
 * node holds. The callback case reproduces the capture-baked lambda this
 * replaces exactly -- same table, same ordering, same diagnostic when no table
 * is bound.
 */
std::function<void()> build_write_param_expr(std::string name, BoundExpr expr, std::shared_ptr<ParamTable> params) {
    return [name = std::move(name), expr = std::move(expr), params = std::move(params)]() {
        WAGGLE_ZONE("write_param execute");
        if (!params) {
            EINSUMS_THROW_EXCEPTION(std::logic_error, "cg::write_param executor: no ParamTable bound to graph");
        }
        params->set(name, expr.resolve(*params));
    };
}

/**
 * @brief ``C = alpha*op(A)*op(B) + beta*C``.
 *
 * Rank-erased; the kernel is ``linear_algebra::detail::gemm`` at the
 * ``TensorImpl`` level, which is where all three ``cg::gemm`` capture overloads
 * already landed. See the dispatch-routes note in ExecutorBuilder.hpp for why
 * the higher, symmetry-aware entry is not the one to reach for.
 *
 * The prefactors are read from the descriptor's snapshots, not from a live
 * params block, because no pass rewrites a gemm's prefactors; @ref
 * GemmDescriptor states the rule and what changes when one does.
 */
std::function<void()> build_gemm(packed_gemm::ScalarType dtype, GemmDescriptor const &desc, OperandAccessor const &a,
                                 OperandAccessor const &b, OperandAccessor const &c) {
    char const ta = desc.trans_a;
    char const tb = desc.trans_b;
    // The two annotation strings the capture-baked executors emitted, chosen
    // once here rather than per call.
    bool const  transposed_a = std::tolower(static_cast<unsigned char>(ta)) != 'n';
    bool const  transposed_b = std::tolower(static_cast<unsigned char>(tb)) != 'n';
    char const *trans_label  = transposed_a ? (transposed_b ? "TT" : "TN") : (transposed_b ? "NT" : "NN");

    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        auto const alpha = as<T>(desc.alpha);
        auto const beta  = as<T>(desc.beta);
        return [alpha, beta, ta, tb, transposed_a, trans_label, a, b, c]() {
            WAGGLE_ZONE("gemm execute");
            auto const *a_impl = a.impl<T>();
            auto       *c_impl = c.impl<T>();
            WAGGLE_ANNOTATE("trans", trans_label);
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(c_impl->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(c_impl->dim(1)));
            WAGGLE_ANNOTATE("k", static_cast<std::int64_t>(transposed_a ? a_impl->dim(0) : a_impl->dim(1)));
            linear_algebra::detail::gemm(ta, tb, alpha, *a_impl, *b.impl<T>(), beta, c_impl);
        };
    });
}

/**
 * @brief ``A = V diag(W) V^T``, in place. Rank-erased; the kernel is
 *        ``linear_algebra::detail::syev``, which is what the typed and
 *        runtime-rank capture overloads both reduce to.
 *
 * Real ONLY, and refused here rather than inside the dtype dispatch. The capture
 * sites require a non-complex operand and record the complex case as
 * @ref OpKind::Heev, so a complex Syev node is a file describing an operation no
 * capture in this library can produce. Naming Heev is the only thing the reader
 * of that message can act on; letting the dispatch instantiate the complex arm
 * would reach a kernel whose eigenvalue output is a real vector the node's dtype
 * does not describe.
 *
 * ``compute_eigenvectors`` is read ONCE, at build time, because it selects
 * between two LAPACK jobs and is a structural field like a permute's index
 * lists: a pass that changes it rebuilds the executor rather than mutating it
 * under a replay.
 *
 * No vendor fence, deliberately. The capture-baked executors took none, and a
 * dot's argument for one does not carry: LAPACK's answer is not a summation
 * order the thread count reorders, and fencing here would make a rebuilt node
 * slower than the capture it replaces without making it more reproducible.
 */
std::function<void()> build_syev(packed_gemm::ScalarType dtype, SyevDescriptor const &desc, OperandAccessor const &a,
                                 OperandAccessor const &w) {
    if (detail::is_complex(dtype)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(Syev): a symmetric eigendecomposition is real, and this node names a complex operand. "
                                "The complex counterpart is Hermitian and records as OpKind::Heev");
    }

    bool const compute_eigenvectors = desc.compute_eigenvectors;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
            if (compute_eigenvectors) {
                return [a, w]() {
                    WAGGLE_ZONE("syev execute");
                    auto *matrix = a.impl<T>();
                    WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
                    linear_algebra::detail::syev<true>(matrix, w.impl<T>());
                };
            }
            return [a, w]() {
                WAGGLE_ZONE("syev execute");
                auto *matrix = a.impl<T>();
                WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
                linear_algebra::detail::syev<false>(matrix, w.impl<T>());
            };
        } else {
            // Unreachable: the guard above returned for both complex arms. The
            // branch exists because the dispatch instantiates all four.
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Syev): a complex dtype reached the real-only builder");
        }
    });
}

/**
 * @brief ``A = V diag(W) V^H``, in place. Rank-erased; the kernel is the same
 *        ``linear_algebra::detail::syev`` @ref build_syev calls, whose complex
 *        overload is LAPACK's Hermitian driver with a real ``W``.
 *
 * Complex ONLY, the mirror image of @ref build_syev's guard: a real Hermitian
 * matrix is a symmetric one, the capture sites record it as @ref OpKind::Syev,
 * and a real Heev node is a file naming the wrong kind. The node's dtype is the
 * MATRIX's, so ``W`` is read as the real type underneath it.
 *
 * ``compute_eigenvectors`` is read once, at build time, and there is no vendor
 * fence, both for the reasons @ref build_syev gives.
 */
std::function<void()> build_heev(packed_gemm::ScalarType dtype, HeevDescriptor const &desc, OperandAccessor const &a,
                                 OperandAccessor const &w) {
    if (!detail::is_complex(dtype)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(Heev): a Hermitian eigendecomposition is complex, and this node names a real operand. "
                                "The real counterpart is symmetric and records as OpKind::Syev");
    }

    bool const compute_eigenvectors = desc.compute_eigenvectors;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        if constexpr (IsComplexV<T>) {
            using Real = RemoveComplexT<T>;
            if (compute_eigenvectors) {
                return [a, w]() {
                    WAGGLE_ZONE("heev execute");
                    auto *matrix = a.impl<T>();
                    WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
                    linear_algebra::detail::syev<true>(matrix, w.impl<Real>());
                };
            }
            return [a, w]() {
                WAGGLE_ZONE("heev execute");
                auto *matrix = a.impl<T>();
                WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
                linear_algebra::detail::syev<false>(matrix, w.impl<Real>());
            };
        } else {
            // Unreachable: the guard above returned for both real arms.
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Heev): a real dtype reached the complex-only builder");
        }
    });
}

/**
 * @brief Solve ``A X = B`` in place: ``B`` becomes ``X``, ``A`` its LU factors.
 *        Rank-erased; the kernel is ``linear_algebra::detail::gesv``.
 *
 * The returned code is always zero: the kernel throws on a singular ``A``, eagerly
 * and here alike.
 */
std::function<void()> build_gesv(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &b) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, b]() {
            WAGGLE_ZONE("gesv execute");
            auto *matrix = a.impl<T>();
            auto *rhs    = b.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            // A rank-1 right-hand side is one column; dim(1) would be out of range.
            WAGGLE_ANNOTATE("nrhs", static_cast<std::int64_t>(rhs->rank() > 1 ? rhs->dim(1) : 1));
            std::ignore = linear_algebra::detail::gesv(matrix, rhs);
        };
    });
}

/**
 * @brief ``A = P L U`` in place, the interchanges into the pivot operand. Rank-erased; the
 *        kernel is ``linear_algebra::detail::getrf``, which grows the array to ``min(m, n)``.
 *
 * Throws when LAPACK reports a singular factor (``info > 0``), as a singular gesv does. The
 * eager call returns that code instead, and so may a caller who asked; a replay cannot hand it
 * to anyone, and a getrs fed the result would compute garbage without a word.
 */
std::function<void()> build_getrf(packed_gemm::ScalarType dtype, OperandAccessor const &a, PivotAccessor const &pivots) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, pivots]() {
            WAGGLE_ZONE("getrf execute");
            auto *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            int const info = linear_algebra::detail::getrf(matrix, pivots.pivots());
            if (info > 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                        "getrf: factor U({0},{0}) is exactly zero, so the matrix is singular and no solve against the "
                                        "factorization means anything",
                                        info - 1);
            }
        };
    });
}

/// ``A X = B`` in place against a getrf's factorization and pivots. Rank-erased; the kernel is
/// ``linear_algebra::detail::getrs``.
std::function<void()> build_getrs(packed_gemm::ScalarType dtype, OperandAccessor const &a, PivotAccessor const &pivots,
                                  OperandAccessor const &b) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, pivots, b]() {
            WAGGLE_ZONE("getrs execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            std::ignore = linear_algebra::detail::getrs(*matrix, *pivots.pivots(), b.impl<T>());
        };
    });
}

/// Throw for a factorization that met a leading minor that is not positive. A replay has no caller to
/// hand LAPACK's code to, and a solve against the partial factor would compute garbage without a word.
void require_positive_definite(char const *routine, int info, std::string const &name) {
    if (info > 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: '{}' is not positive definite; its leading minor of order {} is not positive",
                                routine, name, info);
    }
}

/// ``A X = B`` in place for a positive-definite A, named @p name in an error. Rank-erased; the kernel is
/// ``linear_algebra::detail::posv``.
std::function<void()> build_posv(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &b,
                                 std::string const &name) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, b, name]() {
            WAGGLE_ZONE("posv execute");
            auto *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            require_positive_definite("posv", linear_algebra::detail::posv(matrix, b.impl<T>()), name);
        };
    });
}

/// ``A = L L^H`` in place, A named @p name in an error. Rank-erased; the kernel is
/// ``linear_algebra::detail::potrf``.
std::function<void()> build_potrf(packed_gemm::ScalarType dtype, OperandAccessor const &a, std::string const &name) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, name]() {
            WAGGLE_ZONE("potrf execute");
            auto *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            require_positive_definite("potrf", linear_algebra::detail::potrf(matrix), name);
        };
    });
}

/// ``A X = B`` in place against a potrf's factor. Rank-erased; the kernel is ``linear_algebra::detail::potrs``.
std::function<void()> build_potrs(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &b) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, b]() {
            WAGGLE_ZONE("potrs execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            linear_algebra::detail::potrs(*matrix, b.impl<T>());
        };
    });
}

/// ``op(A) X = B`` in place for a triangular A, named @p name in an error. Rank-erased; the kernel is
/// ``linear_algebra::detail::trtrs``.
std::function<void()> build_trtrs(packed_gemm::ScalarType dtype, TrtrsDescriptor const &desc, OperandAccessor const &a,
                                  OperandAccessor const &b, std::string const &name) {
    if (desc.trans == '\0' || std::string_view{"ntcNTC"}.find(desc.trans) == std::string_view::npos) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Trtrs): '{}' is not a transpose flag; expected 'n', 't' or 'c'",
                                desc.trans);
    }
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [desc, a, b, name]() {
            WAGGLE_ZONE("trtrs execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            int const info = linear_algebra::detail::trtrs(desc.lower, desc.trans, desc.unit, *matrix, b.impl<T>());
            if (info > 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "trtrs: '{}' is singular; its diagonal element {} is exactly zero", name,
                                        info - 1);
            }
        };
    });
}

/// ``C = A^alpha``. Rank-erased; the kernel is ``linear_algebra::detail::pow_into``.
std::function<void()> build_pow(packed_gemm::ScalarType dtype, PowDescriptor const &desc, OperandAccessor const &a,
                                OperandAccessor const &c) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [desc, a, c]() {
            WAGGLE_ZONE("pow execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(matrix->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(1)));
            using Real = RemoveComplexT<T>;
            linear_algebra::detail::pow_into(*matrix, static_cast<Real>(desc.alpha), static_cast<Real>(desc.cutoff), c.impl<T>());
        };
    });
}

/// ``A = Q R``. Rank-erased; the kernel is ``linear_algebra::detail::qr_into``.
std::function<void()> build_qr(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &q,
                               OperandAccessor const &r) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, q, r]() {
            WAGGLE_ZONE("qr execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(matrix->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(1)));
            detail::refuse_shared_results("cg::qr", *q.impl<T>(), *r.impl<T>());
            linear_algebra::detail::qr_into(*matrix, q.impl<T>(), r.impl<T>());
        };
    });
}

/// ``A = U diag(S) V^H``. Rank-erased; the kernel is ``linear_algebra::detail::svd_into``.
std::function<void()> build_svd(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &u, OperandAccessor const &s,
                                OperandAccessor const &vt) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, u, s, vt]() {
            WAGGLE_ZONE("svd execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(matrix->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(1)));
            detail::refuse_shared_results("cg::svd", *u.impl<T>(), *s.impl<RemoveComplexT<T>>(), *vt.impl<T>());
            linear_algebra::detail::svd_into(*matrix, u.impl<T>(), s.impl<RemoveComplexT<T>>(), vt.impl<T>());
        };
    });
}

/// ``result = det(A)``. Rank-erased; the kernel is ``linear_algebra::detail::determinant``.
std::function<void()> build_det(packed_gemm::ScalarType dtype, OperandAccessor const &a, ScalarAccessor const &result) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, result]() {
            WAGGLE_ZONE("det execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(matrix->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(1)));
            *result.address<T>() = linear_algebra::detail::determinant(*matrix);
        };
    });
}

/// ``A V = B V diag(W)`` in place, B named @p name in an error. Rank-erased; the kernel is ``linear_algebra::detail::sygv``.
std::function<void()> build_sygv(packed_gemm::ScalarType dtype, SygvDescriptor const &desc, OperandAccessor const &a,
                                 OperandAccessor const &b, OperandAccessor const &w, std::string const &name) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [vectors = desc.compute_eigenvectors, a, b, w, name]() {
            WAGGLE_ZONE("sygv execute");
            auto *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            detail::refuse_shared_results("cg::sygv", *matrix, *b.impl<T>(), *w.impl<RemoveComplexT<T>>());
            linear_algebra::detail::sygv(vectors, matrix, b.impl<T>(), w.impl<RemoveComplexT<T>>(), name);
        };
    });
}

/// The least-squares or minimum-norm solution of ``A X = B`` in place, A named @p name in an error.
/// Rank-erased; the kernel is ``linear_algebra::detail::gels``.
std::function<void()> build_gels(packed_gemm::ScalarType dtype, OperandAccessor const &a, OperandAccessor const &b,
                                 std::string const &name) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a, b, name]() {
            WAGGLE_ZONE("gels execute");
            auto *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(matrix->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(1)));
            detail::refuse_shared_results("cg::gels", *matrix, *b.impl<T>());
            linear_algebra::detail::gels(matrix, b.impl<T>(), name);
        };
    });
}

/// ``A := A^{-1}``, in place. Rank-erased; the kernel is ``linear_algebra::detail::invert``.
std::function<void()> build_invert(packed_gemm::ScalarType dtype, OperandAccessor const &a) {
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a]() {
            WAGGLE_ZONE("invert execute");
            auto *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(0)));
            linear_algebra::detail::invert(matrix);
        };
    });
}

/**
 * @brief ``y = alpha*op(A)*x + beta*y``. Rank-erased; the kernel is
 *        ``linear_algebra::detail::gemv``, where both ``cg::gemv`` capture
 *        overloads already landed.
 *
 * The prefactors are the descriptor's snapshots, for the reason
 * @ref GemvDescriptor gives. The transpose character goes to the kernel exactly
 * as recorded, case included; only the annotation folds it to upper case.
 */
std::function<void()> build_gemv(packed_gemm::ScalarType dtype, GemvDescriptor const &desc, OperandAccessor const &a,
                                 OperandAccessor const &x, OperandAccessor const &y) {
    char const  ta          = desc.trans;
    char const  folded      = static_cast<char>(std::toupper(static_cast<unsigned char>(ta)));
    char const *trans_label = folded == 'T' ? "T" : (folded == 'C' ? "C" : "N");

    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        auto const alpha = as<T>(desc.alpha);
        auto const beta  = as<T>(desc.beta);
        return [alpha, beta, ta, trans_label, a, x, y]() {
            WAGGLE_ZONE("gemv execute");
            auto const *matrix = a.impl<T>();
            WAGGLE_ANNOTATE("trans", trans_label);
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(matrix->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(matrix->dim(1)));
            linear_algebra::detail::gemv(ta, alpha, *matrix, *x.impl<T>(), beta, y.impl<T>());
        };
    });
}

/**
 * @brief ``C = op(B)^T op(A) op(B)``, or ``op(B)^H op(A) op(B)``. Rank-erased; the
 *        kernel is ``linear_algebra::detail::symm_gemm``, which every typed
 *        ``symm_gemm`` and ``hermitian_symm_gemm`` reduces to.
 *
 * No symmetry descriptor is passed, so the conjugating product never takes the
 * ``symm`` / ``hemm`` switch an eager call over a declared-symmetric B can take.
 * That is the rule a built @ref OpKind::Gemm already follows; see the
 * dispatch-routes note in ExecutorBuilder.hpp. Everything else the kernel
 * reads comes from the live operands at each run, so a rebind of any operand is
 * honored.
 */
std::function<void()> build_symm_gemm(packed_gemm::ScalarType dtype, SymmGemmDescriptor const &desc, OperandAccessor const &a,
                                      OperandAccessor const &b, OperandAccessor const &c) {
    char const ta        = desc.trans_a;
    char const tb        = desc.trans_b;
    bool const conjugate = desc.conjugate;
    // Checked here rather than left to the kernel, so a file naming any other flag is refused when
    // it is loaded instead of at its first replay.
    auto const valid = [](char t) { return t == 'n' || t == 'N' || t == 't' || t == 'T'; };
    if (!valid(ta) || !valid(tb)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(SymmGemm): a transpose flag is 'n' or 't'; got {:?} and {:?}", ta,
                                tb);
    }
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [ta, tb, conjugate, a, b, c]() {
            WAGGLE_ZONE("symm_gemm execute");
            linear_algebra::detail::symm_gemm(ta, tb, conjugate, *a.impl<T>(), *b.impl<T>(), c.impl<T>());
        };
    });
}

/**
 * @brief ``result = ||A||`` under the descriptor's norm character. Rank-erased;
 *        the kernel is ``linear_algebra::detail::norm``.
 *
 * The element type is the OPERAND's, read off its accessor, and not @p dtype:
 * a norm of a complex matrix is real, so the node's own dtype, which is its
 * destination's, names the real type underneath. @p dtype is checked against
 * that instead, so a file pairing a complex operand with a complex result is
 * refused rather than written through the wrong width.
 *
 * The vendor BLAS is held to one thread, because a norm is a reduction and its
 * summation order is its thread count's; see @ref build_dot.
 *
 * @p into_tensor only picks the zone name, which tells a norm written into
 * element 0 of a tensor apart from one written through a registered scalar.
 */
std::function<void()> build_norm(packed_gemm::ScalarType dtype, NormDescriptor const &desc, OperandAccessor const &a,
                                 ScalarAccessor const &result, bool into_tensor) {
    auto const real_of = [](packed_gemm::ScalarType t) {
        switch (t) {
        case packed_gemm::ScalarType::Complex64:
            return packed_gemm::ScalarType::Float32;
        case packed_gemm::ScalarType::Complex128:
            return packed_gemm::ScalarType::Float64;
        default:
            return t;
        }
    };
    packed_gemm::ScalarType const operand = a.dtype();
    if (operand == packed_gemm::ScalarType::Unknown) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Norm): the operand's element type is unknown");
    }
    if (dtype != packed_gemm::ScalarType::Unknown && dtype != real_of(operand)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(Norm): a norm of a {} operand is {}, but this node's destination is {}", operand,
                                real_of(operand), dtype);
    }

    char const norm_type = desc.norm_type;
    return detail::dispatch_scalar_type(operand, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        using Real = RemoveComplexT<T>;
        if (into_tensor) {
            return [norm_type, a, result]() {
                WAGGLE_ZONE("norm_python execute");
                blas::SerialVendorScope const serial;
                *result.address<Real>() = linear_algebra::detail::norm(norm_type, *a.impl<T>());
            };
        }
        return [norm_type, a, result]() {
            WAGGLE_ZONE("norm execute");
            blas::SerialVendorScope const serial;
            *result.address<Real>() = linear_algebra::detail::norm(norm_type, *a.impl<T>());
        };
    });
}

/**
 * @brief ``A += alpha * x * y^T``, or ``y^H`` when the descriptor says
 *        ``conjugated``. Rank-erased; the kernels are
 *        ``linear_algebra::detail::ger`` and ``gerc``.
 *
 * The conjugation is read once, at build time, because it selects between two
 * BLAS routines rather than scaling anything.
 */
std::function<void()> build_ger(packed_gemm::ScalarType dtype, GerDescriptor const &desc, OperandAccessor const &x,
                                OperandAccessor const &y, OperandAccessor const &a) {
    bool const conjugated = desc.conjugated;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        auto const alpha = as<T>(desc.alpha);
        if (conjugated) {
            return [alpha, x, y, a]() {
                WAGGLE_ZONE("gerc execute");
                auto const *left  = x.impl<T>();
                auto const *right = y.impl<T>();
                WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(left->dim(0)));
                WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(right->dim(0)));
                linear_algebra::detail::gerc(alpha, *left, *right, a.impl<T>());
            };
        }
        return [alpha, x, y, a]() {
            WAGGLE_ZONE("ger execute");
            auto const *left  = x.impl<T>();
            auto const *right = y.impl<T>();
            WAGGLE_ANNOTATE("m", static_cast<std::int64_t>(left->dim(0)));
            WAGGLE_ANNOTATE("n", static_cast<std::int64_t>(right->dim(0)));
            linear_algebra::detail::ger(alpha, *left, *right, a.impl<T>());
        };
    });
}

// ── The grouped family ──────────────────────────────────────────────────────
//
// A grouped node is one operation over a family of members, and the operand
// lists on the node are the family: member `i` is at a fixed place in them.
// These builders read those places back and call, per member, the SAME
// rank-erased kernel the ungrouped builder above calls, which is what makes a
// node a region rewrite emitted run the arithmetic the captured node ran.
//
// The member loop is `detail::run_grouped_members` for the element-wise kinds
// and a plain loop for the two reductions, matching the capture sites: an
// element-wise member's bits do not depend on how the run was divided, while a
// reduction's summation order is its thread count's.

/// Resolve @p count operands at a fixed stride through @p ids, starting at @p first.
std::vector<OperandAccessor> resolve_members(Graph &graph, std::span<TensorId const> ids, std::size_t first, std::size_t stride,
                                             std::size_t count, OpKind kind, char const *role) {
    std::vector<OperandAccessor> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t const at = first + i * stride;
        if (at >= ids.size()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor({}): the {} list is shorter than the member count says", kind,
                                    role);
        }
        out.push_back(resolve_operand(graph, ids[at], kind, role));
    }
    return out;
}

/// ``C_i = alpha*op(A_i) op(B_i) + beta*C_i`` over members whose shapes differ.
///
/// The plan and the call itself are @ref detail::make_grouped_batched_gemm_executor,
/// the one dispatch the capture site also goes through; what this adds is
/// reading the per-member operands off the node instead of off a capture-time
/// slot list.
std::function<void()> build_grouped_batched_gemm(GroupedBatchedGemmDescriptor const &desc, Graph &graph, std::span<TensorId const> inputs,
                                                 std::span<TensorId const> outputs) {
    auto const count = static_cast<std::size_t>(desc.total);
    if (outputs.size() != count || inputs.size() < 2 * count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(GroupedBatchedGemm): {} member(s) want {} input(s) and {} output(s), and the node "
                                "carries {} and {}",
                                count, 2 * count, count, inputs.size(), outputs.size());
    }
    if (desc.blocked) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(GroupedBatchedGemm): a blocked batch writes offsets into shared bases, and the offsets "
                                "are not on the node");
    }
    detail::BatchedGemmOperands a_ops, b_ops, c_ops;
    a_ops.reserve(count);
    b_ops.reserve(count);
    c_ops.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        a_ops.push_back(
            detail::BatchedGemmOperand{.accessor = resolve_operand(graph, inputs[2 * i], OpKind::GroupedBatchedGemm, "A"), .offset = 0});
        b_ops.push_back(detail::BatchedGemmOperand{.accessor = resolve_operand(graph, inputs[2 * i + 1], OpKind::GroupedBatchedGemm, "B"),
                                                   .offset   = 0});
        c_ops.push_back(
            detail::BatchedGemmOperand{.accessor = resolve_operand(graph, outputs[i], OpKind::GroupedBatchedGemm, "C"), .offset = 0});
    }
    return detail::make_grouped_batched_gemm_executor(desc, std::move(a_ops), std::move(b_ops), std::move(c_ops));
}

/// ``result_i = sum(A_i * B_i)`` over every member, under one vendor fence.
std::function<void()> build_grouped_dot(packed_gemm::ScalarType dtype, GroupedDotDescriptor const &desc, Graph &graph,
                                        std::span<TensorId const> inputs, std::span<TensorId const> outputs) {
    auto const count = static_cast<std::size_t>(desc.total);
    if (outputs.size() != count || inputs.size() != 2 * count) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "build_executor(GroupedDot): {} member(s) want {} input(s) and {} output(s), and the node carries {} and {}", count, 2 * count,
            count, inputs.size(), outputs.size());
    }
    auto                        a = resolve_members(graph, inputs, 0, 2, count, OpKind::GroupedDot, "A");
    auto                        b = resolve_members(graph, inputs, 1, 2, count, OpKind::GroupedDot, "B");
    std::vector<ScalarAccessor> results;
    results.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        results.push_back(resolve_scalar_operand(graph, outputs[i], scalar_context(OpKind::GroupedDot), "result"));
    }
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        return [a = std::move(a), b = std::move(b), results = std::move(results)]() {
            WAGGLE_ZONE("grouped_dot execute");
            blas::SerialVendorScope const serial;
            for (std::size_t i = 0; i < results.size(); ++i) {
                *results[i].address<T>() = linear_algebra::detail::dot(*a[i].impl<T>(), *b[i].impl<T>());
            }
        };
    });
}

/// ``Y_i = alphas[i]*X_i + betas[i]*Y_i`` over every member.
///
/// No axpy fast path, which is the one place this departs from
/// @ref build_axpby: the capture site calls ``linear_algebra::axpby``
/// unconditionally, so taking BLAS's axpy for a member whose beta is one would
/// run a different kernel than the node being rebuilt ran.
std::function<void()> build_grouped_axpby(packed_gemm::ScalarType dtype, GroupedAxpbyDescriptor const &desc, Graph &graph,
                                          std::span<TensorId const> inputs, std::span<TensorId const> outputs) {
    auto const count = static_cast<std::size_t>(desc.total);
    if (outputs.size() != count || desc.alphas.size() != count || desc.betas.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "build_executor(GroupedAxpby): the descriptor names {} member(s) and the node writes {}", count,
                                outputs.size());
    }
    // The destination joins the inputs only for a member that reads it, so the
    // betas are what say where each member's source sits.
    std::vector<OperandAccessor> x;
    x.reserve(count);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (cursor >= inputs.size()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(GroupedAxpby): the input list is shorter than the members say");
        }
        x.push_back(resolve_operand(graph, inputs[cursor++], OpKind::GroupedAxpby, "X"));
        if (!is_zero(desc.betas[i])) {
            ++cursor;
        }
    }
    std::vector<OperandAccessor> y;
    y.reserve(count);
    for (auto const id : outputs) {
        y.push_back(resolve_operand(graph, id, OpKind::GroupedAxpby, "Y"));
    }
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        std::vector<T> alphas, betas;
        alphas.reserve(count);
        betas.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            alphas.push_back(as<T>(desc.alphas[i]));
            betas.push_back(as<T>(desc.betas[i]));
        }
        return [alphas = std::move(alphas), betas = std::move(betas), x = std::move(x), y = std::move(y)]() {
            WAGGLE_ZONE("grouped_axpby execute");
            for (std::size_t i = 0; i < y.size(); ++i) {
                linear_algebra::detail::axpby(alphas[i], *x[i].impl<T>(), betas[i], y[i].impl<T>());
            }
        };
    });
}

/// ``C_i = betas[i]*C_i + alphas[i]*permute(A_i)`` over every member, all under
/// one spec, and ``C_i = alphas[i]*(A_i op B_i) + betas[i]*C_i`` for the
/// grouped product and quotient. One builder for the three, matching the one
/// descriptor they share.
std::function<void()> build_grouped_elementwise(OpKind kind, packed_gemm::ScalarType dtype, GroupedElementwiseDescriptor const &desc,
                                                Graph &graph, std::span<TensorId const> inputs, std::span<TensorId const> outputs) {
    auto const count   = static_cast<std::size_t>(desc.total);
    auto const sources = kind == OpKind::GroupedPermute ? std::size_t{1} : std::size_t{2};
    if (outputs.size() != count || desc.alphas.size() != count || desc.betas.size() != count) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor({}): the descriptor names {} member(s) and the node writes {}", kind,
                                count, outputs.size());
    }
    std::vector<OperandAccessor> a, b, c;
    a.reserve(count);
    b.reserve(count);
    c.reserve(count);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (cursor + sources > inputs.size()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor({}): the input list is shorter than the members say", kind);
        }
        a.push_back(resolve_operand(graph, inputs[cursor++], kind, "A"));
        if (sources == 2) {
            b.push_back(resolve_operand(graph, inputs[cursor++], kind, "B"));
        }
        if (!is_zero(desc.betas[i])) {
            ++cursor;
        }
        c.push_back(resolve_operand(graph, outputs[i], kind, "C"));
    }

    ParsedPermuteSpec parsed;
    if (kind == OpKind::GroupedPermute) {
        if (desc.c_indices.empty() || desc.a_indices.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "build_executor(GroupedPermute): the descriptor carries no index lists, so the permutation every "
                                    "member runs is not on the node");
        }
        parsed.c_indices = desc.c_indices;
        parsed.a_indices = desc.a_indices;
        parsed.raw       = parsed.render();
    }

    bool const divide = kind == OpKind::GroupedDirectDivision;
    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::function<void()> {
        std::vector<T> alphas, betas;
        alphas.reserve(count);
        betas.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            alphas.push_back(as<T>(desc.alphas[i]));
            betas.push_back(as<T>(desc.betas[i]));
        }
        if (kind == OpKind::GroupedPermute) {
            return [parsed, alphas = std::move(alphas), betas = std::move(betas), a = std::move(a), c = std::move(c)]() {
                WAGGLE_ZONE("grouped_permute execute");
                detail::run_grouped_members(c.size(), [&](std::size_t i) {
                    dispatch::string_permute_impl<T>(parsed, betas[i], c[i].impl<T>(), alphas[i], *a[i].impl<T>());
                });
            };
        }
        return [divide, alphas = std::move(alphas), betas = std::move(betas), a = std::move(a), b = std::move(b), c = std::move(c)]() {
            WAGGLE_ZONE("grouped_elementwise execute");
            detail::run_grouped_members(c.size(), [&](std::size_t i) {
                if (divide) {
                    linear_algebra::detail::direct_division<T, T, T>(alphas[i], *a[i].impl<T>(), *b[i].impl<T>(), betas[i], c[i].impl<T>());
                } else {
                    linear_algebra::detail::direct_product<T, T, T>(alphas[i], *a[i].impl<T>(), *b[i].impl<T>(), betas[i], c[i].impl<T>());
                }
            });
        };
    });
}

/// The descriptor @p data holds, for a diagnostic.
std::string_view descriptor_name(OpData const &data) {
    return data.name();
}

/// Complain that a kind with a builder entry carries the wrong descriptor.
[[noreturn]] void wrong_descriptor(OpKind kind, OpData const &data, char const *expected) {
    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor({}): expected a {}, found {}", kind, expected, descriptor_name(data));
}

/// Complain that an operand list is shorter than the kind's convention needs.
[[noreturn]] void missing_operand(OpKind kind, char const *list, std::size_t needed, std::size_t have) {
    EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor({}): needs at least {} {}, node lists {}", kind, needed, list, have);
}

/// @p desc's @c D alternative, or a refusal naming what it holds instead.
///
/// Fourteen copies of the get_if-then-null-check idiom is what this replaces,
/// and the refusal is unchanged: @ref wrong_descriptor never returns, so the
/// reference handed back is always to a live alternative.
///
/// Callers bind the result to a named reference rather than calling it inside
/// the builder's argument list, and deliberately: argument evaluation order is
/// unspecified, so an inline call could report an unresolvable operand where
/// the hand-written checks reported the wrong descriptor.
template <typename D>
D const &expect(OpKind kind, OpData const &desc, char const *expected) {
    D const *held = desc.get_if<D>();
    if (held == nullptr) {
        wrong_descriptor(kind, desc, expected);
    }
    return *held;
}

/// Refuse when @p operands holds fewer than @p needed entries.
///
/// @p list is the list's name as the message spells it, "inputs" or "outputs".
void need(OpKind kind, char const *list, std::span<TensorId const> operands, std::size_t needed) {
    if (operands.size() < needed) {
        missing_operand(kind, list, needed, operands.size());
    }
}

} // namespace

void OperandAccessor::throw_operand_type_mismatch(packed_gemm::ScalarType held, packed_gemm::ScalarType asked) {
    EINSUMS_THROW_EXCEPTION(
        std::logic_error, "executor: an operand holding {} was read as {}; the executor was built for the wrong element type", held, asked);
}

OperandAccessor try_resolve_operand(Graph &graph, TensorId id) {
    TensorHandle const *handle = graph.find_tensor(id);
    auto const          dtype  = handle != nullptr ? handle->dtype : packed_gemm::ScalarType::Unknown;
    if (TensorSlot *slot = graph.find_slot(id); slot != nullptr && slot->ptr != nullptr && slot->impl_of != nullptr) {
        return OperandAccessor{slot, dtype};
    }
    if (handle != nullptr && handle->has_impl()) {
        return OperandAccessor{*handle->ops, handle->live_ptr(), dtype};
    }
    return OperandAccessor{};
}

OperandAccessor resolve_operand(Graph &graph, TensorId id, std::string_view context, char const *role) {
    OperandAccessor accessor = try_resolve_operand(graph, id);
    if (!accessor.valid()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: operand {} (tensor {}) exposes no rank-erased geometry; a tile-wise sparse tensor has no single "
                                "buffer to build a dense executor over",
                                context, role, id);
    }
    return accessor;
}

PivotAccessor resolve_pivot_operand(Graph &graph, TensorId id, std::string_view context) {
    TensorHandle const *handle = graph.find_tensor(id);
    if (handle == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: the pivot operand (tensor {}) is not registered in this graph", context, id);
    }
    if (!handle->lu_pivots || handle->live_ptr() == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: operand '{}' (tensor {}) is not an LU pivot array", context, handle->name, id);
    }
    return PivotAccessor{handle};
}

ScalarAccessor resolve_scalar_operand(Graph &graph, TensorId id, std::string_view context, char const *role) {
    // The tensor route first, so a destination that has a slot follows rebind()
    // and redirect_slot(); a registered raw scalar has neither and falls
    // through to its handle.
    if (OperandAccessor const accessor = try_resolve_operand(graph, id); accessor.valid()) {
        return ScalarAccessor{accessor};
    }
    if (TensorHandle const *handle = graph.find_tensor(id); handle != nullptr && handle->tensor_ptr != nullptr) {
        return ScalarAccessor{handle};
    }
    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                            "{}: scalar operand {} (tensor {}) has neither rank-erased geometry nor a registered address, so there is "
                            "nowhere to write the result",
                            context, role, id);
}

std::optional<GemmHint> derive_gemm_hint(packed_gemm::ScalarType dtype, packed_gemm::ContractionSpec const &spec, Graph &graph,
                                         TensorId a_id, TensorId b_id, TensorId c_id) {
    // Index-shape gate first: it costs three size comparisons and rejects every
    // contraction that is not a plain matrix product, so nothing below has to
    // resolve an operand for a shape it will refuse anyway.
    if (spec.a_indices.size() != 2 || spec.b_indices.size() != 2 || spec.c_indices.size() != 2 || spec.link_indices.size() != 1) {
        return std::nullopt;
    }

    // Roles: C's first index must be the one A contributes, its second the one
    // B contributes. See the header note for why a wrong hint is worse than none.
    std::string const &link = spec.link_indices[0];
    auto const         free = [&link](std::vector<std::string> const &idx) { return idx[0] == link ? idx[1] : idx[0]; };
    if (spec.c_indices[0] != free(spec.a_indices) || spec.c_indices[1] != free(spec.b_indices)) {
        return std::nullopt;
    }

    OperandAccessor const a = try_resolve_operand(graph, a_id);
    OperandAccessor const b = try_resolve_operand(graph, b_id);
    OperandAccessor const c = try_resolve_operand(graph, c_id);
    if (!a.valid() || !b.valid() || !c.valid()) {
        return std::nullopt;
    }
    // A GEMM has one element type. Operands of different types run the mixed-precision generic
    // loop, and a hint would let GEMMBatching fold the node into a batched GEMM that reads each
    // operand as C's type. An operand of unrecorded type is taken at its word, as impl<T>() takes it.
    auto const differs = [dtype](OperandAccessor const &x) { return x.dtype() != packed_gemm::ScalarType::Unknown && x.dtype() != dtype; };
    if (differs(a) || differs(b) || differs(c)) {
        return std::nullopt;
    }

    return detail::dispatch_scalar_type(dtype, [&]<typename T>(T /*tag*/) -> std::optional<GemmHint> {
        auto const *a_impl = a.impl<T>();
        auto const *b_impl = b.impl<T>();
        auto const *c_impl = c.impl<T>();
        if (a_impl == nullptr || b_impl == nullptr || c_impl == nullptr) {
            return std::nullopt;
        }
        if (a_impl->rank() != 2 || b_impl->rank() != 2 || c_impl->rank() != 2) {
            return std::nullopt;
        }
        auto const a_address = detail::matrix_address(*a_impl);
        auto const b_address = detail::matrix_address(*b_impl);
        auto const c_address = detail::matrix_address(*c_impl);
        if (!a_address || !b_address || !c_address) {
            return std::nullopt;
        }

        std::optional<GemmHint> hint{std::in_place};
        hint->scalar  = blas_scalar_of<T>();
        hint->trans_a = (spec.a_indices[0] == link) ? 'T' : 'N';
        hint->trans_b = (spec.b_indices[1] == link) ? 'T' : 'N';
        hint->m       = static_cast<int>(c_impl->dim(0));
        hint->n       = static_cast<int>(c_impl->dim(1));
        hint->k       = static_cast<int>(hint->trans_a == 'N' ? a_impl->dim(1) : a_impl->dim(0));
        hint->a       = GemmOperand{.id = a_id, .leading_dim = a_address->lead, .layout = a_address->layout};
        hint->b       = GemmOperand{.id = b_id, .leading_dim = b_address->lead, .layout = b_address->layout};
        hint->c       = GemmOperand{.id = c_id, .leading_dim = c_address->lead, .layout = c_address->layout};
        return hint;
    });
}

void refresh_gemm_hint(Graph &graph, Node &node) {
    auto *desc = node.op_data.get_if<EinsumDescriptor>();
    if (node.kind != OpKind::Einsum || desc == nullptr) {
        return;
    }
    desc->gemm_hint = std::nullopt;
    if (node.inputs.size() < 2 || node.outputs.size() != 1) {
        return;
    }
    TensorHandle const *destination = graph.find_tensor(node.outputs[0]);
    if (destination == nullptr || destination->dtype == packed_gemm::ScalarType::Unknown) {
        return;
    }
    desc->gemm_hint = derive_gemm_hint(destination->dtype, desc->spec, graph, node.inputs[0], node.inputs[1], node.outputs[0]);
}

namespace {

/// The tensor a lifecycle node's executor acts on: the declaration, wherever it lives. A copy
/// registered in the node's own graph need not carry the declaration's hooks.
/// Looked up once here too, so a node naming no tensor fails when it is built rather than when it
/// first runs.
detail::LifecycleTarget lifecycle_target(Graph &graph, DeclaredTensor const &declared, TensorId operand) {
    detail::LifecycleTarget target = declared.graph ? detail::LifecycleTarget{.graph = declared.graph, .id = declared.id}
                                                    : detail::LifecycleTarget{.graph = graph.anchor(), .id = operand};
    (void)target.handle();
    return target;
}

} // namespace

std::function<void()> build_executor(Node const &node, Graph &graph) {
    TensorId const      typed  = !node.outputs.empty() ? node.outputs.front() : (!node.inputs.empty() ? node.inputs.front() : 0);
    TensorHandle const *handle = typed != 0 ? graph.find_tensor(typed) : nullptr;
    auto const          dtype  = handle != nullptr ? handle->dtype : packed_gemm::ScalarType::Unknown;
    auto const          rank   = handle != nullptr ? handle->rank : std::size_t{0};
    return build_executor(node.kind, dtype, rank, node.op_data, graph, node.inputs, node.outputs);
}

bool may_build(OpKind kind) noexcept {
    return kind == OpKind::Custom || is_reconstructible(kind) || is_rebuild_only(kind);
}

bool is_rebuild_only(OpKind kind) noexcept {
    return is_grouped_raisable(kind) || kind == OpKind::DenominatorEinsum || kind == OpKind::Materialize || kind == OpKind::Free ||
           kind == OpKind::Initialize || kind == OpKind::DiskRead || kind == OpKind::DiskWrite;
}

std::string reconstruction_blocker(Node const &node) {
    // A Custom node carrying a registered descriptor is rebuilt by its codec.
    if (node.kind == OpKind::Custom && find_descriptor_codec(node.op_data.name()) != nullptr) {
        return {};
    }
    if (!is_reconstructible(node.kind)) {
        // The batched family is held back for a reason worth stating, because "not yet" reads
        // as an oversight and this one is a decision. A grouped batch partitions its members
        // by SHAPE at capture and reorders the operand lists to match, so its descriptor is a
        // function of one problem's extents; saving it would freeze that problem into the
        // file, which is exactly what the structure/tuning split forbids (batching
        // is never saved, and a grouping chosen on one machine is wrong on another). Making it
        // reconstructible therefore means saving the ALGEBRAIC form and re-grouping on load,
        // not teaching the descriptor to serialize itself.
        switch (node.kind) {
        case OpKind::BatchedGemm:
        case OpKind::GroupedBatchedGemm:
            return "batched forms are a resource decision and are deliberately not saved; capture the "
                   "per-member operations and let the resource phase group them";
        case OpKind::Materialize:
        case OpKind::Free:
        case OpKind::Initialize:
            return "lifecycle nodes are placed by the resource phase for one machine and are deliberately not saved; "
                   "save before that phase and run it again after loading";
        case OpKind::DenominatorEinsum:
            return "a fused denominator is a resource decision and is deliberately not saved; save before the resource phase, "
                   "which holds the outer sum, the division and their consumer, and run it again after loading";
        case OpKind::DiskRead:
        case OpKind::DiskWrite:
            return "storage transfers are placed by the resource phase for one machine, or carry an executor the caller "
                   "wrote, and are not saved";
        default:
            break;
        }
        return "kind not yet reconstructible";
    }
    switch (node.kind) {
    case OpKind::Scale:
        return node.op_data.holds<ScaleDescriptor>()
                   ? std::string{}
                   : fmt::format("Scale: expected a ScaleDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Permute:
        return node.op_data.holds<PermuteDescriptor>()
                   ? std::string{}
                   : fmt::format("Permute: expected a PermuteDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Transpose:
        // A transpose is fully described by its kind, dtype, rank and operands;
        // anything else on op_data means the node is not the transpose it claims.
        return node.op_data.empty() ? std::string{}
                                    : fmt::format("Transpose: expected no descriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Axpby:
        return node.op_data.holds<AxpbyDescriptor>()
                   ? std::string{}
                   : fmt::format("Axpby: expected an AxpbyDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::DirectProduct:
    case OpKind::DirectDivision:
        if (node.op_data.holds<ElementwiseBinaryDescriptor>()) {
            return {};
        }
        if (node.op_data.holds<TiledElementwiseDescriptor>()) {
            return fmt::format("{}: tiled variant, whose per-tile kernel has no builder entry", node.kind);
        }
        return fmt::format("{}: expected an ElementwiseBinaryDescriptor, found {}", node.kind, descriptor_name(node.op_data));
    case OpKind::Einsum:
        return node.op_data.holds<EinsumDescriptor>()
                   ? std::string{}
                   : fmt::format("Einsum: expected an EinsumDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Dot:
        if (node.op_data.holds<DotDescriptor>()) {
            return {};
        }
        if (node.op_data.holds<TiledDotDescriptor>()) {
            return "Dot: tiled variant, whose per-tile reduction has no builder entry";
        }
        return fmt::format("Dot: expected a DotDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Trace:
        // The empty TraceDescriptor records nothing and is required anyway: it
        // is what separates the dense trace from the tiled one, which shares
        // the kind and reduces over a grid. See TraceDescriptor.
        return node.op_data.holds<TraceDescriptor>()
                   ? std::string{}
                   : fmt::format("Trace: expected a TraceDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Alloc:
        return node.op_data.holds<AllocDescriptor>()
                   ? std::string{}
                   : fmt::format("Alloc: expected an AllocDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::WriteParam: {
        auto const *desc = node.op_data.get_if<WriteParamDescriptor>();
        if (desc == nullptr) {
            return fmt::format("WriteParam: expected a WriteParamDescriptor, found {}", descriptor_name(node.op_data));
        }
        // The kind's bit is true and this ARM is still not saveable. See the
        // note on is_reconstructible: a callback is one of the four closures a
        // node can carry, and only the Const and Param arms of the
        // BoundExpr that replaced it are content a file can carry.
        if (desc->source_expr.has_value() && desc->source_expr->is_callback()) {
            return "WriteParam: callback arm, whose source is a std::function a saved graph cannot hold";
        }
        return {};
    }
    case OpKind::Gemm:
        return node.op_data.holds<GemmDescriptor>()
                   ? std::string{}
                   : fmt::format("Gemm: expected a GemmDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::ElementwiseMaxMin:
        return node.op_data.holds<ElementwiseMaxMinDescriptor>()
                   ? std::string{}
                   : fmt::format("ElementwiseMaxMin: expected an ElementwiseMaxMinDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::ReduceAxes:
        return node.op_data.holds<ReduceAxesDescriptor>()
                   ? std::string{}
                   : fmt::format("ReduceAxes: expected a ReduceAxesDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Compare:
        return node.op_data.holds<CompareDescriptor>()
                   ? std::string{}
                   : fmt::format("Compare: expected a CompareDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Select:
        return node.op_data.holds<SelectDescriptor>()
                   ? std::string{}
                   : fmt::format("Select: expected a SelectDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Elementwise:
        return node.op_data.holds<ElementwiseDescriptor>()
                   ? std::string{}
                   : fmt::format("Elementwise: expected an ElementwiseDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::UnaryEinsum:
        return node.op_data.holds<UnaryEinsumDescriptor>()
                   ? std::string{}
                   : fmt::format("UnaryEinsum: expected a UnaryEinsumDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Scan:
        return node.op_data.holds<ScanDescriptor>()
                   ? std::string{}
                   : fmt::format("Scan: expected a ScanDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::ElementTransform:
        // The lambda-taking capture overloads record no descriptor, which is
        // not an oversight: a closure has no name a file could carry. The
        // message names the fix rather than the field, because "the field is
        // missing" is not something a user can act on.
        if (node.op_data.holds<ElementTransformDescriptor>()) {
            return {};
        }
        if (node.op_data.empty()) {
            return "ElementTransform: the kernel is an anonymous closure; register a named op with element_ops::register_op and "
                   "capture with cg::element_transform(C, name)";
        }
        return fmt::format("ElementTransform: expected an ElementTransformDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Conditional: {
        auto const *desc = node.op_data.get_if<ConditionalDescriptor>();
        if (desc == nullptr) {
            return fmt::format("Conditional: expected a ConditionalDescriptor, found {}", descriptor_name(node.op_data));
        }
        // Holding a SUBGRAPH is deliberately not a blocker. Whether that
        // subgraph can be written is a question about the subgraph, and
        // reporting it here would name the wrong node.
        if (desc->predicate.names_a_closure()) {
            return "Conditional: callback predicate, which is a std::function a saved graph cannot hold; a comparison over "
                   "parameters or a gate flag is the data-shaped spelling";
        }
        return {};
    }
    case OpKind::Loop: {
        auto const *desc = node.op_data.get_if<LoopDescriptor>();
        if (desc == nullptr) {
            return fmt::format("Loop: expected a LoopDescriptor, found {}", descriptor_name(node.op_data));
        }
        if (desc->condition.names_a_closure()) {
            return "Loop: callback condition, which is a std::function a saved graph cannot hold; a comparison over parameters or "
                   "over the iteration index is the data-shaped spelling";
        }
        return {};
    }
    case OpKind::Syev:
        // The kind covers a dense decomposition and a tiled one, and the tiled capture site
        // records NO descriptor, so "no descriptor" here is what a per-block syev looks like
        // rather than a field someone forgot to fill in. The message says both, because
        // "expected a SyevDescriptor" alone sends the reader hunting for a writer bug.
        return node.op_data.holds<SyevDescriptor>()
                   ? std::string{}
                   : fmt::format("Syev: expected a SyevDescriptor, found {}; the tiled variant records none, and its per-block "
                                 "decomposition has no builder entry",
                                 descriptor_name(node.op_data));
    case OpKind::Heev:
        // The same split as Syev's, for the same reason: the tiled heev records no descriptor.
        return node.op_data.holds<HeevDescriptor>()
                   ? std::string{}
                   : fmt::format("Heev: expected a HeevDescriptor, found {}; the tiled variant records none, and its per-block "
                                 "decomposition has no builder entry",
                                 descriptor_name(node.op_data));
    case OpKind::SymmGemm:
        return node.op_data.holds<SymmGemmDescriptor>()
                   ? std::string{}
                   : fmt::format("SymmGemm: expected a SymmGemmDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Norm:
        // The tiled and block-sparse norms share the kind and record no descriptor, as the
        // tiled syev does, because they reduce over a grid of buffers.
        return node.op_data.holds<NormDescriptor>()
                   ? std::string{}
                   : fmt::format("Norm: expected a NormDescriptor, found {}; the tiled and block variants record none, and their "
                                 "per-block reduction has no builder entry",
                                 descriptor_name(node.op_data));
    case OpKind::Gesv:
        return node.op_data.holds<GesvDescriptor>()
                   ? std::string{}
                   : fmt::format("Gesv: expected a GesvDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Getrf:
        return node.op_data.holds<GetrfDescriptor>()
                   ? std::string{}
                   : fmt::format("Getrf: expected a GetrfDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Getrs:
        return node.op_data.holds<GetrsDescriptor>()
                   ? std::string{}
                   : fmt::format("Getrs: expected a GetrsDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Posv:
        return node.op_data.holds<PosvDescriptor>()
                   ? std::string{}
                   : fmt::format("Posv: expected a PosvDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Potrf:
        return node.op_data.holds<PotrfDescriptor>()
                   ? std::string{}
                   : fmt::format("Potrf: expected a PotrfDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Potrs:
        return node.op_data.holds<PotrsDescriptor>()
                   ? std::string{}
                   : fmt::format("Potrs: expected a PotrsDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Trtrs:
        return node.op_data.holds<TrtrsDescriptor>()
                   ? std::string{}
                   : fmt::format("Trtrs: expected a TrtrsDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Pow:
        return node.op_data.holds<PowDescriptor>() ? std::string{}
                                                   : fmt::format("Pow: expected a PowDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Qr:
        return node.op_data.holds<QrDescriptor>() ? std::string{}
                                                  : fmt::format("Qr: expected a QrDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Svd:
        return node.op_data.holds<SvdDescriptor>() ? std::string{}
                                                   : fmt::format("Svd: expected a SvdDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Det:
        return node.op_data.holds<DetDescriptor>() ? std::string{}
                                                   : fmt::format("Det: expected a DetDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Sygv:
        return node.op_data.holds<SygvDescriptor>()
                   ? std::string{}
                   : fmt::format("Sygv: expected a SygvDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Gels:
        return node.op_data.holds<GelsDescriptor>()
                   ? std::string{}
                   : fmt::format("Gels: expected a GelsDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Invert:
        return node.op_data.holds<InvertDescriptor>()
                   ? std::string{}
                   : fmt::format("Invert: expected an InvertDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Gemv:
        return node.op_data.holds<GemvDescriptor>()
                   ? std::string{}
                   : fmt::format("Gemv: expected a GemvDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::Ger:
        return node.op_data.holds<GerDescriptor>() ? std::string{}
                                                   : fmt::format("Ger: expected a GerDescriptor, found {}", descriptor_name(node.op_data));
    case OpKind::LaplaceQuadrature: {
        auto const *desc = node.op_data.get_if<LaplaceQuadratureDescriptor>();
        if (desc == nullptr) {
            return fmt::format("LaplaceQuadrature: expected a LaplaceQuadratureDescriptor, found {}", descriptor_name(node.op_data));
        }
        // The whole node is the descriptor plus its operands, and every field of it is a
        // number. That is the point of the kind existing: the rule it refits is a closed-form
        // function of the bound energies, so nothing about it has to be remembered by the
        // process that reads the file.
        return {};
    }
    case OpKind::Setup: {
        auto const *desc = node.op_data.get_if<SetupDescriptor>();
        if (desc == nullptr) {
            return fmt::format("Setup: expected a SetupDescriptor, found {}", descriptor_name(node.op_data));
        }
        // Nothing else to check. A setup node's only data is its body, and the body's own
        // nodes are reported separately by the recursive blocker walk; the live state is
        // deliberately not written, because a loaded graph has not fitted anything yet.
        return {};
    }
    default:
        break;
    }
    return "kind not yet reconstructible";
}

namespace {

/// Append the blockers of @p graph and, recursively, of every Loop body,
/// Conditional branch and Setup body below it, tagging each with the path that
/// reaches it.
///
/// Recursion is written out here rather than delegated to
/// ``Graph::for_each_subgraph``, which visits one level and hands the visitor
/// only the sub-graph: the path needs the control-flow NODE that owns the body,
/// and that is exactly what the visitor cannot see.
// NOLINTNEXTLINE(misc-no-recursion): control-flow bodies nest, so the walk over them does too.
void collect_blockers(Graph const &graph, std::string const &path, std::vector<SerializabilityBlocker> &out) {
    // NOLINTNEXTLINE(misc-no-recursion): see above.
    auto descend = [&](Graph const *sub, std::string const &step) {
        if (sub != nullptr) {
            collect_blockers(*sub, path.empty() ? step : path + "/" + step, out);
        }
    };

    // A tensor initialized by a fill function is code no file can carry. It is reported at the
    // first node that touches it, once, so the report stays one entry per blocking node.
    std::unordered_set<TensorId> filled_reported;
    auto const                   filled_tensor_of = [&graph, &filled_reported](Node const &node) -> TensorHandle const                   *{
        for (auto const &ids : {std::cref(node.inputs), std::cref(node.outputs)}) {
            for (TensorId const id : ids.get()) {
                TensorHandle const *handle = graph.find_tensor(id);
                if (handle != nullptr && handle->init_kind == InitKind::Custom && filled_reported.insert(id).second) {
                    return handle;
                }
            }
        }
        return nullptr;
    };

    for (auto const &node : graph.nodes()) {
        std::string reason = reconstruction_blocker(node);
        if (TensorHandle const *filled = reason.empty() ? filled_tensor_of(node) : nullptr; filled != nullptr) {
            reason = fmt::format("touches tensor '{}', which is initialized by a fill function (declare_tensor_filled) that a saved "
                                 "graph cannot carry; declare it without one and bind its contents after loading",
                                 filled->name);
        }
        if (!reason.empty()) {
            out.push_back(SerializabilityBlocker{.node_id       = node.id,
                                                 .label         = node.label,
                                                 .kind_name     = std::string{op_kind_name(node.kind)},
                                                 .reason        = std::move(reason),
                                                 .subgraph_path = path});
        }

        if (auto const *loop = node.op_data.get_if<LoopDescriptor>()) {
            descend(loop->body.get(), fmt::format("loop({})", node.label));
        } else if (auto const *cond = node.op_data.get_if<ConditionalDescriptor>()) {
            descend(cond->then_branch.get(), fmt::format("then({})", node.label));
            descend(cond->else_branch.get(), fmt::format("else({})", node.label));
        } else if (auto const *setup = node.op_data.get_if<SetupDescriptor>()) {
            descend(setup->body.get(), fmt::format("setup({})", node.label));
        }
    }
}

} // namespace

std::vector<SerializabilityBlocker> Graph::serializability_report() const {
    std::vector<SerializabilityBlocker> blockers;
    collect_blockers(*this, std::string{}, blockers);
    return blockers;
}

std::function<void()> build_executor(OpKind kind, packed_gemm::ScalarType dtype, std::size_t rank, OpData const &desc, Graph &graph,
                                     std::span<TensorId const> inputs, std::span<TensorId const> outputs) {
    // A descriptor declared outside this library is built by the codec registered for it, which
    // sets its own conventions for the operand lists and the rank.
    if (kind == OpKind::Custom) {
        if (DescriptorCodec const *codec = find_descriptor_codec(desc.name()); codec != nullptr) {
            return codec->build(desc, graph, dtype, rank, inputs, outputs);
        }
    }

    // Rank is keyed on the DESTINATION, and several kinds legitimately have a
    // rank-0 one: an einsum whose spec has no C indices ("<- i ; i", or the full trace "<- i,i"), a dot, a
    // trace, a norm and a determinant writing a registered scalar, a max_axes or min_axes over every axis, a
    // write_param, whose destination is a
    // ParamTable entry that no tensor names at all, and the two control-flow
    // kinds, which have no tensor destination of any rank. Rank is not
    // dispatched on anyway; see the header. The lifecycle kinds name a tensor of any rank,
    // a registered scalar included, and do nothing that depends on it.
    bool const scalar_destination_ok =
        kind == OpKind::Einsum || kind == OpKind::UnaryEinsum || kind == OpKind::DenominatorEinsum || kind == OpKind::Elementwise ||
        kind == OpKind::Dot || kind == OpKind::Trace || kind == OpKind::Norm || kind == OpKind::Det || kind == OpKind::ReduceAxes ||
        kind == OpKind::WriteParam || is_control_flow(kind) || is_lifecycle(kind) || kind == OpKind::DiskRead || kind == OpKind::DiskWrite;
    if (rank == 0 && !scalar_destination_ok) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor({}): rank must be at least 1", kind);
    }

    switch (kind) {
    case OpKind::Scale: {
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<ScaleDescriptor>(kind, desc, "ScaleDescriptor");
        return build_scale(dtype, d, resolve_operand(graph, outputs[0], kind, "A"));
    }
    case OpKind::Permute: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<PermuteDescriptor>(kind, desc, "PermuteDescriptor");
        return build_permute(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Transpose: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        if (rank != 2) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Transpose): rank must be 2, got {}", rank);
        }
        return build_transpose(dtype, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Axpby: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<AxpbyDescriptor>(kind, desc, "AxpbyDescriptor");
        return build_axpby(dtype, d, resolve_operand(graph, inputs[0], kind, "X"), resolve_operand(graph, outputs[0], kind, "Y"));
    }
    // The grouped family. Building one of these is a different question from
    // SAVING one: @ref reconstruction_blocker still refuses a grouped batch,
    // because a group table is a function of one problem's extents, while a
    // region rewrite lowering a term it just raised has the live operands in
    // front of it and rebuilds the table from them.
    case OpKind::GroupedBatchedGemm: {
        auto const &d = expect<GroupedBatchedGemmDescriptor>(kind, desc, "GroupedBatchedGemmDescriptor");
        return build_grouped_batched_gemm(d, graph, inputs, outputs);
    }
    case OpKind::GroupedDot: {
        auto const &d = expect<GroupedDotDescriptor>(kind, desc, "GroupedDotDescriptor");
        return build_grouped_dot(dtype, d, graph, inputs, outputs);
    }
    case OpKind::GroupedAxpby: {
        auto const &d = expect<GroupedAxpbyDescriptor>(kind, desc, "GroupedAxpbyDescriptor");
        return build_grouped_axpby(dtype, d, graph, inputs, outputs);
    }
    case OpKind::GroupedPermute:
    case OpKind::GroupedDirectProduct:
    case OpKind::GroupedDirectDivision: {
        auto const &d = expect<GroupedElementwiseDescriptor>(kind, desc, "GroupedElementwiseDescriptor");
        return build_grouped_elementwise(kind, dtype, d, graph, inputs, outputs);
    }
    case OpKind::DirectProduct:
    case OpKind::DirectDivision: {
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<ElementwiseBinaryDescriptor>(kind, desc, "ElementwiseBinaryDescriptor");
        return build_elementwise_binary(kind, dtype, d, resolve_operand(graph, inputs[0], kind, "A"),
                                        resolve_operand(graph, inputs[1], kind, "B"), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Einsum: {
        // A repeated destination in inputs[2] is the RMW convention, not a
        // fourth operand, so only the leading two inputs are read here.
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<EinsumDescriptor>(kind, desc, "EinsumDescriptor");
        return build_einsum(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, inputs[1], kind, "B"),
                            resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Dot: {
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<DotDescriptor>(kind, desc, "DotDescriptor");
        return build_dot(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, inputs[1], kind, "B"),
                         resolve_scalar_operand(graph, outputs[0], scalar_context(kind), "result"));
    }
    case OpKind::Trace: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        // The descriptor carries nothing a trace reads; it is checked so that a
        // node holding the wrong one is refused rather than run.
        (void)expect<TraceDescriptor>(kind, desc, "TraceDescriptor");
        return build_trace(dtype, resolve_operand(graph, inputs[0], kind, "A"),
                           resolve_scalar_operand(graph, outputs[0], scalar_context(kind), "result"));
    }
    case OpKind::WriteParam: {
        auto const &d = expect<WriteParamDescriptor>(kind, desc, "WriteParamDescriptor");
        // The expression arm carries its own value and names no operand; the
        // tensor arm reads inputs[0]. Both rebuild here, and only the Callback
        // arm of the expression blocks a SAVE - see reconstruction_blocker.
        if (d.source_expr.has_value()) {
            return build_write_param_expr(d.name, d.source_expr.value(), graph.params_ptr());
        }
        need(kind, "inputs", inputs, 1);
        return build_write_param(d, graph.params_ptr(), resolve_scalar_operand(graph, inputs[0], scalar_context(kind), "source"));
    }
    case OpKind::Gemm: {
        // C repeated in inputs[2] is the RMW convention of an accumulating
        // gemm, not a fourth operand; only the leading two inputs are read.
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<GemmDescriptor>(kind, desc, "GemmDescriptor");
        return build_gemm(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, inputs[1], kind, "B"),
                          resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::ElementwiseMaxMin: {
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<ElementwiseMaxMinDescriptor>(kind, desc, "ElementwiseMaxMinDescriptor");
        return build_elementwise_max_min(dtype, d, resolve_operand(graph, inputs[0], kind, "A"),
                                         resolve_operand(graph, inputs[1], kind, "B"), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::ReduceAxes: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<ReduceAxesDescriptor>(kind, desc, "ReduceAxesDescriptor");
        return build_reduce_axes(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "out"));
    }
    case OpKind::Compare: {
        auto const &d = expect<CompareDescriptor>(kind, desc, "CompareDescriptor");
        // The scalar form names one operand; its right-hand side is the descriptor's number.
        need(kind, "inputs", inputs, d.scalar.has_value() ? 1 : 2);
        need(kind, "outputs", outputs, 1);
        std::optional<OperandAccessor> b;
        if (!d.scalar.has_value()) {
            b = resolve_operand(graph, inputs[1], kind, "B");
        }
        return build_compare(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), b, resolve_operand(graph, outputs[0], kind, "out"));
    }
    case OpKind::Select: {
        need(kind, "inputs", inputs, 3);
        need(kind, "outputs", outputs, 1);
        (void)expect<SelectDescriptor>(kind, desc, "SelectDescriptor");
        return build_select(dtype, resolve_operand(graph, inputs[0], kind, "mask"), resolve_operand(graph, inputs[1], kind, "A"),
                            resolve_operand(graph, inputs[2], kind, "B"), resolve_operand(graph, outputs[0], kind, "out"));
    }
    case OpKind::Elementwise: {
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<ElementwiseDescriptor>(kind, desc, "ElementwiseDescriptor");
        need(kind, "inputs", inputs, d.operand_indices.size());
        if (d.c_indices.size() != rank) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Elementwise): {} output indices for a rank-{} node",
                                    d.c_indices.size(), rank);
        }
        if (std::string const problem = element_expr_problem(d.expr, d.operand_indices.size()); !problem.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Elementwise): {}", problem);
        }
        std::vector<OperandAccessor> operands;
        for (std::size_t k = 0; k < d.operand_indices.size(); ++k) {
            operands.push_back(resolve_operand(graph, inputs[k], kind, "operand"));
        }
        return build_elementwise(dtype, d, std::move(operands), resolve_operand(graph, outputs[0], kind, "out"));
    }
    case OpKind::UnaryEinsum: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<UnaryEinsumDescriptor>(kind, desc, "UnaryEinsumDescriptor");
        // A scalar output may be a one-element rank-1 tensor, as for the two-operand einsum.
        if (d.c_indices.size() != rank && !(d.c_indices.empty() && rank == 1)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(UnaryEinsum): {} output indices for a rank-{} node",
                                    d.c_indices.size(), rank);
        }
        return build_unary_einsum(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::DenominatorEinsum: {
        need(kind, "outputs", outputs, 1);
        auto const       &d        = expect<DenominatorEinsumDescriptor>(kind, desc, "DenominatorEinsumDescriptor");
        std::size_t const operands = d.b_indices.empty() ? 1 : 2;
        // A trailing destination is the read-modify-write convention, not an energy vector.
        need(kind, "inputs", inputs, operands + d.denominator_indices.size());
        if (d.c_indices.size() != rank && !(d.c_indices.empty() && rank == 1)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(DenominatorEinsum): {} output indices for a rank-{} node",
                                    d.c_indices.size(), rank);
        }
        std::vector<OperandAccessor> ops;
        std::vector<OperandAccessor> energies;
        for (std::size_t k = 0; k < operands; ++k) {
            ops.push_back(resolve_operand(graph, inputs[k], kind, k == 0 ? "A" : "B"));
        }
        for (std::size_t k = 0; k < d.denominator_indices.size(); ++k) {
            energies.push_back(resolve_operand(graph, inputs[operands + k], kind, "energy"));
        }
        return build_denominator_einsum(dtype, d, std::move(ops), std::move(energies), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Scan: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<ScanDescriptor>(kind, desc, "ScanDescriptor");
        if (d.axis >= rank) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(Scan): axis {} is out of range for a rank-{} node", d.axis,
                                    rank);
        }
        return build_scan(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "out"));
    }
    case OpKind::ElementTransform: {
        auto const &d = expect<ElementTransformDescriptor>(kind, desc, "ElementTransformDescriptor");
        need(kind, "outputs", outputs, 1);
        return build_element_transform(dtype, d, resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Syev: {
        // A is listed in BOTH lists because it is decomposed in place, so the matrix operand
        // is read from outputs[0] and never from inputs[0]: a pass that rewrote the input
        // list would otherwise silently move which buffer gets overwritten. W is outputs[1].
        need(kind, "outputs", outputs, 2);
        auto const &d = expect<SyevDescriptor>(kind, desc, "SyevDescriptor");
        return build_syev(dtype, d, resolve_operand(graph, outputs[0], kind, "A"), resolve_operand(graph, outputs[1], kind, "W"));
    }
    case OpKind::Heev: {
        // Laid out as Syev is: A in both lists and read from outputs[0], W as outputs[1].
        need(kind, "outputs", outputs, 2);
        auto const &d = expect<HeevDescriptor>(kind, desc, "HeevDescriptor");
        return build_heev(dtype, d, resolve_operand(graph, outputs[0], kind, "A"), resolve_operand(graph, outputs[1], kind, "W"));
    }
    case OpKind::SymmGemm: {
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<SymmGemmDescriptor>(kind, desc, "SymmGemmDescriptor");
        return build_symm_gemm(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, inputs[1], kind, "B"),
                               resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Norm: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<NormDescriptor>(kind, desc, "NormDescriptor");
        // The destination is element 0 of a tensor or a registered raw scalar, exactly as a
        // dot's is; the tensor route is the one resolve_scalar_operand tries first.
        bool const into_tensor = try_resolve_operand(graph, outputs[0]).valid();
        return build_norm(dtype, d, resolve_operand(graph, inputs[0], kind, "A"),
                          resolve_scalar_operand(graph, outputs[0], scalar_context(kind), "result"), into_tensor);
    }
    case OpKind::Gesv: {
        // Both operands are overwritten, so both are listed as inputs AND outputs, and both are
        // read from the output list for the reason the Syev case gives.
        need(kind, "outputs", outputs, 2);
        (void)expect<GesvDescriptor>(kind, desc, "GesvDescriptor");
        return build_gesv(dtype, resolve_operand(graph, outputs[0], kind, "A"), resolve_operand(graph, outputs[1], kind, "B"));
    }
    case OpKind::Getrf: {
        // A is decomposed in place, so it is read from outputs[0] for the reason the Syev case
        // gives; the pivot operand is outputs[1].
        need(kind, "outputs", outputs, 2);
        (void)expect<GetrfDescriptor>(kind, desc, "GetrfDescriptor");
        return build_getrf(dtype, resolve_operand(graph, outputs[0], kind, "A"),
                           resolve_pivot_operand(graph, outputs[1], scalar_context(kind)));
    }
    case OpKind::Getrs: {
        // inputs are A, the pivots and then B, which the solve reads and overwrites; B is read
        // from outputs[0], the buffer the solution lands in.
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        (void)expect<GetrsDescriptor>(kind, desc, "GetrsDescriptor");
        return build_getrs(dtype, resolve_operand(graph, inputs[0], kind, "A"),
                           resolve_pivot_operand(graph, inputs[1], scalar_context(kind)), resolve_operand(graph, outputs[0], kind, "B"));
    }
    case OpKind::Posv: {
        // Both operands are overwritten, so both are read from the output list, as Gesv's are.
        need(kind, "outputs", outputs, 2);
        (void)expect<PosvDescriptor>(kind, desc, "PosvDescriptor");
        return build_posv(dtype, resolve_operand(graph, outputs[0], kind, "A"), resolve_operand(graph, outputs[1], kind, "B"),
                          graph.tensor(outputs[0]).name);
    }
    case OpKind::Potrf: {
        need(kind, "outputs", outputs, 1);
        (void)expect<PotrfDescriptor>(kind, desc, "PotrfDescriptor");
        return build_potrf(dtype, resolve_operand(graph, outputs[0], kind, "A"), graph.tensor(outputs[0]).name);
    }
    case OpKind::Potrs: {
        // inputs are the factor and then B, which the solve reads and overwrites; B is read from
        // outputs[0], the buffer the solution lands in.
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        (void)expect<PotrsDescriptor>(kind, desc, "PotrsDescriptor");
        return build_potrs(dtype, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "B"));
    }
    case OpKind::Trtrs: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<TrtrsDescriptor>(kind, desc, "TrtrsDescriptor");
        return build_trtrs(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "B"),
                           graph.tensor(inputs[0]).name);
    }
    case OpKind::Pow: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<PowDescriptor>(kind, desc, "PowDescriptor");
        return build_pow(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "C"));
    }
    case OpKind::Qr: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 2);
        (void)expect<QrDescriptor>(kind, desc, "QrDescriptor");
        return build_qr(dtype, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "Q"),
                        resolve_operand(graph, outputs[1], kind, "R"));
    }
    case OpKind::Svd: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 3);
        (void)expect<SvdDescriptor>(kind, desc, "SvdDescriptor");
        return build_svd(dtype, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, outputs[0], kind, "U"),
                         resolve_operand(graph, outputs[1], kind, "S"), resolve_operand(graph, outputs[2], kind, "Vt"));
    }
    case OpKind::Det: {
        need(kind, "inputs", inputs, 1);
        need(kind, "outputs", outputs, 1);
        (void)expect<DetDescriptor>(kind, desc, "DetDescriptor");
        return build_det(dtype, resolve_operand(graph, inputs[0], kind, "A"),
                         resolve_scalar_operand(graph, outputs[0], scalar_context(kind), "result"));
    }
    case OpKind::Sygv: {
        // A and B are overwritten, so both are read from the output list for the reason the Syev case gives.
        need(kind, "outputs", outputs, 3);
        auto const &d = expect<SygvDescriptor>(kind, desc, "SygvDescriptor");
        return build_sygv(dtype, d, resolve_operand(graph, outputs[0], kind, "A"), resolve_operand(graph, outputs[1], kind, "B"),
                          resolve_operand(graph, outputs[2], kind, "W"), graph.tensor(outputs[1]).name);
    }
    case OpKind::Gels: {
        need(kind, "outputs", outputs, 2);
        (void)expect<GelsDescriptor>(kind, desc, "GelsDescriptor");
        return build_gels(dtype, resolve_operand(graph, outputs[0], kind, "A"), resolve_operand(graph, outputs[1], kind, "B"),
                          graph.tensor(outputs[0]).name);
    }
    case OpKind::Invert: {
        need(kind, "outputs", outputs, 1);
        (void)expect<InvertDescriptor>(kind, desc, "InvertDescriptor");
        return build_invert(dtype, resolve_operand(graph, outputs[0], kind, "A"));
    }
    case OpKind::Gemv: {
        // y repeated in inputs[2] is the RMW convention of an accumulating gemv, not a third
        // operand; only the leading two inputs are read.
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<GemvDescriptor>(kind, desc, "GemvDescriptor");
        return build_gemv(dtype, d, resolve_operand(graph, inputs[0], kind, "A"), resolve_operand(graph, inputs[1], kind, "x"),
                          resolve_operand(graph, outputs[0], kind, "y"));
    }
    case OpKind::Ger: {
        // A is always repeated in inputs[2], because the update always accumulates; the matrix
        // is read from outputs[0], which is the buffer the update lands in.
        need(kind, "inputs", inputs, 2);
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<GerDescriptor>(kind, desc, "GerDescriptor");
        return build_ger(dtype, d, resolve_operand(graph, inputs[0], kind, "x"), resolve_operand(graph, inputs[1], kind, "y"),
                         resolve_operand(graph, outputs[0], kind, "A"));
    }
    case OpKind::Conditional:
        return build_conditional(expect<ConditionalDescriptor>(kind, desc, "ConditionalDescriptor"), graph.params_ptr());
    case OpKind::Loop:
        return build_loop(expect<LoopDescriptor>(kind, desc, "LoopDescriptor"), graph.params_ptr());
    case OpKind::Setup:
        return build_setup(expect<SetupDescriptor>(kind, desc, "SetupDescriptor"));
    case OpKind::LaplaceQuadrature:
        return build_laplace_quadrature(dtype, expect<LaplaceQuadratureDescriptor>(kind, desc, "LaplaceQuadratureDescriptor"), graph,
                                        inputs, outputs);
    case OpKind::Alloc:
        // The tensor was allocated when it was created; the node only marks where in the program
        // it comes into use, which is what the schedulers and the liveness analyses read.
        need(kind, "outputs", outputs, 1);
        (void)expect<AllocDescriptor>(kind, desc, "AllocDescriptor");
        return [] {};
    // The resource kinds read the tensor's declaration: the one the descriptor names when the
    // node sits in another graph than the declaring one, else the operand's own handle.
    case OpKind::Materialize: {
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<AllocDescriptor>(kind, desc, "AllocDescriptor");
        if (d.arena_offset.has_value()) {
            if (!graph.arena()) {
                EINSUMS_THROW_EXCEPTION(std::logic_error,
                                        "build_executor(Materialize): '{}' is placed at arena offset {}, but graph '{}' holds no arena",
                                        d.tensor_name, *d.arena_offset, graph.name());
            }
            return detail::build_attach(lifecycle_target(graph, d.declared, outputs[0]), graph.arena(), *d.arena_offset);
        }
        return detail::build_materialize(lifecycle_target(graph, d.declared, outputs[0]), graph.run_context());
    }
    case OpKind::Free: {
        need(kind, "inputs", inputs, 1);
        auto const &d = expect<AllocDescriptor>(kind, desc, "AllocDescriptor");
        if (d.arena_offset.has_value()) {
            return detail::build_detach(lifecycle_target(graph, d.declared, inputs[0]));
        }
        return detail::build_free(lifecycle_target(graph, d.declared, inputs[0]), graph.run_context());
    }
    case OpKind::Initialize: {
        need(kind, "outputs", outputs, 1);
        auto const &d = expect<InitializeDescriptor>(kind, desc, "InitializeDescriptor");
        return detail::build_initialize(d.kind, lifecycle_target(graph, d.declared, outputs[0]));
    }
    // The storage transfers, by what the descriptor says each moves.
    case OpKind::DiskRead:
    case OpKind::DiskWrite: {
        auto const &d     = expect<DiskIODescriptor>(kind, desc, "DiskIODescriptor");
        bool const  store = kind == OpKind::DiskWrite;
        switch (d.mode) {
        case DiskIOMode::Caller:
            break;
        case DiskIOMode::Whole:
        case DiskIOMode::Publish:
            if (!store) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "build_executor(DiskRead): a {} transfer only writes",
                                        d.mode == DiskIOMode::Whole ? "whole-tensor" : "publish");
            }
            if (d.mode == DiskIOMode::Whole) {
                need(kind, "inputs", inputs, 1);
                return detail::build_store_whole(graph.tensor(inputs[0]));
            } else {
                std::vector<std::shared_ptr<TensorBacking const>> backings;
                backings.reserve(d.members.size());
                for (TensorId const member : d.members) {
                    TensorHandle const &handle = graph.tensor(member);
                    if (!handle.backing) {
                        EINSUMS_THROW_EXCEPTION(std::logic_error, "build_executor(DiskWrite): publish member '{}' carries no backing",
                                                handle.name);
                    }
                    backings.push_back(handle.backing);
                }
                return detail::build_publish(std::move(backings));
            }
        case DiskIOMode::Window: {
            if (store) {
                need(kind, "inputs", inputs, 1);
            } else {
                need(kind, "outputs", outputs, 1);
            }
            return detail::build_window(store, graph.tensor(store ? inputs[0] : outputs[0]), d.window, graph.params_ptr());
        }
        }
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "build_executor({}): '{}' was captured with an executor the caller wrote, which no descriptor holds; "
                                "only that executor runs it",
                                kind, d.file_path);
    }
    default:
        break;
    }

    EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                            "build_executor: op kind '{}' has no builder entry yet; its executor is still hand-baked at capture, so "
                            "the node cannot be rebuilt from data alone",
                            kind);
}

EINSUMS_NAMESPACE_END(compute_graph)
