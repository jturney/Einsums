//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Detail/ErasedOperations.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Prefactor.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>
#include <Einsums/Profile.hpp>

#include <fmt/format.h>

#include <complex>
#include <cstddef>
#include <span>

#include "Record.hpp"
#include "UnaryEinsumKernels.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

template <typename T>
void eager_unary_einsum(ParsedUnaryEinsumSpec const &parsed, T c_pf, Impl<T> &C, T a_pf, Impl<T> const &A) {
    WAGGLE_ZONE("unary einsum eager");
    run_unary_einsum<T>(parsed.c_indices, parsed.a_indices, parsed.conj_a, c_pf, C, a_pf, A);
}

template <typename T>
void capture_unary_einsum(CaptureContext &ctx, ParsedUnaryEinsumSpec const &parsed, T c_pf, T a_pf, TensorId a_id, TensorId c_id,
                          std::size_t rank) {
    WAGGLE_ZONE("unary einsum capture");
    UnaryEinsumDescriptor desc;
    desc.c_prefactor = PrefactorScalar{c_pf};
    desc.a_prefactor = PrefactorScalar{a_pf};
    desc.c_indices   = parsed.c_indices;
    desc.a_indices   = parsed.a_indices;
    desc.conj_a      = IsComplexV<T> && parsed.conj_a;

    // C is listed as an input by the capture context when the C prefactor makes the node read it.
    ctx.record_built(OpKind::UnaryEinsum, fmt::format("einsum: {}", parsed.render()), packed_gemm::get_scalar_type<T>(), rank,
                     std::move(desc), std::span<TensorId const>{&a_id, 1}, std::span<TensorId const>{&c_id, 1}, {a_id}, {c_id});
}

#define EINSUMS_UNARY_EINSUM_OPERATIONS(T)                                                                                                 \
    template EINSUMS_EXPORT void eager_unary_einsum<T>(ParsedUnaryEinsumSpec const &, T, Impl<T> &, T, Impl<T> const &);                   \
    template EINSUMS_EXPORT void capture_unary_einsum<T>(CaptureContext &, ParsedUnaryEinsumSpec const &, T, T, TensorId, TensorId,        \
                                                         std::size_t);

EINSUMS_CG_ELEMENT_TYPES(EINSUMS_UNARY_EINSUM_OPERATIONS)
#undef EINSUMS_UNARY_EINSUM_OPERATIONS

EINSUMS_NAMESPACE_END(compute_graph::detail)
