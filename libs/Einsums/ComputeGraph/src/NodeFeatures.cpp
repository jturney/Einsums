//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/NodeFeatures.hpp>
#include <Einsums/ComputeGraph/Passes/PassUtil.hpp>
#include <Einsums/ComputeGraph/Prefactor.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <fmt/format.h>

#include <array>
#include <complex>
#include <set>
#include <string>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

namespace {

/// Whether the node's scalars carry an imaginary part.
bool complex_prefactor(Node const &node) {
    if (auto const *d = node.op_data.get_if<EinsumDescriptor>()) {
        return !is_real_valued(d->c_prefactor) || !is_real_valued(d->ab_prefactor);
    }
    if (auto const *d = node.op_data.get_if<ScaleDescriptor>()) {
        return !is_real_valued(d->factor);
    }
    if (auto const *d = node.op_data.get_if<AxpbyDescriptor>()) {
        return !is_real_valued(d->alpha) || !is_real_valued(d->beta);
    }
    if (auto const *d = node.op_data.get_if<ElementwiseBinaryDescriptor>()) {
        return !is_real_valued(d->alpha) || !is_real_valued(d->beta);
    }
    if (auto const *d = node.op_data.get_if<TiledEinsumDescriptor>()) {
        return !is_real_valued(d->params.c_pf) || !is_real_valued(d->params.ab_pf);
    }
    if (auto const *d = node.op_data.get_if<UnaryEinsumDescriptor>()) {
        return !is_real_valued(d->c_prefactor) || !is_real_valued(d->a_prefactor);
    }
    if (auto const *d = node.op_data.get_if<TiledUnaryEinsumDescriptor>()) {
        return !is_real_valued(d->c_prefactor) || !is_real_valued(d->a_prefactor);
    }
    if (auto const *d = node.op_data.get_if<PermuteDescriptor>()) {
        return !is_real_valued(d->alpha) || !is_real_valued(d->beta);
    }
    return false;
}

bool conjugates(Node const &node) {
    if (auto const *d = node.op_data.get_if<EinsumDescriptor>()) {
        return d->conj_a || d->conj_b;
    }
    if (auto const *d = node.op_data.get_if<DotDescriptor>()) {
        return d->conjugated;
    }
    if (auto const *d = node.op_data.get_if<TiledDotDescriptor>()) {
        return d->conjugated;
    }
    if (auto const *d = node.op_data.get_if<UnaryEinsumDescriptor>()) {
        return d->conj_a;
    }
    if (auto const *d = node.op_data.get_if<TiledUnaryEinsumDescriptor>()) {
        return d->conj_a;
    }
    return false;
}

bool grouped(OpKind kind) {
    switch (kind) {
    case OpKind::GroupedPermute:
    case OpKind::GroupedBatchedGemm:
    case OpKind::GroupedDot:
    case OpKind::GroupedAxpby:
    case OpKind::GroupedSandwich:
    case OpKind::GroupedGatherRotate:
    case OpKind::GroupedDirectProduct:
    case OpKind::GroupedDirectDivision:
        return true;
    default:
        return false;
    }
}

constexpr std::array<std::pair<NodeFeature, std::string_view>, 11> kNames{{
    {NodeFeature::PermutationOperators, "permutation operators"},
    {NodeFeature::Views, "views"},
    {NodeFeature::Conjugation, "conjugation"},
    {NodeFeature::ComplexPrefactor, "complex prefactor"},
    {NodeFeature::MixedPrecision, "mixed precision"},
    {NodeFeature::Grouped, "grouped family"},
    {NodeFeature::ControlFlow, "control flow"},
    {NodeFeature::Tiled, "tiled operand"},
    {NodeFeature::RawScalar, "bare scalar"},
    {NodeFeature::RedirectedSlot, "redirected slot"},
    {NodeFeature::WritesView, "view write"},
}};

} // namespace

NodeFeatures features_of(Graph const &graph, Node const &node) {
    NodeFeatures out;
    if (is_control_flow(node.kind)) {
        out = out | NodeFeature::ControlFlow;
    }
    if (grouped(node.kind)) {
        out = out | NodeFeature::Grouped;
    }
    if (passes::carries_permutation_operators(node)) {
        out = out | NodeFeature::PermutationOperators;
    }
    if (conjugates(node)) {
        out = out | NodeFeature::Conjugation;
    }
    if (complex_prefactor(node)) {
        out = out | NodeFeature::ComplexPrefactor;
    }

    std::set<packed_gemm::ScalarType> dtypes;
    auto const                        operand = [&](TensorId id, bool written) {
        if (graph.slot_redirects().contains(id)) {
            out = out | NodeFeature::RedirectedSlot;
        }
        TensorHandle const *handle = graph.find_tensor(id);
        if (handle == nullptr) {
            return;
        }
        // A view over a parent the graph never registered links to nothing, so the alias field
        // alone misses it; the handle knows it is a view regardless.
        if (handle->aliases != 0 || handle->is_tensor_view) {
            out = out | NodeFeature::Views;
            if (written) {
                out = out | NodeFeature::WritesView;
            }
        }
        if (handle->is_tiled) {
            out = out | NodeFeature::Tiled;
        }
        if (handle->raw_scalar) {
            out = out | NodeFeature::RawScalar;
        }
        if (handle->dtype != packed_gemm::ScalarType::Unknown) {
            dtypes.insert(handle->dtype);
        }
    };
    for (TensorId const id : node.inputs) {
        operand(id, false);
    }
    for (TensorId const id : node.outputs) {
        operand(id, true);
    }
    if (dtypes.size() > 1) {
        out = out | NodeFeature::MixedPrecision;
    }
    return out;
}

std::string describe_features(NodeFeatures features) {
    std::string out;
    for (auto const &[feature, name] : kNames) {
        if (features.covers(feature)) {
            out += out.empty() ? "" : ", ";
            out += name;
        }
    }
    return out.empty() ? std::string{"none"} : out;
}

EINSUMS_NAMESPACE_END(compute_graph)
