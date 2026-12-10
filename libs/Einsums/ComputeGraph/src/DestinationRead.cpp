//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/DescriptorHooks.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Prefactor.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <fmt/format.h>

#include <complex>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

bool reads_destination(Node const &node) {
    if (DescriptorHooks const *hooks = descriptor_hooks(node); hooks != nullptr && hooks->destination) {
        return hooks->destination(node.op_data, node).reads;
    }
    switch (node.kind) {
    case OpKind::Scale:
    case OpKind::ElementTransform:
        return true;
    case OpKind::Invert:
        // In place, as a scale is: the inverse overwrites the matrix it is computed from.
        return node.op_data.holds<InvertDescriptor>();
    case OpKind::Ger:
        // A rank-1 update has no destination prefactor; it always adds into A.
        return node.op_data.holds<GerDescriptor>();
    case OpKind::Getrs:
        // The right-hand sides are solved in place, so the solve reads what it overwrites.
        return node.op_data.holds<GetrsDescriptor>();
    case OpKind::ElementwiseMaxMin:
    case OpKind::ReduceAxes:
    case OpKind::Compare:
    case OpKind::Select:
    case OpKind::Scan:
        // Overwrite in full. An in-place maximum(&A, A, B) lists A as an operand, so that read
        // is visible without the destination being listed again.
        return false;
    default:
        break;
    }
    if (node.kind == OpKind::Axpby) {
        auto const *axpby = node.op_data.get_if<AxpbyDescriptor>();
        return axpby == nullptr || !is_zero(axpby->beta);
    }
    if (auto const *e = node.op_data.get_if<EinsumDescriptor>()) {
        return !is_zero(e->c_prefactor);
    }
    if (auto const *t = node.op_data.get_if<TiledEinsumDescriptor>()) {
        return !is_zero(t->params.c_pf);
    }
    if (auto const *p = node.op_data.get_if<PermuteDescriptor>()) {
        return !is_zero(p->beta);
    }
    if (auto const *u = node.op_data.get_if<UnaryEinsumDescriptor>()) {
        return !is_zero(u->c_prefactor);
    }
    if (auto const *u = node.op_data.get_if<TiledUnaryEinsumDescriptor>()) {
        return !is_zero(u->c_prefactor);
    }
    if (auto const *w = node.op_data.get_if<DenominatorEinsumDescriptor>()) {
        return !is_zero(w->c_prefactor);
    }
    if (auto const *p = node.op_data.get_if<TiledPermuteDescriptor>()) {
        return !is_zero(p->beta);
    }
    if (auto const *v = node.op_data.get_if<TiledViewCopyDescriptor>()) {
        return v->into_parent; // only the view's sub-blocks of the parent are written
    }
    if (auto const *b = node.op_data.get_if<BatchedGemmDescriptor>()) {
        return b->beta != std::complex<double>{0.0, 0.0};
    }
    if (auto const *e = node.op_data.get_if<ElementwiseBinaryDescriptor>()) {
        return !is_zero(e->beta);
    }
    if (auto const *t = node.op_data.get_if<TiledElementwiseDescriptor>()) {
        // A tiled scale works in place and a tiled axpy adds into Y; only the quotient has a beta.
        if (t->op != TiledElementwiseOp::Divide) {
            return true;
        }
        return !is_zero(t->params.beta);
    }
    if (auto const *g = node.op_data.get_if<GemmDescriptor>()) {
        return !is_zero(g->beta);
    }
    if (auto const *g = node.op_data.get_if<GemvDescriptor>()) {
        return !is_zero(g->beta);
    }
    return false;
}

std::optional<std::size_t> destination_operand_count(Node const &node) {
    if (node.outputs.size() != 1) {
        return std::nullopt;
    }
    if (DescriptorHooks const *hooks = descriptor_hooks(node); hooks != nullptr && hooks->destination) {
        return hooks->destination(node.op_data, node).operand_count;
    }
    switch (node.kind) {
    case OpKind::Scale:
    case OpKind::ElementTransform:
        return 0; // in place: the destination is the only tensor it lists
    case OpKind::Axpby:
        return 1; // x
    case OpKind::ElementwiseMaxMin:
        return 2; // A, B
    case OpKind::ReduceAxes:
        return 1; // A
    case OpKind::Compare: {
        auto const *compare = node.op_data.get_if<CompareDescriptor>();
        if (compare == nullptr) {
            return std::nullopt;
        }
        return compare->scalar.has_value() ? 1 : 2; // A, or A and B
    }
    case OpKind::Select:
        return 3; // mask, A, B
    case OpKind::Scan:
    case OpKind::UnaryEinsum:
        return 1; // A
    case OpKind::DenominatorEinsum: {
        auto const *w = node.op_data.get_if<DenominatorEinsumDescriptor>();
        if (w == nullptr) {
            return std::nullopt;
        }
        return (w->b_indices.empty() ? 1 : 2) + w->denominator_indices.size(); // the operands, then the energy vectors
    }
    default:
        break;
    }
    // The BLAS-2 and in-place LAPACK kinds are covered only when they hold their descriptor: a
    // node without one is the opaque closure the descriptor replaced, whose lists nothing here
    // can vouch for.
    if (node.op_data.holds<InvertDescriptor>()) {
        return 0; // in place: the matrix is the only tensor it lists
    }
    if (node.op_data.holds<GemvDescriptor>() || node.op_data.holds<GerDescriptor>()) {
        return 2; // gemv: A, x; ger: x, y
    }
    if (node.op_data.holds<SymmGemmDescriptor>()) {
        return 2; // A, B; C is overwritten and never read
    }
    if (node.op_data.holds<GetrsDescriptor>()) {
        return 2; // the factorization A and its pivots
    }
    if (node.op_data.holds<EinsumDescriptor>() || node.op_data.holds<TiledEinsumDescriptor>() ||
        node.op_data.holds<ElementwiseBinaryDescriptor>() || node.op_data.holds<GemmDescriptor>()) {
        return 2; // A, B
    }
    if (node.op_data.holds<PermuteDescriptor>() || node.op_data.holds<TiledPermuteDescriptor>() ||
        node.op_data.holds<TiledUnaryEinsumDescriptor>() || node.op_data.holds<TiledViewCopyDescriptor>()) {
        return 1; // A, or the copy's source
    }
    if (auto const *t = node.op_data.get_if<TiledElementwiseDescriptor>()) {
        switch (t->op) {
        case TiledElementwiseOp::Scale:
            return 0;
        case TiledElementwiseOp::Axpy:
            return 1;
        case TiledElementwiseOp::Divide:
            return 2;
        }
    }
    return std::nullopt;
}

std::span<TensorId const> operand_inputs(Node const &node) {
    std::span<TensorId const> const all{node.inputs};
    auto const                      operands = destination_operand_count(node);
    if (!operands.has_value() || all.size() < *operands) {
        return all;
    }
    return all.first(*operands);
}

void sync_destination_input(Node &node) {
    auto const operands = destination_operand_count(node);
    if (!operands.has_value() || node.inputs.size() < *operands) {
        return;
    }
    node.inputs.resize(*operands);
    if (reads_destination(node)) {
        node.inputs.push_back(node.outputs[0]);
    }
}

std::optional<std::string> destination_rule_violation(Graph const &graph, Node const &node) {
    auto const operands = destination_operand_count(node);
    if (!operands.has_value()) {
        return std::nullopt;
    }
    bool const        reads    = reads_destination(node);
    std::size_t const expected = *operands + (reads ? 1 : 0);
    if (node.inputs.size() != expected) {
        return fmt::format("{} its destination but lists {} input(s) where its {} operand(s){} make {}", reads ? "reads" : "does not read",
                           node.inputs.size(), *operands, reads ? " and the destination" : "", expected);
    }
    if (reads && graph.buffer_of(node.inputs.back()) != graph.buffer_of(node.outputs[0])) {
        return std::string{"reads its destination but its last input is not the destination"};
    }
    return std::nullopt;
}

EINSUMS_NAMESPACE_END(compute_graph)
