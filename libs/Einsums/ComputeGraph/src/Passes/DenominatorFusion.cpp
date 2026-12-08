//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/EscapeAnalysis.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Passes/DenominatorFusion.hpp>
#include <Einsums/ComputeGraph/Passes/PassUtil.hpp>
#include <Einsums/ComputeGraph/Prefactor.hpp>
#include <Einsums/ComputeGraph/UsageAnalysis.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::passes)

namespace {

/// Whether @p indices names some letter twice.
bool repeats_a_letter(std::vector<std::string> const &indices) {
    std::set<std::string> const unique(indices.begin(), indices.end());
    return unique.size() != indices.size();
}

/// The positions of the non-lifecycle nodes that read @p buffer.
std::vector<std::size_t> reader_positions(UsageAnalysis const &usage, TensorId buffer) {
    std::vector<std::size_t> out;
    if (auto const *use = usage.find_owner(buffer)) {
        for (TensorUse const &u : use->uses) {
            if (!u.is_write && !is_lifecycle(u.kind)) {
                out.push_back(u.pos);
            }
        }
    }
    return out;
}

/// A graph-owned scratch buffer no sub-graph names and no view lays over: one whose every use the
/// pass can see at this level.
bool is_private_scratch(Graph const &graph, EscapeAnalysis const &guard, TensorId id) {
    TensorHandle const *handle = graph.find_tensor(id);
    return handle != nullptr && handle->is_intermediate && graph.buffer_of(id) == id && !guard.touched_by_subtree(id);
}

} // namespace

bool DenominatorFusion::transform(Graph &graph) {
    PassCounter const fused{_stats.num_fused};
    graph.topological_sort();

    // Taken before any node is touched; buffer_io may register the buffers a control-flow node's
    // sub-graphs name, so it runs before the node list is referenced.
    std::vector<BufferIo> const io    = buffer_io(graph);
    auto const                 &nodes = graph.nodes();
    if (nodes.size() < 3) {
        return false;
    }

    UsageAnalysis const usage       = UsageAnalysis::build(graph);
    auto const          writers     = value_writes_by_buffer(graph);
    auto const          guard       = EscapeAnalysis::over(graph);
    auto const          buffer      = [&graph](TensorId id) { return graph.buffer_of(id); };
    auto const          sole_writer = [&writers](TensorId owner) -> std::optional<std::size_t> {
        auto const it = writers.find(owner);
        if (it == writers.end() || it->second.size() != 1) {
            return std::nullopt;
        }
        return it->second.front();
    };

    std::vector<bool>                                       remove(nodes.size(), false);
    std::vector<bool>                                       consumed(nodes.size(), false);
    std::vector<std::pair<std::size_t, std::vector<Node>>>  inserts;
    std::map<std::size_t, std::pair<TensorId, std::size_t>> fused_per_sum; // outer sum position -> (D, divisions fused)

    for (std::size_t div = 0; div < nodes.size(); ++div) {
        Node const &division = nodes[div];
        if (division.kind != OpKind::DirectDivision) {
            continue;
        }
        auto const *quotient = division.op_data.get_if<ElementwiseBinaryDescriptor>();
        if (quotient == nullptr || division.inputs.size() < 2 || division.outputs.size() != 1) {
            continue;
        }
        _stats.num_candidates++;
        if (!admits(graph, division)) {
            continue;
        }
        std::string const where = fmt::format("division node {}", division.id);

        if (!is_zero(quotient->beta)) {
            note_skip("the division accumulates into its destination", where);
            continue;
        }
        if (!is_real_valued(quotient->alpha)) {
            note_skip("the division's prefactor is complex", where);
            continue;
        }
        TensorId const      t_id = division.outputs[0];
        TensorHandle const *t    = graph.find_tensor(t_id);
        if (t == nullptr || (t->dtype != packed_gemm::ScalarType::Float32 && t->dtype != packed_gemm::ScalarType::Float64)) {
            note_skip("the quotient is not real floating point", where);
            continue;
        }

        // The divisor: written once, by an outer sum of vectors, into scratch.
        TensorId const d_id  = buffer(division.inputs[1]);
        TensorId const x_buf = buffer(division.inputs[0]);
        auto const     sum   = sole_writer(d_id);
        if (!sum.has_value() || *sum >= div || nodes[*sum].kind != OpKind::Custom ||
            nodes[*sum].op_data.get_if<OuterSumDescriptor>() == nullptr) {
            note_skip("the divisor is not written by exactly one outer sum ahead of the division", where);
            continue;
        }
        Node const &outer = nodes[*sum];
        if (!admits(graph, outer)) {
            continue;
        }
        auto const &coefficients = outer.op_data.get_if<OuterSumDescriptor>()->coefficients;
        if (!is_private_scratch(graph, guard, d_id) || coefficients.size() != outer.inputs.size() || outer.inputs.size() != t->rank) {
            note_skip("the divisor is not private scratch with one vector per axis of the quotient", where);
            continue;
        }
        if (x_buf == d_id) {
            note_skip("the division divides the denominator by itself", where);
            continue;
        }
        std::vector<TensorId> energies;
        for (TensorId const e : outer.inputs) {
            energies.push_back(buffer(e));
        }

        // The quotient: private scratch with one reader, which names it once.
        if (!is_private_scratch(graph, guard, t_id) || sole_writer(t_id) != div) {
            note_skip("the quotient is not private scratch written only by the division", where);
            continue;
        }
        auto const readers = reader_positions(usage, t_id);
        if (readers.size() != 1 || readers.front() <= div) {
            note_skip("the quotient does not have exactly one reader after the division", where);
            continue;
        }
        std::size_t const reader_pos = readers.front();
        Node const       &reader     = nodes[reader_pos];
        if (consumed[reader_pos]) {
            note_skip("the quotient's reader already absorbs another division", where);
            continue;
        }
        if (!admits(graph, reader)) {
            continue;
        }

        DenominatorEinsumDescriptor fused_desc;
        std::vector<TensorId>       inputs;
        double const                alpha = as_real<double>(quotient->alpha);

        if (reader.kind == OpKind::Einsum) {
            auto const *e = reader.op_data.get_if<EinsumDescriptor>();
            if (e == nullptr || reader.inputs.size() < 2 || reader.outputs.size() != 1) {
                continue;
            }
            auto const lists = einsum_index_lists(*e);
            if (!lists.operators.empty()) {
                note_skip("the einsum applies permutation operators", where);
                continue;
            }
            if (repeats_a_letter(lists.a) || repeats_a_letter(lists.b) || repeats_a_letter(lists.c)) {
                note_skip("the einsum repeats an index within an operand", where);
                continue;
            }
            if (!is_real_valued(e->c_prefactor) || !is_real_valued(e->ab_prefactor)) {
                note_skip("the einsum's prefactors are complex", where);
                continue;
            }
            bool const in_a = buffer(reader.inputs[0]) == t_id;
            bool const in_b = buffer(reader.inputs[1]) == t_id;
            if (in_a == in_b) {
                note_skip("the einsum reads the quotient in both operands", where);
                continue;
            }
            std::size_t const slot         = in_a ? 0 : 1;
            fused_desc.c_prefactor         = as_real<double>(e->c_prefactor);
            fused_desc.prefactor           = alpha * as_real<double>(e->ab_prefactor);
            fused_desc.c_indices           = lists.c;
            fused_desc.a_indices           = lists.a;
            fused_desc.b_indices           = lists.b;
            fused_desc.divided_operand     = slot;
            fused_desc.denominator_indices = slot == 0 ? lists.a : lists.b;
            inputs                         = {reader.inputs[0], reader.inputs[1]};
            inputs[slot]                   = division.inputs[0];
        } else if (reader.kind == OpKind::Axpby) {
            auto const *a = reader.op_data.get_if<AxpbyDescriptor>();
            if (a == nullptr || reader.inputs.empty() || reader.outputs.size() != 1 || buffer(reader.inputs[0]) != t_id) {
                continue;
            }
            if (!is_real_valued(a->alpha) || !is_real_valued(a->beta)) {
                note_skip("the axpby's prefactors are complex", where);
                continue;
            }
            // An element-wise update: every axis a letter of its own, the same in source and destination.
            std::vector<std::string> letters;
            for (std::size_t k = 0; k < t->rank; ++k) {
                letters.push_back(fmt::format("x{}", k));
            }
            fused_desc.c_prefactor         = as_real<double>(a->beta);
            fused_desc.prefactor           = alpha * as_real<double>(a->alpha);
            fused_desc.c_indices           = letters;
            fused_desc.a_indices           = letters;
            fused_desc.denominator_indices = letters;
            inputs                         = {division.inputs[0]};
        } else {
            note_skip("the quotient's reader is neither an einsum nor an axpby", where);
            continue;
        }
        fused_desc.denominator_coefficients = coefficients;

        // The fused node reads the dividend and the vectors where the reader stands, so they must
        // hold there what they held at the division and the outer sum, and the node must not
        // write what it reads.
        TensorId const out_buf = buffer(reader.outputs[0]);
        if (out_buf == x_buf || std::ranges::find(energies, out_buf) != energies.end()) {
            note_skip("the reader's destination is the dividend or an energy vector", where);
            continue;
        }
        bool moved = false;
        for (std::size_t n = *sum + 1; n < reader_pos && !moved; ++n) {
            moved = std::ranges::any_of(energies, [&](TensorId e) { return io[n].writes.contains(e); }) ||
                    (n > div && io[n].writes.contains(x_buf));
        }
        if (moved) {
            note_skip("the dividend or an energy vector is written between the chain and its reader", where);
            continue;
        }

        for (TensorId const e : outer.inputs) {
            inputs.push_back(e);
        }
        std::string label = fmt::format("[fused denominator] {}", reader.label);
        Node        node  = graph.make_node(OpKind::DenominatorEinsum, t->dtype, OpData{std::move(fused_desc)}, std::move(inputs),
                                            {reader.outputs[0]}, std::move(label));

        remove[div]          = true;
        remove[reader_pos]   = true;
        consumed[reader_pos] = true;
        inserts.emplace_back(reader_pos, std::vector<Node>{std::move(node)});
        auto &[d_owner, count] = fused_per_sum[*sum];
        d_owner                = d_id;
        count++;
        _stats.num_fused++;
        report(2, fmt::format("fused division node {} and its reader node {} ({})", division.id, reader.id, reader.label));
    }

    if (!fused.moved()) {
        return false;
    }

    // An outer sum goes once nothing reads its result any more.
    for (auto const &[pos, entry] : fused_per_sum) {
        if (reader_positions(usage, entry.first).size() == entry.second) {
            remove[pos] = true;
            _stats.num_sums_removed++;
        }
    }

    report(1, fmt::format("fused {} denominator(s) into their readers and removed {} outer sum(s) ({} division(s) examined)", fused.delta(),
                          _stats.num_sums_removed, _stats.num_candidates));
    graph.replace_nodes(remove, std::move(inserts));
    return true;
}

std::vector<std::string> DenominatorFusion::explain() const {
    if (num_fused() == 0) {
        return {};
    }
    return {fmt::format("DenominatorFusion: divided by {} denominator(s) inside their readers, never storing them", num_fused())};
}

EINSUMS_NAMESPACE_END(compute_graph::passes)
