//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Comm/Platform.hpp>
#include <Einsums/ComputeGraph/CostModel.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/NodeFeatures.hpp>
#include <Einsums/ComputeGraph/Optimizer.hpp>
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetrizerExpansion.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetrizerFolding.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetrizerLinearity.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetryDetection.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetryInference.hpp>
#include <Einsums/ComputeGraph/Passes/AxisTiling.hpp>
#include <Einsums/ComputeGraph/Passes/CSE.hpp>
#include <Einsums/ComputeGraph/Passes/CommunicationElimination.hpp>
#include <Einsums/ComputeGraph/Passes/CommunicationInsertion.hpp>
#include <Einsums/ComputeGraph/Passes/CommunicationScheduling.hpp>
#include <Einsums/ComputeGraph/Passes/ConstantFolding.hpp>
#include <Einsums/ComputeGraph/Passes/ContractionPlanning.hpp>
#include <Einsums/ComputeGraph/Passes/CrossSpaceValidation.hpp>
#include <Einsums/ComputeGraph/Passes/DeadNodeElimination.hpp>
#include <Einsums/ComputeGraph/Passes/DeltaElimination.hpp>
#include <Einsums/ComputeGraph/Passes/DenominatorFusion.hpp>
#include <Einsums/ComputeGraph/Passes/DeviceEligibility.hpp>
#include <Einsums/ComputeGraph/Passes/DistributionPlanning.hpp>
#include <Einsums/ComputeGraph/Passes/DistributiveFactoring.hpp>
#include <Einsums/ComputeGraph/Passes/ElementWiseFusion.hpp>
#include <Einsums/ComputeGraph/Passes/FreeInsertion.hpp>
#include <Einsums/ComputeGraph/Passes/GEMMBatching.hpp>
#include <Einsums/ComputeGraph/Passes/GPUDiagnostics.hpp>
#include <Einsums/ComputeGraph/Passes/GPUPlacement.hpp>
#include <Einsums/ComputeGraph/Passes/IOPrefetch.hpp>
#include <Einsums/ComputeGraph/Passes/InplaceOptimization.hpp>
#include <Einsums/ComputeGraph/Passes/InputSlicing.hpp>
#include <Einsums/ComputeGraph/Passes/LayoutAssignment.hpp>
#include <Einsums/ComputeGraph/Passes/LinearCombinationContractionFolding.hpp>
#include <Einsums/ComputeGraph/Passes/LoopInvariantHoisting.hpp>
#include <Einsums/ComputeGraph/Passes/Materialization.hpp>
#include <Einsums/ComputeGraph/Passes/MemoryPlanning.hpp>
#include <Einsums/ComputeGraph/Passes/MultiTermFactorization.hpp>
#include <Einsums/ComputeGraph/Passes/PermuteFusion.hpp>
#include <Einsums/ComputeGraph/Passes/ProvenancePropagation.hpp>
#include <Einsums/ComputeGraph/Passes/Reorder.hpp>
#include <Einsums/ComputeGraph/Passes/SUMMAExpansion.hpp>
#include <Einsums/ComputeGraph/Passes/ScaleAbsorption.hpp>
#include <Einsums/ComputeGraph/Passes/ScalingAnalysis.hpp>
#include <Einsums/ComputeGraph/Passes/ScratchPrivatization.hpp>
#include <Einsums/ComputeGraph/Passes/SlabStreaming.hpp>
#include <Einsums/ComputeGraph/Passes/SpacePropagation.hpp>
#include <Einsums/ComputeGraph/Passes/StreamAssignment.hpp>
#include <Einsums/ComputeGraph/Passes/StreamContractionFusion.hpp>
#include <Einsums/ComputeGraph/Passes/SymmetrizedAccumulation.hpp>
#include <Einsums/ComputeGraph/Passes/SymmetryPropagation.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/ComputeGraph/Passes/TransferElimination.hpp>
#include <Einsums/ComputeGraph/Passes/TransferInsertion.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/GPU/Platform.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/StringUtil/MemoryString.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "GraphIR/Common.hpp"
#include "Passes/BudgetShare.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph)

std::string_view pass_phase_name(PassPhase phase) {
    switch (phase) {
    case PassPhase::Analysis:
        return "analysis";
    case PassPhase::StructuralAlgebraic:
        return "structural-algebraic";
    case PassPhase::StructuralResource:
        return "structural-resource";
    case PassPhase::Tuning:
        return "tuning";
    case PassPhase::Diagnostic:
        return "diagnostic";
    }
    return "unknown";
}

std::string_view pass_tier_name(PassTier tier) {
    switch (tier) {
    case PassTier::BitwiseExact:
        return "bitwise-exact";
    case PassTier::ReAssociating:
        return "re-associating";
    case PassTier::Tuning:
        return "tuning";
    case PassTier::Lossy:
        return "lossy";
    }
    return "unknown";
}

namespace {

/// The handle for @p tid's storage that carries @p field, out through @p enclosing, innermost first.
std::shared_ptr<TensorBacking const> resolve_backing(Graph const &graph, TensorId tid, std::vector<Graph const *> const &enclosing,
                                                     std::shared_ptr<TensorBacking const> TensorHandle::*field) {
    TensorHandle const *handle = graph.find_tensor(graph.buffer_of(tid));
    // Out through the enclosing graphs, innermost first, by the storage the handles share.
    for (auto outer = enclosing.rbegin(); handle != nullptr && !(handle->*field) && handle->tensor_ptr != nullptr; ++outer) {
        if (outer == enclosing.rend()) {
            break;
        }
        handle = (*outer)->find_tensor((*outer)->find_tensor_id_by_ptr(handle->tensor_ptr));
    }
    return handle != nullptr ? handle->*field : nullptr;
}

} // namespace

std::shared_ptr<TensorBacking const> OptimizerPass::backing_of(Graph const &graph, TensorId tid) const {
    return resolve_backing(graph, tid, _enclosing, &TensorHandle::backing);
}

std::shared_ptr<TensorBacking const> OptimizerPass::tiled_backing_of(Graph const &graph, TensorId tid) const {
    return resolve_backing(graph, tid, _enclosing, &TensorHandle::tiled_backing);
}

bool OptimizerPass::run(Graph &graph) {
    bool const modified = transform(graph);
    if (modified) {
        note_change(graph);
    }
    return modified;
}

void OptimizerPass::note_change(Graph &graph) const {
    switch (phase()) {
    case PassPhase::StructuralAlgebraic:
        // What a save persists is this phase's output, so this is the phase whose membership
        // the provenance block is about.
        graph.note_structural_pass(name());
        break;
    case PassPhase::StructuralResource:
    case PassPhase::Tuning:
        // Never saved, so a save has to know the graph now holds it. A change the writer drops
        // leaves the file as it was, and refusing it would protect nothing.
        if (changes_saved_form()) {
            graph.note_machine_dependent_pass(name());
        }
        break;
    case PassPhase::Analysis:
    case PassPhase::Diagnostic:
        break;
    }
}

bool OptimizerPass::exceeds_streaming_share(TensorBacking const &backing) {
    std::size_t const share = passes::detail::budget_share();
    return share > 0 && passes::detail::stored_bytes(backing) > share;
}

bool OptimizerPass::streamed_beside(TensorBacking const &mine, TensorBacking const *other) {
    if (!exceeds_streaming_share(mine)) {
        return false;
    }
    return other == nullptr || !exceeds_streaming_share(*other) ||
           passes::detail::stored_bytes(*other) <= passes::detail::stored_bytes(mine);
}

void OptimizerPass::print_line(int level, std::string_view message) const {
    if (_verbosity >= level) {
        einsums::detail::get_passes_logger().info("[{}] {}", name(), message);
    }
}

void OptimizerPass::report(int level, std::string_view message) const {
    _decisions.push_back(Decision{.kind = DecisionKind::Note, .pass_name = name(), .text = std::string{message}, .level = level});
    print_line(level, message);
}

void OptimizerPass::applied(Reason const &reason, std::string text, Decision about, int level) const {
    about.kind      = DecisionKind::Applied;
    about.pass_name = name();
    about.code      = std::string{reason.code};
    about.reason    = std::string{reason.text};
    about.text      = std::move(text);
    about.level     = level;
    print_line(level, about.text);
    _decisions.push_back(std::move(about));
}

void OptimizerPass::note(Reason const &reason, std::string text, Decision about, int level) const {
    about.kind      = DecisionKind::Note;
    about.pass_name = name();
    about.code      = std::string{reason.code};
    about.reason    = std::string{reason.text};
    about.text      = std::move(text);
    about.level     = level;
    print_line(level, about.text);
    _decisions.push_back(std::move(about));
}

void OptimizerPass::note_skip(Reason const &reason, std::string_view detail, Decision about) const {
    about.code = std::string{reason.code};
    record_skip(reason.text, detail, std::move(about));
}

void OptimizerPass::note_skip(std::string_view reason, std::string_view detail) const {
    record_skip(reason, detail, Decision{});
}

void OptimizerPass::record_skip(std::string_view reason, std::string_view detail, Decision about) const {
    auto hit = std::ranges::find_if(_skips, [&](auto const &e) { return e.first == reason; });
    if (hit == _skips.end()) {
        _skips.emplace_back(std::string(reason), 1);
    } else {
        hit->second++;
    }

    about.kind      = DecisionKind::Declined;
    about.pass_name = name();
    about.reason    = std::string{reason};
    about.detail    = std::string{detail};
    about.text      = about.reason;
    about.level     = 3;
    _decisions.push_back(std::move(about));

    if (_verbosity >= 3) {
        if (detail.empty()) {
            print_line(3, fmt::format("declined: {}", reason));
        } else {
            print_line(3, fmt::format("declined: {} ({})", reason, detail));
        }
    }
}

void OptimizerPass::retract_declines(std::size_t from) const {
    if (from >= _decisions.size()) {
        return;
    }
    auto const first = _decisions.begin() + static_cast<std::ptrdiff_t>(from);
    for (auto it = first; it != _decisions.end(); ++it) {
        if (it->kind != DecisionKind::Declined) {
            continue;
        }
        auto hit = std::ranges::find_if(_skips, [&](auto const &e) { return e.first == it->reason; });
        if (hit != _skips.end() && --hit->second == 0) {
            _skips.erase(hit);
        }
    }
    _decisions.erase(std::remove_if(first, _decisions.end(), [](Decision const &d) { return d.kind == DecisionKind::Declined; }),
                     _decisions.end());
}

bool OptimizerPass::approximate(Graph &graph, ApproximationRecord record) const {
    if (std::string reason = graph.can_approximate(record); !reason.empty()) {
        // The reason is already a full sentence naming this pass, so it goes in as the
        // aggregation key rather than being wrapped in one. Two different refusals of the
        // same pass are different keys, which is right: "cannot be bounded" and "over
        // budget" call for different fixes and a tally that merged them would say neither.
        note_skip("declined a lossy rewrite", reason);
        return false;
    }
    graph.note_approximation(std::move(record));
    return true;
}

void OptimizerPass::name_graph(std::size_t from, std::string_view graph) {
    for (std::size_t i = from; i < _decisions.size(); ++i) {
        if (_decisions[i].graph.empty()) {
            _decisions[i].graph = std::string{graph};
        }
    }
}

std::vector<Decision> PassManager::decisions() const {
    std::vector<Decision> out;
    for (auto const &pass : _passes) {
        auto const mine = pass->decisions();
        out.insert(out.end(), mine.begin(), mine.end());
    }
    return out;
}

std::vector<std::pair<std::string, std::size_t>> OptimizerPass::skip_reasons() const {
    auto out = _skips;
    // Most-frequent first: the dominant reason a pass stayed quiet is the one
    // worth reading, and a stable order keeps the report diffable.
    std::ranges::stable_sort(out, [](auto const &a, auto const &b) { return a.second > b.second; });
    return out;
}

namespace {

/// Parse a comma-separated list of pass names into a set.
///
/// The read is a lock-free load of the descriptor's slot, safe before the option
/// is registered (it yields the declared default) and incapable of failing, so
/// there is nothing here to guard against.
std::set<std::string> parse_disabled_passes() {
    std::set<std::string> disabled;
    auto const            disabled_str = config::get(option::PassDisable);
    if (disabled_str.empty()) {
        return disabled;
    }
    std::istringstream ss(disabled_str);
    std::string        token;
    while (std::getline(ss, token, ',')) {
        // Trim whitespace
        auto start = token.find_first_not_of(' ');
        auto end   = token.find_last_not_of(' ');
        if (start != std::string::npos) {
            disabled.insert(token.substr(start, end - start + 1));
        }
    }
    return disabled;
}

/// Node-position hazard guard. Position is program order in this IR: the hazard
/// scan in topological_sort treats a read that appears before a write as a
/// legitimate WAR, so a pass that appends or moves a WRITER past a surviving
/// reader silently changes which value that reader observes - the reader now
/// legally runs first and sees the tensor's initial contents instead of the
/// written result (GEMMBatching did exactly this; LCCF was bitten by the same
/// trap earlier).
///
/// The invariant checked: for every (reader node, input tensor) pair that
/// exists both before and after a pass, "the read observes an in-graph
/// writer" may never flip to "the read observes the initial contents".
/// Pairs created by the pass (new nodes, redirected inputs) have no baseline
/// and are skipped, as is the reverse transition (a pass may legitimately
/// insert a writer, e.g. Materialization's Initialize, in front of a read of
/// a deferred tensor). Top-level graph only; sub-graph bodies are not walked, but what a
/// control-flow node's body writes counts as that node's write, so a pass that moves a writer
/// into a loop it places ahead of the reader keeps the read observed.
std::unordered_map<NodeId, std::unordered_map<TensorId, bool>> observed_writes(Graph &graph) {
    std::unordered_map<NodeId, std::unordered_map<TensorId, bool>> seen;
    std::unordered_set<TensorId>                                   written;
    for (auto const &node : graph.nodes()) {
        for (auto const tid : node.inputs) {
            seen[node.id][tid] = written.contains(graph.buffer_of(tid));
        }
        // A View node's output aliases its parent and writes no element of it: counted as a write,
        // a view a pass replaced (SlabStreaming reading its box from storage) left every later
        // view of a read-only tensor looking as if its writer had been removed.
        if (node.kind == OpKind::View) {
            continue;
        }
        for (auto const tid : graph.effective_io(node).second) {
            written.insert(graph.buffer_of(tid));
        }
    }
    return seen;
}

/// Numbers what @p pass_name spliced in or moved across graphs, then enforces what everything
/// keyed by NodeId relies on: each graph's ids are unique. A duplicate means the pass copied a
/// node's id, or moved a node in from another graph without resetting it to
/// unassigned_node_id, whose id was issued by a counter that numbers independently of this one.
void settle_node_ids(Graph &root, std::string const &pass_name) {
    auto const settle = [&pass_name](Graph &graph) {
        graph.assign_node_ids();
        std::unordered_set<NodeId> seen;
        for (auto const &node : graph.nodes()) {
            if (!seen.insert(node.id).second) {
                EINSUMS_THROW_EXCEPTION(std::logic_error,
                                        "Graph '{}': pass '{}' left two nodes with id {} (the second is '{}'). A node copied or moved in "
                                        "from another graph must be reset to unassigned_node_id.",
                                        graph.name(), pass_name, node.id, node.label);
            }
        }
    };
    settle(root);
    root.for_each_descendant(std::function<void(Graph &)>{settle});
}

void check_observed_writes(Graph &graph, std::unordered_map<NodeId, std::unordered_map<TensorId, bool>> const &before,
                           std::string const &pass_name, std::vector<std::pair<NodeId, TensorId>> const &compensated) {
    auto const after = observed_writes(graph);
    for (auto const &[nid, per_tid] : after) {
        auto const nit = before.find(nid);
        if (nit == before.end())
            continue; // node created by the pass: no baseline
        for (auto const &[tid, sees_writer] : per_tid) {
            auto const tit = nit->second.find(tid);
            if (tit == nit->second.end())
                continue; // input redirected by the pass: no baseline
            if (tit->second && !sees_writer) {
                // The pass may declare a read whose writer it removed while
                // compensating the reader (e.g. folding a deleted scale into
                // this einsum's prefactor); the structural guard is waived for
                // exactly those (reader, tensor) pairs.
                if (std::ranges::find(compensated, std::pair{nid, tid}) != compensated.end()) {
                    continue;
                }
                std::string node_label  = "?";
                std::string tensor_name = "?";
                for (auto const &node : graph.nodes()) {
                    if (node.id == nid) {
                        node_label = node.label;
                        break;
                    }
                }
                if (auto const *handle = graph.find_tensor(tid)) {
                    tensor_name = handle->name;
                }
                EINSUMS_THROW_EXCEPTION(
                    std::logic_error,
                    "Graph '{}': pass '{}' broke program order: node '{}' (id={}) read tensor '{}' (id={}) from an in-graph "
                    "writer before the pass, but the writer now sits AFTER the reader (or was removed), so the read would "
                    "observe the tensor's initial contents. Rewrite passes must place replacement writers at the first "
                    "replaced node's position, never append them (see GEMMBatching/LCCF).",
                    graph.name(), pass_name, node_label, nid, tensor_name, tid);
            }
        }
    }
}

/// A read-only phase that moved ``Graph::structure_version`` broke its own
/// contract, and the diagnosis has to name the pass rather than surface later as
/// a stale annotation or a re-planned schedule nobody asked for.
void check_read_only_phase(Graph const &graph, OptimizerPass const &pass, std::uint64_t before) {
    auto const phase = pass.phase();
    if (phase != PassPhase::Analysis && phase != PassPhase::Diagnostic) {
        return;
    }
    if (graph.structure_version() == before) {
        return;
    }
    EINSUMS_THROW_EXCEPTION(std::logic_error,
                            "Graph '{}': pass '{}' declares phase '{}', which may only write annotations, but it changed the "
                            "graph's structure (structure_version {} -> {}). Either the pass belongs in a structural phase or "
                            "the node-set change is a bug; a read-only phase is re-run after structural passes, so a rewrite "
                            "here would be applied more than once.",
                            graph.name(), pass.name(), phase, before, graph.structure_version());
}

/// Every graph's node set, as the ids it holds, beside the counter that must move when it changes.
/// Keyed by address, because a pass that creates a sub-graph gives it no baseline to compare.
struct DeclaredStructure {
    std::vector<NodeId> ids;
    std::uint64_t       version{0};
};

std::unordered_map<Graph const *, DeclaredStructure> declared_structure(Graph &root) {
    std::unordered_map<Graph const *, DeclaredStructure> out;
    auto const                                           take = [&out](Graph &graph) {
        // Nodes captured since the last pass have no id yet; settling them first keeps them from
        // reading as nodes the next pass added. Numbering does not change the node set.
        graph.assign_node_ids();
        DeclaredStructure entry{.ids = {}, .version = graph.structure_version()};
        entry.ids.reserve(graph.nodes().size());
        for (auto const &node : graph.nodes()) {
            entry.ids.push_back(node.id);
        }
        std::ranges::sort(entry.ids);
        out.emplace(&graph, std::move(entry));
    };
    take(root);
    root.for_each_descendant(std::function<void(Graph &)>{take});
    return out;
}

/// A pass that added or removed nodes without moving ``Graph::structure_version`` hid its rewrite
/// from the phase rule: the manager would not re-run analysis over the new nodes, and a read-only
/// phase could rewrite unnoticed. add_node and the erase/replace/insert helpers declare it
/// themselves; a pass that edits ``nodes()`` directly must call note_structural_change(). Checked
/// against the node ids as a set, since a re-sort changes the order and is not structural.
void check_structure_declared(Graph &root, std::unordered_map<Graph const *, DeclaredStructure> const &before,
                              std::string const &pass_name) {
    auto const check = [&](Graph &graph) {
        auto const it = before.find(&graph);
        if (it == before.end() || graph.structure_version() != it->second.version) {
            return;
        }
        std::vector<NodeId> ids;
        ids.reserve(graph.nodes().size());
        for (auto const &node : graph.nodes()) {
            ids.push_back(node.id);
        }
        std::ranges::sort(ids);
        if (ids != it->second.ids) {
            EINSUMS_THROW_EXCEPTION(std::logic_error,
                                    "Graph '{}': pass '{}' changed the node set ({} -> {} nodes) without moving structure_version. A "
                                    "pass that edits nodes() directly must call Graph::note_structural_change().",
                                    graph.name(), pass_name, it->second.ids.size(), ids.size());
        }
    };
    check(root);
    root.for_each_descendant(std::function<void(Graph &)>{check});
}

} // namespace

PassManager &PassManager::disable(std::string pass_name) {
    _switches[std::move(pass_name)] = false;
    return *this;
}

PassManager &PassManager::enable(std::string pass_name) {
    _switches[std::move(pass_name)] = true;
    return *this;
}

void verify_after_pass(Graph const &graph, std::string_view pass_name) {
    if (!config::get(option::PassVerify)) {
        return;
    }
    auto const problems = graph.verify();
    if (problems.empty()) {
        return;
    }
    std::string report;
    for (auto const &problem : problems) {
        report += "\n  " + problem;
    }
    EINSUMS_THROW_EXCEPTION(std::logic_error, "pass '{}' left the graph malformed ({} problem(s)):{}", pass_name, problems.size(), report);
}

bool OptimizerPass::understands(Graph const &graph, Node const &node) const {
    auto const understood = understood_features();
    return !understood.has_value() || understood->covers(features_of(graph, node));
}

bool OptimizerPass::admits(Graph const &graph, Node const &node) const {
    if (understands(graph, node)) {
        return true;
    }
    decline_unknown_features(graph, node);
    return false;
}

void OptimizerPass::decline_unknown_features(Graph const &graph, Node const &node) const {
    // Name only what is missing: the features the pass does understand say nothing about why it stopped.
    NodeFeatures const features   = features_of(graph, node);
    auto const         understood = understood_features();
    NodeFeatures const unknown    = understood.has_value() ? understood->missing_from(features) : features;
    note_skip(UnknownFeature, fmt::format("node '{}': {}", node.label, describe_features(unknown)),
              Decision{.graph = graph.name(), .node = node.id, .node_label = node.label});
}

namespace {

/// One node a pass promised to leave alone, and what it looked like before.
struct Untouchable {
    std::string  fingerprint;
    std::string  label;
    NodeFeatures unknown;
};
using UntouchableMap = std::map<std::pair<Graph const *, NodeId>, Untouchable>;

// NOLINTNEXTLINE(misc-no-recursion): sub-graphs nest.
void collect_untouchable(Graph const &graph, NodeFeatures understood, UntouchableMap &out) {
    for (auto const &node : graph.nodes()) {
        auto const features = features_of(graph, node);
        if (!understood.covers(features)) {
            out.emplace(std::pair{&graph, node.id},
                        Untouchable{graph_ir::node_fingerprint(graph, node), node.label, understood.missing_from(features)});
        }
        for_each_child_graph(node, [&](Graph const &child) { collect_untouchable(child, understood, out); });
    }
}

// NOLINTNEXTLINE(misc-no-recursion): sub-graphs nest.
void index_nodes(Graph const &graph, std::map<std::pair<Graph const *, NodeId>, Node const *> &out) {
    for (auto const &node : graph.nodes()) {
        out.emplace(std::pair{&graph, node.id}, &node);
        for_each_child_graph(node, [&](Graph const &child) { index_nodes(child, out); });
    }
}

/// The nodes @p pass promised to leave alone, when there is a promise to check.
UntouchableMap untouchable_before(Graph const &graph, OptimizerPass const &pass) {
    UntouchableMap out;
    auto const     understood = pass.understood_features();
    if (understood.has_value() && config::get(option::PassVerify)) {
        collect_untouchable(graph, *understood, out);
    }
    return out;
}

/// Throw if @p pass rewrote or removed a node carrying a feature it does not understand.
void check_untouched(Graph const &graph, UntouchableMap const &before, std::string_view pass_name) {
    if (before.empty()) {
        return;
    }
    std::map<std::pair<Graph const *, NodeId>, Node const *> now;
    index_nodes(graph, now);
    std::string report;
    for (auto const &[key, was] : before) {
        auto const hit = now.find(key);
        if (hit == now.end()) {
            report += fmt::format("\n  removed node #{} '{}', which carries {}", key.second, was.label, describe_features(was.unknown));
        } else if (graph_ir::node_fingerprint(*key.first, *hit->second) != was.fingerprint) {
            report += fmt::format("\n  rewrote node #{} '{}', which carries {}", key.second, was.label, describe_features(was.unknown));
        }
    }
    if (!report.empty()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error, "pass '{}' changed nodes carrying features it does not declare it understands:{}",
                                pass_name, report);
    }
}

} // namespace

/// Run a single pass on @p graph and, when the pass opts in via
/// ``recurse_into_subgraphs()``, on every descendant loop body /
/// conditional branch in post-order (children before re-running on parent
/// is not required, passes either rewrite a level in isolation or hoist
/// from children into the parent in a single ``run()`` call on the
/// parent). Returns ``true`` if any invocation of @p pass modified its
/// graph.
bool apply_single_pass(OptimizerPass &pass, Graph &graph) {
    PassManager manager;
    manager.add(std::shared_ptr<OptimizerPass>(&pass, [](OptimizerPass *) {}));
    return graph.apply(manager);
}

bool run_pass_tree(OptimizerPass &pass, Graph &graph) {
    std::size_t const from     = pass.num_decisions();
    bool              modified = pass.transform(graph);
    pass.name_graph(from, graph.name());
    if (pass.recurse_into_subgraphs()) {
        // The children see this graph as their innermost enclosing one, for as long as they run.
        struct Enclosed {
            std::vector<Graph const *> &chain;
            ~Enclosed() { chain.pop_back(); }
        };
        pass._enclosing.push_back(&graph);
        Enclosed const enclosed{pass._enclosing};
        // The children are COLLECTED before any of them is run, and that is load-bearing rather
        // than tidy. A pass whose effect on a body lands in the parent -- a region rewrite
        // hoisting a setup out of a loop is the case that forced this -- inserts a node into the
        // very vector `for_each_subgraph` is walking, and a visitor called from inside that walk
        // would then be holding an invalidated iterator. The pointers survive the insertion
        // because a body is held by shared_ptr from its descriptor, so a snapshot of them is
        // exactly as valid after the parent's node vector reallocates as before it. A sub-graph
        // the pass itself creates is not visited this apply, which is the right answer as well:
        // the setup a rewrite just emitted is not a region for the same rewrite to raise.
        std::vector<Graph *> children;
        graph.for_each_subgraph([&children](Graph &sub) { children.push_back(&sub); });
        for (Graph *sub : children) {
            if (run_pass_tree(pass, *sub)) {
                modified = true;
            }
        }
    }
    return modified;
}

void PassManager::set_max_memory(std::string const &bytes) {
    _max_memory = string_util::memory_string(bytes);
}

bool PassManager::run(Graph &graph) {
    WAGGLE_ZONE("PassManager::run({})", graph.name());

    // Every pass reads the budget through passes::detail::memory_budget, which takes this
    // pipeline's while it runs. A pipeline naming none keeps the one it runs inside, and the graph
    // records what it was planned against, so a replay is held to that.
    passes::detail::ScopedMemoryBudget const budget(_max_memory);
    graph.set_planned_memory_budget(passes::detail::pipeline_memory_budget);

    // What a tensor declares about its symmetry is read now, not only when it was registered.
    graph.refresh_declared_symmetry();

    // Two sources of "skip this pass", and the more specific one wins. The option
    // is what a user types with no rebuild; a switch is what this program said
    // about this pipeline. A program that called enable() and silently did not get
    // the pass would be the surprise the whole surface exists to remove.
    auto const from_option = parse_disabled_passes();
    auto const is_disabled = [&](std::string const &pass_name) {
        if (auto const hit = _switches.find(pass_name); hit != _switches.end()) {
            return !hit->second;
        }
        return from_option.contains(pass_name);
    };

    // Every name either source mentions, so one that matches no pass in this
    // pipeline can be reported rather than doing nothing in silence.
    std::set<std::string> unmatched(from_option.begin(), from_option.end());
    for (auto const &[pass_name, on] : _switches) {
        unmatched.insert(pass_name);
    }
    for (auto const &pass : _passes) {
        unmatched.erase(pass->name());
    }
    _last_unmatched.assign(unmatched.begin(), unmatched.end());
    _last_skipped.clear();
    for (auto const &pass_name : _last_unmatched) {
        EINSUMS_LOG_WARN("PassManager: pass switch '{}' matches no pass in this pipeline, so it does nothing; check the "
                         "spelling, or whether this build has that pass",
                         pass_name);
    }

    bool const analyze = config::get(option::PassAnalyze);
    bool const verbose = config::get(option::PassVerbose);

    // A level nobody set programmatically comes from the option, so a report
    // can be turned on from a command line without editing the program. A
    // caller that chose its own level keeps it.
    if (_verbosity == 0) {
        if (auto const level = static_cast<int>(config::get(option::PassVerbosity)); level > 0) {
            set_verbosity(level);
        }
    }

    bool any_modified = false;
    // Has a structural pass changed the node set since the last time the
    // analysis phase looked at it? Cleared by each analysis pass that runs, set
    // by every structural pass that reports a modification. When it is still
    // set at the end of the pipeline, the annotations describe a node set that
    // no longer exists and the analysis passes are re-run over the final one.
    bool structure_stale_for_analysis = false;
    for (auto &pass : _passes) {
        if (is_disabled(pass->name())) {
            _last_skipped.push_back(pass->name());
            // TRACE: a pipeline isolated to one pass skips every other pass on each apply, and
            // disabled_passes() and the verbosity-1 passes logger already report the skips.
            EINSUMS_LOG_TRACE("PassManager: skipping disabled pass '{}'", pass->name());
            if (_verbosity >= 1) {
                einsums::detail::get_passes_logger().info("[PassManager] {}: DISABLED", pass->name());
            }
            continue;
        }

        WAGGLE_ZONE("pass:{}", pass->name());

        size_t nodes_before = graph.num_nodes();
        auto   t0           = std::chrono::high_resolution_clock::now();

        // Zero the pass's counters ONCE per apply. run() must not do this
        // itself: the recursive driver calls it per subgraph, so a reset there
        // would leave the getters reporting only the last subgraph visited.
        pass->reset_all_stats();

        // Fresh per pass, per run: an allowance is what THIS pass may spend on THIS graph, and a
        // deadline that survived a run would hand the second graph whatever the first left over.
        pass->set_budget(pass_budget());

        // A setup node's own operand lists are derived from its body, and a pass earlier in
        // this pipeline may have captured one (FactorizationPass emits a fitting) or emitted
        // into one. Refreshed here so every pass sees a setup as the ordinary writer of what
        // it produces, whether or not it goes on to ask for a sort.
        graph.refresh_setup_io();

        if (analyze) {
            // Analysis-only: save node list, run pass, log results, restore.
            // Sub-graph recursion is intentionally skipped here, we only
            // want to *measure* the top-level effect, not mutate
            // descendants (we don't snapshot them).
            auto saved_nodes = graph.nodes();

            std::size_t const from = pass->num_decisions();
            // The pass itself, not run(): the graph is restored below, and a record of the change
            // would outlive it.
            bool const modified = pass->transform(graph);
            pass->name_graph(from, graph.name());
            auto   t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            EINSUMS_LOG_INFO("PassManager [analyze]: pass '{}' {} the graph ({} -> {} nodes, {:.2f} ms)", pass->name(),
                             modified ? "would modify" : "did not modify", nodes_before, graph.num_nodes(), ms);

            // Restore original graph state. Putting the old node list back is
            // itself a node-set change, so declare it: a plan built against the
            // list the pass produced does not describe this one.
            graph.restore_nodes(std::move(saved_nodes));
            graph.topological_sort();
        } else {
            auto const baseline         = observed_writes(graph);
            auto const structure_before = graph.structure_version();
            auto const untouchable      = untouchable_before(graph, *pass);
            auto const declared = config::get(option::PassVerify) ? declared_structure(graph) : decltype(declared_structure(graph)){};
            bool const modified = run_pass_tree(*pass, graph);
            settle_node_ids(graph, pass->name());
            verify_after_pass(graph, pass->name());
            check_structure_declared(graph, declared, pass->name());
            check_untouched(graph, untouchable, pass->name());
            auto   t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            check_read_only_phase(graph, *pass, structure_before);

            // Recorded on the graph handed in, which is the one a save is asked about, even when
            // the change was in a sub-graph the pass recursed into.
            if (modified) {
                pass->note_change(graph);
            }

            switch (pass->phase()) {
            case PassPhase::Analysis:
                // Annotations now describe the current node set.
                structure_stale_for_analysis = false;
                break;
            case PassPhase::StructuralAlgebraic:
            case PassPhase::StructuralResource:
                structure_stale_for_analysis = structure_stale_for_analysis || modified;
                break;
            case PassPhase::Tuning:
            case PassPhase::Diagnostic:
                break;
            }

            if (modified) {
                any_modified = true;
                check_observed_writes(graph, baseline, pass->name(), pass->compensated_reads());
            }
            WAGGLE_ANNOTATE("modified", modified ? "true" : "false");

            if (verbose || modified) {
                EINSUMS_LOG_INFO("PassManager: pass '{}' {} ({} -> {} nodes, {:.2f} ms)", pass->name(), modified ? "MODIFIED" : "no change",
                                 nodes_before, graph.num_nodes(), ms);
            }
            // Per-pass summary when verbosity is enabled. The passes logger is independent of
            // the library's log level, so `pm.set_verbosity(1)` always shows it.
            if (_verbosity >= 1) {
                einsums::detail::get_passes_logger().info("[PassManager] {}: {} ({} -> {} nodes, {:.2f} ms)", pass->name(),
                                                          modified ? "MODIFIED" : "no change", nodes_before, graph.num_nodes(), ms);
            }
        }
    }

    // Post-run annotation consistency. The default pipeline runs its analysis
    // passes before the rewrites that change the node set: SpacePropagation
    // ahead of the algebraic cluster, SymmetryPropagation ahead of the GPU,
    // distributed and tail blocks. A structural pass after either leaves its
    // output describing a node set that has since gained or lost nodes,
    // transfers, slices or SUMMA loops. Re-running them once at the end is the
    // smallest thing that makes "after run(), the annotations match the graph"
    // true without giving up the early annotations the rewrites read.
    //
    // Deliberately NOT a reset_all_stats() re-run: the counters accumulate
    // across the two invocations, so explain() and num_inferred() report what
    // the pipeline inferred in total rather than only what the second, usually
    // idempotent, sweep added. Skipped in analyze mode, where the graph is
    // restored after every pass and there is no final node set to annotate.
    if (structure_stale_for_analysis && !analyze) {
        for (auto &pass : _passes) {
            if (pass->phase() != PassPhase::Analysis || is_disabled(pass->name())) {
                continue;
            }
            WAGGLE_ZONE("reanalyze:{}", pass->name());
            auto const structure_before = graph.structure_version();
            run_pass_tree(*pass, graph);
            check_read_only_phase(graph, *pass, structure_before);
            EINSUMS_LOG_INFO("PassManager: re-ran analysis pass '{}' after a structural change", pass->name());
            if (_verbosity >= 1) {
                einsums::detail::get_passes_logger().info("[PassManager] {}: re-run (structure changed after the analysis phase)",
                                                          pass->name());
            }
        }
    }

    return any_modified;
}

// ── Passes registered from outside the library ─────────────────────────────

namespace {

struct RegisteredPass {
    DefaultPassRegistration                         info;
    std::function<std::shared_ptr<OptimizerPass>()> factory;
};

struct DefaultPassRegistry {
    std::shared_mutex           mutex;
    std::vector<RegisteredPass> entries;
};

DefaultPassRegistry &default_pass_registry() {
    static DefaultPassRegistry registry;
    return registry;
}

/// The library's default passes that only a build with their backend constructs. An anchor on one
/// is valid everywhere and simply finds nothing to stand beside on a build without it.
constexpr std::array<std::string_view, 11> backend_gated_passes{
    "DeviceEligibility",       "GPUPlacement", "TransferInsertion", "TransferElimination",    "GPUDiagnostics",
    "StreamAssignment",        "InputSlicing", "SUMMAExpansion",    "CommunicationInsertion", "CommunicationElimination",
    "CommunicationScheduling",
};

} // namespace

/// Lets register_default_pass read the library's own list, which PassManager keeps private.
class DefaultPassRegistryAccess {
  public:
    static std::vector<std::shared_ptr<OptimizerPass>> builtin() { return PassManager::build_builtin_default_passes(); }
};

namespace {

/// Put a fresh pass from every registration beside its anchor in @p list, skipping a registration
/// whose anchor @p list does not hold.
void splice_registered_passes(std::vector<std::shared_ptr<OptimizerPass>> &list) {
    std::vector<RegisteredPass> entries;
    {
        auto                               &registry = default_pass_registry();
        std::shared_lock<std::shared_mutex> lock(registry.mutex);
        entries = registry.entries;
    }
    // Passes already placed after each anchor, so a later registration lands after them and the
    // list keeps registration order on every side of every anchor.
    std::unordered_map<std::string, std::size_t> placed_after;
    for (auto const &entry : entries) {
        auto const anchor = std::ranges::find_if(list, [&entry](auto const &pass) { return pass->name() == entry.info.anchor; });
        if (anchor == list.end()) {
            continue;
        }
        auto pass = entry.factory();
        if (!pass) {
            EINSUMS_LOG_WARN("Default pipeline: the factory for '{}' (registered by {}) returned no pass; it is skipped", entry.info.name,
                             entry.info.owner);
            continue;
        }
        auto const        position = static_cast<std::size_t>(anchor - list.begin());
        std::size_t const at       = entry.info.where == PassAnchor::Before ? position : position + 1 + placed_after[entry.info.anchor]++;
        list.insert(list.begin() + static_cast<std::ptrdiff_t>(at), std::move(pass));
    }
}

} // namespace

void register_default_pass(std::string_view anchor, PassAnchor where, std::function<std::shared_ptr<OptimizerPass>()> factory,
                           std::string_view owner) {
    if (!factory) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "register_default_pass: no factory was given for the pass beside '{}'", anchor);
    }
    if (owner.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "register_default_pass: the pass beside '{}' needs an owner to name in diagnostics",
                                anchor);
    }
    auto const probe = factory();
    if (!probe) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "register_default_pass: {}'s factory for the pass beside '{}' returned null", owner,
                                anchor);
    }
    std::string const name = probe->name();

    std::vector<std::string> builtin;
    for (auto const &pass : DefaultPassRegistryAccess::builtin()) {
        builtin.push_back(pass->name());
    }
    builtin.insert(builtin.end(), backend_gated_passes.begin(), backend_gated_passes.end());

    auto                               &registry = default_pass_registry();
    std::unique_lock<std::shared_mutex> lock(registry.mutex);
    auto const                          registered = [&registry](std::string_view candidate) {
        return std::ranges::any_of(registry.entries, [candidate](RegisteredPass const &entry) { return entry.info.name == candidate; });
    };
    if (std::ranges::find(builtin, name) != builtin.end() || registered(name)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "register_default_pass: {} registers a pass named '{}', which a default pass already is; pass names are "
                                "what anchors and disable() find a pass by, so they must be unique",
                                owner, name);
    }
    if (std::ranges::find(builtin, anchor) == builtin.end() && !registered(anchor)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "register_default_pass: {} anchors '{}' on '{}', which is no default pass of any build and no registered "
                                "pass, so it would never run",
                                owner, name, anchor);
    }
    registry.entries.push_back(RegisteredPass{
        .info    = DefaultPassRegistration{.name = name, .anchor = std::string(anchor), .where = where, .owner = std::string(owner)},
        .factory = std::move(factory)});
}

std::vector<DefaultPassRegistration> registered_default_passes() {
    auto                                &registry = default_pass_registry();
    std::shared_lock<std::shared_mutex>  lock(registry.mutex);
    std::vector<DefaultPassRegistration> out;
    out.reserve(registry.entries.size());
    for (auto const &entry : registry.entries) {
        out.push_back(entry.info);
    }
    return out;
}

PassManager PassManager::create_default() {
    PassManager pm;
    pm.populate_default();
    return pm;
}

double tier_bound(PassTier tier, double epsilon) {
    switch (tier) {
    case PassTier::BitwiseExact:
    case PassTier::Tuning:
        return 0.0;
    case PassTier::ReAssociating:
        // Generous by design; see the header for why the constant is not delicate. A thousand
        // epsilon is about 2.3e-13 in double, three orders above anything this tier has measured
        // and nine below what a wrong contraction produces.
        return 1024.0 * epsilon;
    case PassTier::Lossy:
        // Not a constant, and not this function's to invent: a lossy pass declares its own
        // tolerance and the graph composes them per output.
        return std::numeric_limits<double>::infinity();
    }
    return std::numeric_limits<double>::infinity();
}

SearchBudget PassManager::pass_budget() const {
    // An explicit setting wins over the option: the more specific statement about this pipeline
    // is the one that should, which is the same rule `enable` follows against `einsums:pass:disable`.
    std::int64_t const allowance = _budget_explicit ? _budget_ms : config::get(option::GraphOptimizerBudget);
    return allowance > 0 ? SearchBudget{std::chrono::milliseconds{allowance}} : SearchBudget{};
}

void PassManager::populate_filtered(std::initializer_list<PassPhase> keep) {
    for (auto &pass : build_default_passes()) {
        if (std::ranges::find(keep, pass->phase()) != keep.end()) {
            add(std::move(pass));
        }
    }
}

PassManager PassManager::filtered_default(std::initializer_list<PassPhase> keep) {
    PassManager pm;
    pm.populate_filtered(keep);
    return pm;
}

void PassManager::populate_analysis() {
    populate_filtered({PassPhase::Analysis, PassPhase::Diagnostic});
}

void PassManager::populate_structural() {
    populate_filtered({PassPhase::StructuralAlgebraic});
}

void PassManager::populate_resource() {
    populate_filtered({PassPhase::StructuralResource});
}

void PassManager::populate_tuning() {
    populate_filtered({PassPhase::Tuning});
}

PassManager PassManager::analysis_pass_manager() {
    return filtered_default({PassPhase::Analysis, PassPhase::Diagnostic});
}

PassManager PassManager::structural_pass_manager() {
    return filtered_default({PassPhase::StructuralAlgebraic});
}

PassManager PassManager::resource_pass_manager() {
    return filtered_default({PassPhase::StructuralResource});
}

PassManager PassManager::tuning_pass_manager() {
    return filtered_default({PassPhase::Tuning});
}

std::vector<std::pair<std::string, PassPhase>> PassManager::phase_of_each() const {
    std::vector<std::pair<std::string, PassPhase>> out;
    out.reserve(_passes.size());
    for (auto const &p : _passes) {
        out.emplace_back(p->name(), p->phase());
    }
    return out;
}

PassManager PassManager::create_for(OptLevel level) {
    PassManager pm;
    switch (level) {
    case OptLevel::O0:
        break;
    case OptLevel::O1: {
        // Cleanup cluster only: reduce node count, no restructuring, no
        // memory planning. Matches the head of populate_default().
        std::vector<std::shared_ptr<OptimizerPass>> list{
            std::make_shared<passes::ConstantFolding>(),
            std::make_shared<passes::ScaleAbsorption>(),
            std::make_shared<passes::PermuteFusion>(),
            std::make_shared<passes::CSE>(),
            std::make_shared<passes::DeadNodeElimination>(),
            std::make_shared<passes::ElementWiseFusion>(),
            // Materialization is correctness-enabling, not an optimization: a
            // graph that uses declare_tensor() cannot execute without it, and
            // the execute-time "still deferred" diagnostic tells users that
            // graph.optimize() fixes the problem, at every level above O0.
            // After DNE so dead deferred tensors are not allocated.
            std::make_shared<passes::Materialization>(),
        };
        splice_registered_passes(list);
        for (auto &pass : list) {
            pm.add(std::move(pass));
        }
        break;
    }
    case OptLevel::O2:
        pm.populate_default();
        break;
    }
    return pm;
}

std::string PassManager::explain() const {
    // Each pass reports its own statistics; see OptimizerPass::explain. A pass
    // that did nothing returns nothing, so a quiet report means a quiet
    // pipeline, and a pass defined outside this library is summarized like any
    // other rather than being invisible to a type switch here.
    std::string out;
    for (auto const &p : _passes) {
        // The phase leads each line: a rewrite that is right on one machine and
        // wrong on another is a phase question first, and the label is what says
        // whether a saved graph would have kept this decision or re-derived it.
        auto const tag = fmt::format("  - [{}] ", p->phase());
        for (auto const &entry : p->explain()) {
            out += tag;
            out += entry;
            out += '\n';
        }
    }

    bool const applied_anything = !out.empty();

    // From verbosity 2 up, follow what the pipeline DID with what it DECLINED
    // and why. A pipeline that looks inert is the case where this matters most:
    // "no optimizations applied" alone cannot distinguish "this graph was
    // already optimal" from "every candidate was rejected by one gate you could
    // have satisfied", and those call for opposite responses from the user.
    if (_verbosity >= 2) {
        std::string skipped;
        for (auto const &p : _passes) {
            auto const reasons = p->skip_reasons();
            if (reasons.empty()) {
                continue;
            }
            skipped += "  - ";
            skipped += p->name();
            skipped += " declined:\n";
            for (auto const &[reason, count] : reasons) {
                skipped += fmt::format("      {} candidate(s): {}\n", count, reason);
            }
        }
        if (!skipped.empty()) {
            if (applied_anything) {
                out += '\n';
            }
            out += "  not applied:\n";
            out += skipped;
        }
    }

    if (!applied_anything && _last_skipped.empty() && _last_unmatched.empty()) {
        out.insert(0, "  (no optimizations applied)\n");
    }

    // A switched-off pass is reported at EVERY verbosity, unlike the skip tally
    // above. "No optimizations applied" and "the pass that would have applied one
    // was switched off" look identical in a report that omits this, and the second
    // is usually a leftover environment variable from the last bisect run.
    if (!_last_skipped.empty()) {
        if (!out.empty()) {
            out += '\n';
        }
        out += "  switched off for this run:\n";
        for (auto const &pass_name : _last_skipped) {
            out += fmt::format("  - {}\n", pass_name);
        }
    }

    // A name that matched nothing is the silent-typo mode, and it is worth more
    // noise than a skip: the user asked for something that did not happen and
    // nothing else in the run will say so.
    if (!_last_unmatched.empty()) {
        if (!out.empty()) {
            out += '\n';
        }
        out += "  switch names matching no pass in this pipeline:\n";
        for (auto const &pass_name : _last_unmatched) {
            out += fmt::format("  - {} (misspelled, or a pass this build does not have)\n", pass_name);
        }
    }
    return out;
}

void PassManager::populate_default() {
    // Appends, rather than replacing: the canonical list is built once by
    // build_default_passes() so populate_default() and the phase-filtered
    // factories cannot drift apart.
    for (auto &pass : build_default_passes()) {
        add(std::move(pass));
    }
}

std::vector<std::shared_ptr<OptimizerPass>> PassManager::build_default_passes() {
    auto list = build_builtin_default_passes();
    splice_registered_passes(list);
    return list;
}

std::vector<std::shared_ptr<OptimizerPass>> PassManager::build_builtin_default_passes() {
    std::vector<std::shared_ptr<OptimizerPass>> list;

    // Detect hardware once and share the cost_model across cost-model passes.
    auto cost_model = CostModel::detect_default();

    // Provenance first, and it really does have to be first: a tag says what a tensor IS, and
    // DeltaElimination below cannot recognize a delta somebody permuted before contracting
    // unless the tag has already travelled across that permute. Costs one walk of the node set
    // and writes annotations only.
    list.push_back(std::make_shared<passes::ProvenancePropagation>());

    // Lowering, so it comes before everything: a tiled op is one opaque Custom
    // node that no pass below can read, and expanding it into per-tile DENSE nodes
    // is what puts those tiles in front of CSE, ContractionPlanning, GEMMBatching,
    // InplaceOptimization and MemoryPlanning. Running it after any of them would
    // just mean those passes saw the unreadable form. Self-gating: it declines
    // above its node budget, and declines rather than guessing whenever tile
    // sparsity is not decidable, so a graph with no tiled operands is untouched.
    // Shares the detected cost model with the passes below, so the densify
    // decision and their planning are made against one profile.
    list.push_back(std::make_shared<passes::TiledExpansion>(4096, -1.0, passes::Densify::Auto, passes::FuseTiles::Auto, cost_model));

    // Space propagation and cross-space validation, before any rewrite. Propagation fills in the
    // index spaces of graph-owned intermediates from the annotations on their producers' operands,
    // so the algebraic passes below and the check after it see a fully annotated program when the
    // user annotated only the inputs; the end-of-run re-analysis refreshes it after the rewrites.
    // The check then asks whether any contraction letter binds a slot of one space against a slot
    // of another, which is a question about what the author wrote, so it must run before
    // DeltaElimination reduces a contraction over disjoint spaces to its prefactor and hides the
    // error. Read-only and silent unless something is wrong: the
    // findings reach graph.explain() and print_report(), never stdout.
    list.push_back(std::make_shared<passes::SpacePropagation>());
    list.push_back(std::make_shared<passes::CrossSpaceValidation>());

    // Delta elimination ahead of the cleanup cluster, because what it leaves behind is exactly
    // what that cluster is for: dissolving an intermediate strands the Alloc and Free that
    // named it, and DeadNodeElimination three entries below removes them. Running it after
    // would leave a dead allocation in every graph it fired on.
    //
    // Self-gating, and cheaply: it declines before forming a single region when no tensor in
    // the graph is declared an identity, which is every graph that has not been annotated.
    list.push_back(std::make_shared<passes::DeltaElimination>());

    // Graph-transforming passes (reduce node count first).
    // Order matters: PermuteFusion runs before CSE/DNE so duplicate
    // permute→einsum patterns collapse into the same fused node, and
    // before Materialization / GPU placement so those passes don't
    // allocate / place tensors that are about to be removed.
    //
    // First of the group: the antisymmetrizer cluster, then the expansion that
    // lowers a permutation operator into an einsum plus permuted accumulations
    // (so later passes see ordinary nodes and MemoryPlanning places the
    // temporary). The cluster must precede the expansion, which strips the
    // operator all four match on.
    //
    // The order within it is forced. Detection establishes leaf facts by reading
    // the bound inputs; linearity pulls `V := W + P(X)` into one operator so the
    // fold can see the operator standing behind a linear combination; inference
    // carries the leaf facts to the premise the fold needs; the fold collapses
    // the contraction and emits its own per-bind guard.
    //
    // Each declines after one walk on a graph that names no operator, so
    // Detection never reads tensor data unless an operator asked about it.
    //
    // Measured on the naive whole-tensor (T) of examples/toy: 1.4x, with
    // detection costing about 70 ms once against roughly 9 ms saved per
    // evaluation.
    list.push_back(std::make_shared<passes::AntisymmetryDetection>());
    list.push_back(std::make_shared<passes::AntisymmetrizerLinearity>());
    list.push_back(std::make_shared<passes::AntisymmetryInference>());
    list.push_back(std::make_shared<passes::AntisymmetrizerFolding>());
    list.push_back(std::make_shared<passes::AntisymmetrizerExpansion>());
    list.push_back(std::make_shared<passes::ConstantFolding>());
    list.push_back(std::make_shared<passes::ScaleAbsorption>());
    list.push_back(std::make_shared<passes::PermuteFusion>());
    list.push_back(std::make_shared<passes::CSE>());
    list.push_back(std::make_shared<passes::DeadNodeElimination>());
    // Fold the CCSD symmetrization idiom (r2 += s*(tmp + P(tmp))) before
    // ElementWiseFusion, which would otherwise compose the two axpby into one
    // executor and hide the pattern. Recurses into loop bodies (the residual).
    list.push_back(std::make_shared<passes::SymmetrizedAccumulation>());
    list.push_back(std::make_shared<passes::ElementWiseFusion>());
    // Fold transpose-paired contractions (the CCSD 2J-K idiom) into one
    // contraction against L = sum_k a_k P_k(B), and do it BEFORE
    // LoopInvariantHoisting: LCCF emits the L construction as its own node, whose
    // only input is the paired operand, so when that operand is loop-invariant --
    // the common case, an integral block from one-time setup -- LIH lifts the
    // builder out of the loop and L is built once instead of every replay. Ordered
    // after ElementWiseFusion for the same reason CSE/DNE precede it: match on a
    // deduplicated, canonical node set.
    list.push_back(std::make_shared<passes::LinearCombinationContractionFolding>());
    // Factor a shared operand out of sibling accumulating contractions, next to
    // LCCF for the same reason and with the same ordering logic: it emits the sum
    // it builds as ordinary nodes, so when the summed operands are loop-invariant
    // LoopInvariantHoisting below lifts the build out of the iteration and the sum
    // is assembled once instead of every replay. Several consumers of one sum
    // share a single build, which is what turns a hand-named quantity like CCSD's
    // tau into one tensor. Self-gating on the shared cost model: it declines when
    // the axpy chain would cost more than the contractions it saves, which is the
    // bandwidth-bound case, so it is a no-op on graphs it cannot help.
    list.push_back(std::make_shared<passes::DistributiveFactoring>(cost_model));
    list.push_back(std::make_shared<passes::LoopInvariantHoisting>());
    // After the structural rewrites above have settled and hoisting has thinned
    // the bodies: rename reused scratch onto per-generation clones so false
    // WAR/WAW chains stop serializing otherwise independent work. Before the
    // planning cluster so ContractionPlanning/GEMMBatching/Reorder see the
    // widened dependency structure, and before Materialization so the clones
    // are allocated with everything else.
    list.push_back(std::make_shared<passes::ScratchPrivatization>());

    // What to compute, before anything decides how to store or schedule it. Self-gating twice
    // over: it declines unless `einsums:graph:structural-search` is on, and a graph with fewer
    // than two contractions never reaches region formation. Ahead of LayoutAssignment because it
    // decides which intermediates EXIST, and laying out a tensor that is about to be dissolved is
    // work thrown away; ahead of ContractionPlanning because the two would otherwise re-bracket
    // the same chains from different premises, and this one sees all the chains at once.
    list.push_back(std::make_shared<passes::MultiTermFactorization>());

    // Energy denominators, once the algebra has settled and before anything lays out, plans or
    // sizes the tensors: an outer sum, the division by it and the one reader of the quotient become
    // one node, so neither the denominator nor the quotient exists for LayoutAssignment to order,
    // ContractionPlanning to re-bracket or Materialization to allocate.
    list.push_back(std::make_shared<passes::DenominatorFusion>());

    // Storage order, once the algebraic node set has settled and before anything plans against
    // it. A contraction whose operand has no flat (M,K) reading is copied into one before the
    // vendor call, and which intermediates have such a reading is decided by the order their
    // axes are stored in - an order nobody promised, for a tensor the graph owns. Runs after the
    // rewrites above because it prices the contractions that actually survive, and before
    // ContractionPlanning / GEMMBatching / Materialization because those three plan against the
    // index lists and the extents this may change. Shares the detected cost model, so the copy
    // it prices and the chains they plan are judged against one machine.
    list.push_back(std::make_shared<passes::LayoutAssignment>(cost_model));

    // Chain restructuring belongs in the planning phase: it rewrites GEMM
    // chains using the shared cost model and declares DEFERRED intermediates,
    // so it must precede GEMMBatching/Reorder (which schedule the final
    // node set) and DistributionPlanning/Materialization (which size and
    // allocate the intermediates it introduces).
    list.push_back(std::make_shared<passes::ContractionPlanning>(cost_model));
    // Tiling, once the algebraic node set has settled: it slices the contractions that will
    // actually run, so a rewrite above that dissolves or re-brackets a large intermediate leaves
    // it nothing to do, and it runs before the passes that batch, schedule and allocate the loop
    // it emits. Self-gating on memory: under its default cap it declines before reading a node
    // unless the graph's tensors together exceed --einsums:max-memory, which is the case where
    // the captured schedule would not run at all.
    list.push_back(std::make_shared<passes::AxisTiling>(cost_model));
    // After AxisTiling, so a contraction it placed in a block loop is streamed there too: each
    // contraction that reads a backed tensor too large for its share of the budget reads it a slab
    // at a time. Before Materialization, which then never allocates a backed tensor no node reads
    // whole any more.
    list.push_back(std::make_shared<passes::SlabStreaming>());
    // GEMMBatching collapses groups of independent, shape-compatible
    // 2D×2D→2D einsums into a single BatchedGemm node backed by
    // blas::gemm_batch. Runs after CSE/DNE so duplicates/unused nodes
    // are already gone, and before Reorder so the scheduler sees the
    // batched node as one unit. Must stay BEFORE DistributionPlanning
    // (which reads EinsumDescriptor on every node): BatchedGemm nodes
    // aren't inspected by the distribution/GPU passes, so any einsums
    // that need those optimizations should not be batched first. A
    // future commit can gate GEMMBatching on the absence of a
    // distribution requirement.
    list.push_back(std::make_shared<passes::GEMMBatching>(cost_model));
    list.push_back(std::make_shared<passes::Reorder>());
    list.push_back(std::make_shared<passes::IOPrefetch>());

    // Deferred allocation: decide distribution, then materialize.
    // Runs before GPU passes so GPUPlacement sees correct tensor sizes.
    list.push_back(std::make_shared<passes::DistributionPlanning>());
    list.push_back(std::make_shared<passes::Materialization>());

    // Symmetry propagation: now that tensors exist, infer descriptors on
    // graph-owned intermediates and push them to the backing tensors so
    // the rank-2 BLAS dispatch (Phase 2) fires at graph.execute(). Runs
    // here (after Materialization, before GPU placement) so downstream
    // passes and executions see the inferred symmetry.
    list.push_back(std::make_shared<passes::SymmetryPropagation>());

    // Scaling analysis: the cost layer delivered as a user-facing report. Runs
    // after the validation so a report is not built on letters the check just
    // called wrong, and after the restructuring passes so the polynomials
    // describe the graph that will actually execute. Read-only, and a no-op
    // report on a graph with no contractions.
    list.push_back(std::make_shared<passes::ScalingAnalysis>());

    // Stream fusion: merge sibling contractions that sweep one large tensor
    // into a single storage-order pass. After Materialization (its size
    // thresholds read real dims) and SymmetryPropagation (which inspects the
    // einsums it may consume), and before GPU placement and the liveness
    // passes, which treat the fused Custom node as one unit. Declines
    // distributed operands; measured >= 1.5x on every qualifying shape
    // (thresholds gate the rest to no-ops). The shared cost_model derives the
    // output-size cap from the cache hierarchy (thread-private accumulators
    // must stay cache-resident).
    list.push_back(std::make_shared<passes::StreamContractionFusion>(cost_model));

    // GPU passes, only included when a GPU backend (or mock) is available.
    // GPUPlacement uses the shared CostModel for its cost model. DeviceEligibility runs first and
    // records which nodes a device can run; GPUPlacement then decides which of those it should.
    if constexpr (gpu::has_gpu || gpu::is_mock) {
        list.push_back(std::make_shared<passes::DeviceEligibility>());
        list.push_back(std::make_shared<passes::GPUPlacement>(cost_model));
        list.push_back(std::make_shared<passes::TransferInsertion>());
        list.push_back(std::make_shared<passes::TransferElimination>());
        list.push_back(std::make_shared<passes::GPUDiagnostics>());
        list.push_back(std::make_shared<passes::StreamAssignment>());
    }

    // Distributed communication passes (when MPI or mock is available).
    if constexpr (comm::has_mpi || comm::is_mock) {
        list.push_back(std::make_shared<passes::InputSlicing>());
        list.push_back(std::make_shared<passes::SUMMAExpansion>());
        list.push_back(std::make_shared<passes::CommunicationInsertion>());
        list.push_back(std::make_shared<passes::CommunicationElimination>());
        list.push_back(std::make_shared<passes::CommunicationScheduling>());
    }

    // Merge elementwise outputs into dying inputs BEFORE the liveness-based
    // passes: each merge removes a buffer, shortening the intervals
    // FreeInsertion and MemoryPlanning then work with.
    list.push_back(std::make_shared<passes::InplaceOptimization>());

    // Free intermediates after their last consumer to reduce peak memory.
    list.push_back(std::make_shared<passes::FreeInsertion>());

    // Analysis and planning passes (examine final graph).
    list.push_back(std::make_shared<passes::MemoryPlanning>());
    return list;
}

EINSUMS_NAMESPACE_END(compute_graph)
