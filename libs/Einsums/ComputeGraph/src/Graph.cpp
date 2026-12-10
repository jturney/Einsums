//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file Graph.cpp
/// @brief A graph as a container: its lifetime, its nodes, and its tensors.
///
/// The core of `Graph`, and the part every other `Graph/*.cpp` builds on. What
/// it holds is a node list, a tensor table, and the annotations hung off that
/// table; what it offers is the operations that keep those three consistent with
/// each other.
///
/// Graph's data lives in @ref detail::GraphState, whose defaulted moves carry
/// every member, so a new one needs no move code. Whether it also travels in a
/// saved file is a separate question, answered member by member in `GraphIR.cpp`.
///
/// The rest of the implementation, by subject:
///   - `Graph/Alias.cpp`         which tensors are views onto which
///   - `Graph/AliasGeometry.hpp` whether two handles share memory, and where
///   - `Graph/Schedule.cpp`      dependence edges, levels, threads, order
///   - `Graph/ControlFlow.cpp`   conditionals, loops, setup, accuracy budgets
///   - `Graph/Operations.cpp`    node and executor factories, operand validation
///   - `Graph/Execute.cpp`       replay, and the optimizer entry points
///   - `Graph/GpuDispatch.hpp`   the GPU BLAS fast paths replay tries first
///   - `Graph/Report.cpp`        timings, DOT, summaries, JSON, the registry

#include <Einsums/CXX23/Expected.hpp>
#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/Error.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/ComputeGraph/SpaceRegistryAccess.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Tensor/Tensor.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <ostream>
#include <queue>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

Graph::Graph(std::string name) {
    _name = std::move(name);
}

Graph::~Graph() {
    release();
}

void Graph::release() noexcept {
    // Cleanups first, newest first, while everything they might reach is still alive: later-
    // adopted objects may depend on earlier ones.
    _registry.run_cleanups();
    // An executor that outlives the graph, in a sub-graph body someone else still holds, now
    // throws instead of reading a destroyed graph.
    if (_anchor) {
        _anchor->_graph = nullptr;
        _anchor.reset();
    }
    unregister_graph(this);
}

Graph &GraphAnchor::graph() const {
    if (_graph == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::logic_error, "an executor ran after the graph it belongs to was destroyed or assigned over");
    }
    return *_graph;
}

std::shared_ptr<GraphAnchor const> Graph::anchor() {
    std::scoped_lock const lock(_content_mutex);
    if (!_anchor) {
        _anchor         = std::make_shared<GraphAnchor>();
        _anchor->_graph = this;
    }
    return _anchor;
}

void Graph::adopt(std::function<void()> deleter) {
    if (deleter) {
        _registry.add_cleanup(std::move(deleter));
    }
}

Graph::Graph(Graph &&other) noexcept : detail::GraphState(std::move(other)) {
    if (_anchor) {
        _anchor->_graph = this;
    }
    transfer_graph_registration(&other, this);
}

Graph &Graph::operator=(Graph &&other) noexcept {
    if (this != &other) {
        // What this graph held dies here, exactly as it would in the destructor.
        release();
        detail::GraphState::operator=(std::move(other));
        if (_anchor) {
            _anchor->_graph = this;
        }
        transfer_graph_registration(&other, this);
    }
    return *this;
}

NodeId Graph::add_node(Node node) {
    std::scoped_lock const lock(_content_mutex);
    NodeId const           id = _node_list.append(std::move(node));
    note(Change::NodeAppended);
    note_node_edit();
    return id;
}

bool Graph::sync_destination_inputs() {
    // Each graph syncs its own nodes; for_each_descendant already reaches every depth.
    auto const sync_own = [](Graph &graph) {
        bool changed = false;
        for (auto &node : graph._node_list.nodes()) {
            auto const before = node.inputs;
            sync_destination_input(node);
            changed = changed || node.inputs != before;
        }
        if (changed) {
            graph.note_node_edit();
        }
        return changed;
    };
    bool changed = sync_own(*this);
    for_each_descendant(std::function<void(Graph &)>{[&](Graph &sub) { changed = sync_own(sub) || changed; }});
    return changed;
}

void Graph::note_node_edit() noexcept {
    note(Change::NodeEdited);
}

size_t Graph::erase_nodes(std::vector<bool> const &remove) {
    std::scoped_lock const lock(_content_mutex);
    std::vector<Node>      filtered;
    filtered.reserve(_node_list.nodes().size());
    size_t removed = 0;
    for (size_t i = 0; i < _node_list.nodes().size(); ++i) {
        if (i < remove.size() && remove[i]) {
            ++removed;
            continue;
        }
        filtered.push_back(std::move(_node_list.nodes()[i]));
    }
    _node_list.nodes() = std::move(filtered);
    if (removed != 0) {
        // Erasing keeps the survivors' relative order, so a sorted graph stays sorted; what the
        // positions keyed is stale all the same.
        note_node_edit();
        note(Change::NodeSetChanged);
    }
    return removed;
}

void Graph::insert_node_groups(std::vector<std::pair<std::size_t, std::vector<Node>>> groups) {
    std::scoped_lock const lock(_content_mutex);
    // Splice in descending position order so an earlier insertion doesn't shift
    // the indices of later ones (positions are given in the original numbering).
    //
    // Two groups can legitimately share a position: when a caller replaces a run of
    // adjacent nodes, every position between them is erased and they collapse onto
    // the same index. Ties must then splice the LATER group first, so the earlier
    // one lands in front of it. Without the tiebreak the groups come out reversed,
    // which for a producer followed by its consumer means the consumer runs first
    // and reads unwritten storage.
    std::vector<std::size_t> order(groups.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&groups](std::size_t a, std::size_t b) {
        if (groups[a].first != groups[b].first) {
            return groups[a].first > groups[b].first;
        }
        return a > b;
    });
    for (auto idx : order) {
        auto &[at, nodes] = groups[idx];
        if (nodes.empty()) {
            continue;
        }
        for (auto &node : nodes) {
            sync_destination_input(node);
        }
        note(Change::NodeSetChanged);
        _node_list.nodes().insert(_node_list.nodes().begin() + static_cast<std::ptrdiff_t>(at), std::make_move_iterator(nodes.begin()),
                                  std::make_move_iterator(nodes.end()));
    }
    mark_sorted();
}

size_t Graph::replace_nodes(std::vector<bool> const &remove, std::vector<std::pair<std::size_t, std::vector<Node>>> inserts) {
    // Program order first, while the positions still say it. Two groups that start at different
    // places can land on one position once the nodes between them are erased, and a tie keeps the
    // order of this vector; a caller that built it in any other order (a hash-map walk of groups)
    // then got two writers of one output spliced in the wrong order.
    std::ranges::stable_sort(inserts, {}, &std::pair<std::size_t, std::vector<Node>>::first);

    size_t const removed = erase_nodes(remove);

    // The positions in `inserts` are in the PRE-ERASE numbering, so each one has
    // to come down by the number of nodes erased below it. A prefix-sum table
    // rather than a per-position count, because a pass can record one group per
    // subsumed node and the quadratic version shows up on long chains.
    std::vector<size_t> erased_below(remove.size() + 1, 0);
    for (size_t i = 0; i < remove.size(); ++i) {
        erased_below[i + 1] = erased_below[i] + (remove[i] ? 1 : 0);
    }
    for (auto &[position, group] : inserts) {
        position -= erased_below[std::min(position, remove.size())];
    }

    insert_node_groups(std::move(inserts));
    return removed;
}

TensorId Graph::register_tensor(TensorHandle handle) {
    std::scoped_lock const lock(_content_mutex);
    // A tensor another scope declared arrives here as a fresh, default handle
    // (make_handle knows nothing about workspaces), so the scope tables the
    // declaring Workspace/Pipeline published are what recover its ownership.
    // An intermediate is graph-owned by construction and is never looked up.
    if (!handle.is_intermediate && !_registry.scope_maps().empty()) {
        handle.ownership = scope_for_ptr(handle.lookup_ptr());
    }
    TensorId const id = _registry.insert(std::move(handle)).id;
    // Deliberately not linked here: containment is resolved in one amortized
    // pass (see link_alias_storage), because doing it per registration is
    // O(n) each and quadratic overall. A DLPNO-MP2 capture registers ~13k
    // tensors and paid 0.3s for it.
    note(Change::AliasLinksStale);
    return id;
}

TensorId Graph::find_or_register_tensor_ptr(TensorHandle const &handle) {
    if (handle.tensor_ptr != nullptr) {
        if (TensorId const id = find_tensor_id_by_ptr(handle.tensor_ptr); id != 0) {
            return id;
        }
    }
    return register_tensor(handle);
}

void Graph::note(Change change) noexcept {
    switch (change) {
    case Change::NodeAppended:
        _node_list.invalidate_order();
        _node_list.bump_structure_version();
        break;
    case Change::NodeSetChanged:
        _node_list.bump_structure_version();
        break;
    case Change::NodeEdited:
        _replay.mark_unexecuted();
        _replay.invalidate_profile_strings();
        _node_list.invalidate_deps();
        _registry.set_slots_validated(false);
        _node_list.bump_analysis_version();
        break;
    case Change::BufferIdentityChanged:
        // The hazard edges and every per-buffer analysis (usage() is keyed on the version) are
        // derived from which buffer each tensor resolves to.
        _node_list.invalidate_deps();
        _node_list.bump_analysis_version();
        break;
    case Change::AliasLinksStale:
        _registry.set_aliases_linked(false);
        break;
    case Change::AliasesRelinked:
        _node_list.bump_analysis_version();
        break;
    case Change::SlotsChanged:
        _registry.set_slots_validated(false);
        break;
    case Change::TensorRebound:
        _replay.invalidate_profile_strings();
        _registry.set_slots_validated(false);
        _node_list.bump_analysis_version();
        // The graph now reads a tensor the first replay never checked: one that may already be
        // destroyed, or bound with no storage. The next execute() validates again, as after a pass.
        _replay.mark_unexecuted();
        break;
    case Change::HandleChanged:
        _registry.bump_handle_version();
        break;
    case Change::NodesReordered:
        _node_list.bump_analysis_version();
        break;
    case Change::TimingsRecorded:
        _replay.invalidate_timing_report();
        break;
    case Change::PassesApplied:
        _replay.mark_unexecuted();
        break;
    }
}

TensorHandle &Graph::mutable_tensor(TensorId id) {
    TensorHandle *handle = _registry.find(id);
    if (handle == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': no tensor with id {}", _name, id);
    }
    return *handle;
}

TensorHandle *Graph::find_mutable_tensor(TensorId id) noexcept {
    return _registry.find(id);
}

TensorHandle const *Graph::find_tensor(TensorId id) const noexcept {
    return _registry.find(id);
}

TensorHandle const &Graph::tensor(TensorId id) const {
    TensorHandle const *handle = _registry.find(id);
    if (handle == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': no tensor with id {}", _name, id);
    }
    return *handle;
}

SpaceRegistry &Graph::space_registry() const noexcept {
    return _spaces.registry();
}

void Graph::set_space_registry(SpaceRegistry &registry) noexcept {
    _spaces.set_registry(registry);
}

void Graph::note_structural_pass(std::string pass_name) {
    _optimization.note_structural_pass(std::move(pass_name));
}

void Graph::note_machine_dependent_pass(std::string pass_name) {
    _optimization.note_machine_dependent_pass(std::move(pass_name));
}

void Graph::annotate_tag(TensorId id, ProvenanceTag tag) {
    auto &handle = mutable_tensor(id);

    // Sorted on the way in, so two tags built by setting the same keys in a different order
    // compare equal and a saved graph's bytes do not depend on the order a caller happened to
    // use. Stable, so a caller who set one key twice keeps the LAST value rather than an
    // arbitrary one; the duplicate is then removed, since a tag carrying two values for one key
    // has no meaning and every reader would have to pick.
    std::ranges::stable_sort(tag.attributes, [](auto const &lhs, auto const &rhs) { return lhs.first < rhs.first; });
    auto const duplicates = std::ranges::unique(tag.attributes, [](auto const &lhs, auto const &rhs) { return lhs.first == rhs.first; });
    tag.attributes.erase(duplicates.begin(), duplicates.end());

    handle.tag = std::move(tag);
    note(Change::HandleChanged);
}

ProvenanceTag const &Graph::tensor_tag(TensorId id) const {
    return tensor(id).tag;
}

void Graph::annotate_backing(TensorId id, TensorBacking backing) {
    attach_backing(mutable_tensor(id), std::move(backing));
}

void Graph::attach_backing(TensorHandle &handle, TensorBacking backing) {
    auto const refuse = [&](std::string const &why) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph '{}': backing tensor '{}' with {}: {}", _name, handle.name,
                                backing.describe(), why);
    };
    if (handle.backing || handle.tiled_backing) {
        refuse(fmt::format("the tensor is already backed by {}", (handle.backing ? handle.backing : handle.tiled_backing)->describe()));
    }
    // A write backing of a tiled tensor would have to describe which tiles the graph leaves, which
    // is known only after planning; a graph's tiled results are written with TensorFile meanwhile.
    if (handle.is_tiled && backing.write && !backing.update) {
        refuse("a tiled tensor takes a read or an update backing; write a tiled result with TensorFile::write");
    }
    bool const tiled_storage = !backing.tile_sizes.empty();
    if (tiled_storage != handle.is_tiled) {
        refuse(tiled_storage ? "the storage holds a tiled tensor, and this tensor is dense"
                             : "the storage holds a dense tensor, and this tensor is tiled");
    }
    if (tiled_storage ? !backing.tile || !backing.stored_tiles : backing.write ? !backing.prepare : !backing.read_slab) {
        refuse(tiled_storage   ? "the tiled backing gives no backing for its tiles"
               : backing.write ? "the write backing has no prepare step"
                               : "the backing has no reader");
    }
    // Not scratch: the memory passes may hand an intermediate's buffer to another tensor after its
    // last use, which would put a writer on storage the graph reads, and would let a tensor whose
    // storage is the graph's result be freed before it is stored.
    if (handle.is_intermediate) {
        refuse("a backed tensor is read from or kept in storage, and this one is declared as an intermediate; declare it with "
               "intermediate=false");
    }
    if (handle.is_tiled) {
        attach_tiled_backing(handle, std::move(backing), refuse);
        return;
    }
    // The reader fills one dense buffer, so the tensor has to be one.
    if (handle.is_tensor_view || handle.raw_scalar || handle.is_distributed) {
        refuse("only an owning tensor, dense or tiled, can be backed; a view, a distributed tensor or a bare scalar cannot");
    }
    // The point of a backing is that the caller never holds the tensor, and an allocated one is
    // already held: filling it from storage would overwrite whatever the caller put there. A
    // tensor with no elements counts as allocated from the moment it is declared, and holds
    // nothing a fill could overwrite, so it is accepted.
    bool const materialized = handle.materialized_now().value_or(handle.alloc_state != AllocState::Deferred);
    bool const empty        = std::ranges::find(handle.dims, std::size_t{0}) != handle.dims.end();
    if (materialized && !empty) {
        refuse("the tensor is already allocated; declare it on the graph (declare_tensor) so it stays deferred");
    }
    // A read backing fills the tensor, so nothing else may. A write backing's tensor is the graph's
    // to produce, and one that starts at zero is what a sum of terms adds into. An update backing
    // starts it from what the storage holds.
    bool const zero_for_writes = backing.write && !backing.update && handle.init_kind == InitKind::Zero;
    if (handle.init_kind != InitKind::None && !zero_for_writes) {
        refuse(fmt::format("the tensor is already initialized by '{}' after allocation, and a {} fills it instead",
                           init_kind_name(handle.init_kind), backing.write ? "write backing other than from zero" : "backing"));
    }
    // A write backing describes storage that may not exist yet, so the tensor completes it: the
    // storage is made to hold a tensor of this shape, reusing what is there when it already does.
    if (backing.write) {
        TensorBacking prepared = backing.prepare(handle.dims, handle.dtype);
        if (!prepared.write || !prepared.write_slab || !prepared.read_slab) {
            refuse("preparing the write backing gave no writer and reader");
        }
        if (prepared.update && !prepared.publish) {
            refuse("preparing the update backing gave no way to publish what the graph writes");
        }
        backing = std::move(prepared);
    }
    if (handle.dims != backing.dims) {
        refuse(fmt::format("the tensor is [{}] and the storage holds [{}]", fmt::join(handle.dims, ","), fmt::join(backing.dims, ",")));
    }
    if (handle.dtype != backing.dtype) {
        refuse(
            fmt::format("the tensor holds {} and the storage holds {}", scalar_type_name(handle.dtype), scalar_type_name(backing.dtype)));
    }

    // A read backing fills the tensor whole wherever a reader needs it whole. A write backing's
    // tensor is produced by the graph, so whether it is ever filled from storage is decided by
    // Materialization from how it is produced.
    if (!backing.write) {
        handle.init_kind = InitKind::FromDisk;
    }
    // Counted from here on, by the reads and writes of every pass that moves it (last_run).
    backing.counters          = std::make_shared<BackingCounters>();
    backing.counters->context = _replay.run_context();
    backing.counters->tensor  = handle.name;
    handle.backing            = std::make_shared<TensorBacking const>(std::move(backing));
    // A backing can arrive after its tensor was registered, which moves no other counter.
    note(Change::HandleChanged);
}

void Graph::attach_tiled_backing(TensorHandle &handle, TensorBacking backing, std::function<void(std::string const &)> const &refuse) {
    if (handle.dims != backing.dims) {
        refuse(fmt::format("the tensor is [{}] and the storage holds [{}]", fmt::join(handle.dims, ","), fmt::join(backing.dims, ",")));
    }
    if (handle.dtype != backing.dtype) {
        refuse(
            fmt::format("the tensor holds {} and the storage holds {}", scalar_type_name(handle.dtype), scalar_type_name(backing.dtype)));
    }
    if (handle.init_kind != InitKind::None) {
        refuse(fmt::format("the tensor is already initialized by '{}' after allocation, and a backing fills it instead",
                           init_kind_name(handle.init_kind)));
    }
    auto const stored = backing.stored_tiles();
    detail::dispatch_scalar_type(handle.dtype, [&]<typename T>(T /*tag*/) {
        auto *tensor = static_cast<TiledRuntimeTensor<T> *>(handle.live_ptr());
        if (tensor == nullptr) {
            refuse("the tensor no longer exists");
            return;
        }
        if (tensor->tile_sizes() != backing.tile_sizes) {
            std::vector<std::string> ours;
            std::vector<std::string> theirs;
            for (auto const &axis : tensor->tile_sizes()) {
                ours.push_back(fmt::format("[{}]", fmt::join(axis, ",")));
            }
            for (auto const &axis : backing.tile_sizes) {
                theirs.push_back(fmt::format("[{}]", fmt::join(axis, ",")));
            }
            refuse(fmt::format("the tensor's tiles are {} and the storage's are {}", fmt::join(ours, " x "), fmt::join(theirs, " x ")));
        }
        // As for a dense tensor: the caller never holds a backed one, so a tile already holding
        // elements would be overwritten by the storage's.
        for (auto const &[coords, tile] : tensor->tiles()) {
            if (tile.is_materialized() && tile.size() != 0) {
                refuse(fmt::format("its tile [{}] is already allocated; a backed tiled tensor's tiles are made from the storage's",
                                   fmt::join(coords, ",")));
            }
        }
        // The tensor holds exactly the storage's tiles, each deferred until a node reads it.
        tensor->tiles().clear();
        for (auto const &coords : stored) {
            (void)tensor->tile(coords);
        }
    });
    // Its tiles are deferred now, whatever the handle recorded when the tensor held none.
    handle.alloc_state   = AllocState::Deferred;
    handle.data_ptr      = nullptr;
    handle.tiled_backing = std::make_shared<TensorBacking const>(std::move(backing));
    note(Change::HandleChanged);
}

std::optional<TensorBacking> Graph::tensor_backing(TensorId id) const {
    auto const &handle = tensor(id);
    auto const &held   = handle.backing ? handle.backing : handle.tiled_backing;
    return held ? std::optional<TensorBacking>{*held} : std::nullopt;
}

void Graph::annotate_spaces(TensorId id, std::vector<SpaceId> spaces) {
    auto &handle = mutable_tensor(id);

    if (!spaces.empty() && spaces.size() != handle.rank) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph '{}': annotate_spaces tensor '{}': got {} spaces for a rank-{} tensor", _name,
                                handle.name, spaces.size(), handle.rank);
    }

    // Ids are validated against the registry the graph reads them back through, because a
    // SpaceId is meaningless against any other registry and an id that silently fails to
    // resolve later would surface as a missing annotation rather than as this mistake.
    SpaceRegistry const &registry = space_registry();
    std::size_t const    known    = registry.size();
    for (std::size_t axis = 0; axis < spaces.size(); ++axis) {
        SpaceId const space = spaces[axis];
        if (!space.valid() || space.value() >= known) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "Graph '{}': annotate_spaces tensor '{}': axis {} names a space that does not resolve in this "
                                    "graph's registry",
                                    _name, handle.name, axis);
        }
    }

    // A symbol tied to two different spaces is a contradiction, and it is reachable from
    // this side too: annotate the dims first, the spaces second. Checked against a copy of
    // the finished state so a throw leaves the handle exactly as it was.
    {
        TensorHandle probe;
        probe.name        = handle.name;
        probe.dim_symbols = handle.dim_symbols;
        probe.spaces      = spaces;
        record_symbol_space_ties(probe);
    }

    // A declaration is authoritative, so it also clears the inferred flag: whatever capture or the
    // propagation pass guessed for these axes, the user has now said what they are, and nothing
    // downstream may overwrite that.
    handle.spaces          = std::move(spaces);
    handle.spaces_inferred = false;
    note(Change::HandleChanged);

    // A declaration over a tensor with concrete dims also says how big those spaces are on
    // this problem, which is what lets a later tensor be shaped in spaces instead of numbers.
    learn_space_extents(handle);
}

void Graph::annotate_space_axis(TensorId id, std::size_t axis, SpaceId space) {
    auto &handle = mutable_tensor(id);

    if (axis >= handle.rank) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph '{}': annotate_space_axis tensor '{}': axis {} is past its rank of {}", _name,
                                handle.name, axis, handle.rank);
    }
    if (!space.valid() || space.value() >= space_registry().size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "Graph '{}': annotate_space_axis tensor '{}': axis {} names a space that does not resolve in this "
                                "graph's registry",
                                _name, handle.name, axis);
    }

    if (handle.spaces.size() != handle.rank) {
        // Axes nobody has spoken for stay default-constructed, which is what "this axis has no
        // space" looks like everywhere that reads the annotation per axis.
        handle.spaces.resize(handle.rank);
    }
    handle.spaces[axis]    = space;
    handle.spaces_inferred = false;
    note(Change::HandleChanged);

    {
        TensorHandle probe;
        probe.name        = handle.name;
        probe.dim_symbols = handle.dim_symbols;
        probe.spaces      = handle.spaces;
        record_symbol_space_ties(probe);
    }

    learn_space_extents(handle);
}

std::vector<SpaceId> const &Graph::tensor_spaces(TensorId id) const {
    return tensor(id).spaces;
}

void Graph::for_each_subgraph(std::function<void(Graph &)> const &visitor, bool include_setup) {
    for (auto &node : _node_list.nodes()) {
        for_each_child_graph(node, visitor, include_setup);
    }
}

void Graph::for_each_child(std::size_t index, std::function<void(Graph &)> const &visitor, bool include_setup) {
    if (index >= _node_list.nodes().size()) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': bodies of node {}, but the graph holds {}", _name, index,
                                _node_list.nodes().size());
    }
    // A body is owned through a pointer in the descriptor, so its address survives the node
    // vector moving; the descriptor's does not.
    std::vector<Graph *> bodies;
    for_each_child_graph(_node_list.nodes()[index], [&bodies](Graph &body) { bodies.push_back(&body); }, include_setup);
    for (Graph *body : bodies) {
        visitor(*body);
    }
}

void Graph::for_each_subgraph(std::function<void(Graph const &)> const &visitor) const {
    for (auto const &node : _node_list.nodes()) {
        for_each_child_graph(node, visitor);
    }
}

void Graph::for_each_descendant(std::function<void(Graph &)> const &visitor) {
    for_each_subgraph([&visitor](Graph &sub) {
        visitor(sub);
        sub.for_each_descendant(visitor);
    });
}

void Graph::for_each_descendant(std::function<void(Graph const &)> const &visitor) const {
    for_each_subgraph([&visitor](Graph const &sub) {
        visitor(sub);
        sub.for_each_descendant(visitor);
    });
}

void Graph::refresh_declared_symmetry() {
    auto const refresh = [](Graph &graph) {
        for (auto &[tid, handle] : graph._registry.handles()) {
            if (handle.ops->declared_symmetry == nullptr) {
                continue;
            }
            if (auto declared = handle.ops->declared_symmetry(handle.live_ptr());
                declared != nullptr && (handle.symmetry_hint == nullptr || !(*handle.symmetry_hint == *declared))) {
                handle.symmetry_hint = std::move(declared);
                graph.note(Change::HandleChanged);
            }
        }
    };
    refresh(*this);
    for_each_descendant(refresh);
}

EINSUMS_NAMESPACE_END(compute_graph)

EINSUMS_NAMESPACE_BEGIN(compute_graph)

SpaceTiling tiles(std::vector<int> sizes) {
    SpaceTiling axis{SpaceId{}};
    axis.tile_sizes = std::move(sizes);
    return axis;
}

TensorId Graph::find_tensor_id_by_ptr(void const *ptr) const noexcept {
    TensorId const id = _registry.indexed(ptr);
    if (id == 0) {
        return 0;
    }
    // An entry filed under a caller's address is a lookup key for that caller's object while it
    // lives. Once its token has expired the address is free, and whatever lives there now is a
    // different tensor: a loop body's buffer allocated on it would otherwise resolve to the dead
    // operand's id in the enclosing graph, and every pass mapping it outward would rewire it.
    if (TensorHandle const *handle = find_tensor(id); handle != nullptr && handle->caller_ptr == ptr && handle->tensor_ptr != ptr &&
                                                      !detail::untracked(handle->caller_token) && handle->caller_token.expired()) {
        return 0;
    }
    return id;
}

TensorId Graph::live_tensor_id_by_ptr(void const *ptr, std::weak_ptr<void> const &token) const noexcept {
    TensorId const id = find_tensor_id_by_ptr(ptr);
    if (id == 0) {
        return 0;
    }
    TensorHandle const *handle = find_tensor(id);
    if (handle == nullptr) {
        return 0;
    }
    // The handle's stand-in lives as long as the handle, so its address cannot name anything else.
    if (handle->owner != nullptr && handle->owner.get() == ptr) {
        return id;
    }
    if (!detail::same_tensor(handle->caller_token, token)) {
        return 0;
    }
    return id;
}

void *Graph::live_tensor_ptr(TensorId id) const noexcept {
    // A redirected id's slot reads the survivor's storage, and so must anything that reaches the
    // tensor by id: the id's own object is the merged-away duplicate nothing writes any more.
    // Bounded by the redirect count, since redirect_slot keeps every entry pointing at a terminal.
    for (std::size_t hops = 0; hops < _registry.redirects().size(); ++hops) {
        auto const next = _registry.redirects().find(id);
        if (next == _registry.redirects().end()) {
            break;
        }
        id = next->second;
    }
    auto const *handle = find_tensor(id);
    if (handle == nullptr) {
        return nullptr;
    }
    return handle->live_ptr();
}

void Graph::record_node_timings(std::vector<NodeTimingSample> &&samples) {
    std::scoped_lock const lock(_content_mutex);
    _replay.record_timings(std::move(samples));
    note(Change::TimingsRecorded);
}

std::vector<std::pair<std::string, std::shared_ptr<std::vector<std::uint8_t>>>> const &Graph::named_gate_flags() const noexcept {
    return _param_store.named_gate_flags();
}

TensorId Graph::resolve_alias(TensorId id) const {
    for (size_t hops = 0; hops <= _registry.handles().size(); ++hops) {
        auto const *handle = find_tensor(id);
        if (handle == nullptr || handle->aliases == 0) {
            return id;
        }
        id = handle->aliases;
    }
    EINSUMS_THROW_EXCEPTION(std::runtime_error,
                            "Graph '{}': alias chain from tensor {} exceeds the tensor count ({}), which means a "
                            "cycle in the alias links; the hazard scan cannot order accesses to it",
                            _name, id, _registry.handles().size());
}

TensorId Graph::buffer_of(TensorId id) const {
    // Each redirect names a terminal id (redirect_slot collapses chains), and a terminal may
    // itself be a view, so the two relations alternate at most once per redirect.
    for (size_t hops = 0; hops <= _registry.redirects().size(); ++hops) {
        TensorId const root     = resolve_alias(id);
        auto const     redirect = _registry.redirects().find(root);
        if (redirect == _registry.redirects().end()) {
            return root;
        }
        id = redirect->second;
    }
    EINSUMS_THROW_EXCEPTION(std::runtime_error,
                            "Graph '{}': the slot redirects and alias links from tensor {} form a cycle, so no tensor owns its storage",
                            _name, id);
}

void Graph::mark_sorted() {
    // The caller vouches for the node ORDER, but node positions, labels, descriptors and slot
    // pointers may all have changed.
    _node_list.vouch_order();
    assign_node_ids();
    note_node_edit();
}

void Graph::assign_node_ids() {
    _node_list.assign_ids();
}

double Graph::accuracy_budget_value() const noexcept {
    auto const &budget = _optimization.budget();
    return budget.has_value() ? budget->second : -1.0;
}

unsigned Graph::planned_thread_count() const {
    return _thread_plan.planned_threads();
}

bool Graph::thread_replan_armed() const {
    return _thread_plan.trial_open();
}

void Graph::set_thread_width(NodeId id, unsigned width) {
    if (width > std::numeric_limits<std::uint16_t>::max()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph '{}': a thread width of {} does not fit a node", _name, width);
    }
    std::scoped_lock const lock(_content_mutex);
    auto const             it = std::ranges::find_if(_node_list.nodes(), [id](Node const &node) { return node.id == id; });
    if (it == _node_list.nodes().end()) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': no node with id {} to give a thread width", _name, id);
    }
    it->thread_width = static_cast<std::uint16_t>(width);
    // A width set by hand is a decision, and a trial still open would re-plan over it or put
    // the cold widths back at the next replay.
    _thread_plan.settle();
}

void Graph::free_tensor(TensorId id, std::string name, size_t size_bytes) {
    AllocDescriptor desc;
    desc.tensor_id   = id;
    desc.size_bytes  = size_bytes;
    desc.tensor_name = std::move(name);

    Node node;

    node.kind    = OpKind::Free;
    node.label   = fmt::format("free({})", desc.tensor_name);
    node.execute = []() {}; // No-op: graph still owns the memory
    node.inputs  = {id};
    node.op_data = std::move(desc);

    add_node(std::move(node));
}

TensorSlot *Graph::find_slot(TensorId id) {
    return _registry.find_slot(id);
}

void Graph::redirect_slot(TensorId from, TensorId to) {
    // Collapse chains so every recorded redirect points at a terminal id.
    for (auto it = _registry.redirects().find(to); it != _registry.redirects().end(); it = _registry.redirects().find(to)) {
        to = it->second;
    }
    if (from == to) {
        return;
    }
    if (TensorHandle const *fh = find_tensor(from), *th = find_tensor(to);
        fh != nullptr && th != nullptr && fh->dtype != packed_gemm::ScalarType::Unknown && th->dtype != packed_gemm::ScalarType::Unknown &&
        fh->dtype != th->dtype) {
        EINSUMS_THROW_EXCEPTION(
            std::logic_error, "Graph '{}': cannot redirect tensor {} to tensor {}, which holds a different element type", _name, from, to);
    }
    TensorSlot const *to_slot   = find_slot(to);
    TensorSlot       *from_slot = find_slot(from);
    if (to_slot == nullptr || from_slot == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::logic_error,
                                "Graph '{}': cannot redirect tensor {} to tensor {}: {} has no slot, so the readers of {} would keep "
                                "reading a buffer nothing writes. A pass must check has_slot and decline",
                                _name, from, to, from_slot == nullptr ? from : to, from);
    }
    // The geometry accessor travels with the pointer. @p from's own
    // accessor was baked for @p from's static type, and the object behind
    // the redirect is @p to's, so keeping the old one would decode a
    // different type's layout.
    from_slot->ptr              = to_slot->ptr;
    from_slot->impl_of          = to_slot->impl_of;
    from_slot->resync_of        = to_slot->resync_of;
    _registry.redirects()[from] = to;
    note(Change::SlotsChanged);
    // Buffer-keyed analyses (UsageAnalysis, the hazard scan) keyed @p from on its own id.
    note(Change::BufferIdentityChanged);
    // Anything already redirected to `from` now follows the same terminal.
    for (auto &[f, t] : _registry.redirects()) {
        if (t == from) {
            t = to;
            if (auto *fs = find_slot(f)) {
                fs->ptr       = to_slot->ptr;
                fs->impl_of   = to_slot->impl_of;
                fs->resync_of = to_slot->resync_of;
            }
        }
    }
}

void Graph::bind_commit() {
    // The slots are taken off the graph BEFORE the transaction runs, which is what
    // clears the pending list whatever happens: a refused transaction must not leak
    // into the next one.
    run_bind(_binding.take_pending());
}

void Graph::rederive_intermediate_extents() {
    rederive_owned_extents();
    validate_node_extents();
}

void Graph::resize_intermediate(TensorId id, std::vector<std::size_t> const &dims, std::string_view producer) {
    resize_derived_extent(id, dims, producer);
}

void Graph::clear_bindings() noexcept {
    _binding.clear();
}

bool detail::BindingSession::BoundSpan::overlaps(BoundSpan const &other) const noexcept {
    return lo != nullptr && other.lo != nullptr && lo < other.hi && other.lo < hi;
}

std::size_t detail::BindingSession::BoundSpan::overlap_bytes(BoundSpan const &other) const noexcept {
    if (!overlaps(other)) {
        return 0;
    }
    return static_cast<std::size_t>(std::min(hi, other.hi) - std::max(lo, other.lo));
}

void Graph::add_alloc_node(TensorId id, std::string const &name, size_t size_bytes) {
    AllocDescriptor desc;
    desc.tensor_id   = id;
    desc.size_bytes  = size_bytes;
    desc.tensor_name = name;

    Node node;

    node.kind    = OpKind::Alloc;
    node.label   = fmt::format("alloc({})", name);
    node.execute = []() {};
    node.outputs = {id};
    node.op_data = std::move(desc);

    add_node(std::move(node));
}

void Graph::run_bind(std::vector<PendingBind> const &pending) {
    InterfaceManifest const contract = manifest();

    DimSolution solution;
    for (auto const &slot : pending) {
        slot.collect(*this, contract, solution);
    }
    prepare_bind_solution(solution);
    for (auto const &slot : pending) {
        slot.apply(*this, contract, solution);
    }
    finish_bind_solution(solution);
}

EINSUMS_NAMESPACE_END(compute_graph)

EINSUMS_NAMESPACE_BEGIN(compute_graph)
namespace detail {

std::vector<std::pair<std::string, SpaceId>> einsum_letter_spaces(Graph const &graph, TensorId a_id, TensorId b_id, TensorId c_id,
                                                                  std::vector<std::string> const &a_indices,
                                                                  std::vector<std::string> const &b_indices,
                                                                  std::vector<std::string> const &c_indices, std::string_view context) {
    TensorHandle const *a = graph.find_tensor(a_id);
    TensorHandle const *b = graph.find_tensor(b_id);
    TensorHandle const *c = graph.find_tensor(c_id);

    std::array<LetterSpaceOperand, 3> const operands{
        LetterSpaceOperand{.label = "A", .indices = &a_indices, .spaces = a != nullptr ? &a->spaces : nullptr},
        LetterSpaceOperand{.label = "B", .indices = &b_indices, .spaces = b != nullptr ? &b->spaces : nullptr},
        LetterSpaceOperand{.label = "C", .indices = &c_indices, .spaces = c != nullptr ? &c->spaces : nullptr},
    };
    return build_letter_spaces(std::span<LetterSpaceOperand const>{operands}, &graph.space_registry(), context);
}

std::vector<std::pair<std::string, SpaceId>> bind_einsum_spaces(Graph &graph, TensorId a_id, TensorId b_id, TensorId c_id,
                                                                std::vector<std::string> const &a_indices,
                                                                std::vector<std::string> const &b_indices,
                                                                std::vector<std::string> const &c_indices, std::string_view context) {
    auto letters = einsum_letter_spaces(graph, a_id, b_id, c_id, a_indices, b_indices, c_indices, context);

    // Only the first inference at capture: a later one belongs to SpacePropagation, which may refine it.
    if (auto const *output = graph.find_tensor(c_id); output != nullptr && output->spaces.empty()) {
        graph.infer_spaces(c_id, spaces_from_letters(c_indices, letters));
    }

    return letters;
}

std::vector<std::pair<std::string, SpaceId>> current_letter_spaces(Graph const &graph, Node const &node) {
    auto const *desc = node.op_data.get_if<EinsumDescriptor>();
    if (desc == nullptr) {
        return {};
    }
    std::vector<std::pair<std::string, SpaceId>> letters = desc->letter_spaces;
    if (node.inputs.size() < 2 || node.outputs.empty()) {
        return letters;
    }
    auto const                                   lists = einsum_index_lists(*desc);
    std::vector<std::pair<std::string, SpaceId>> current;
    try {
        current = einsum_letter_spaces(graph, node.inputs[0], node.inputs[1], node.outputs[0], lists.a, lists.b, lists.c, node.label);
    } catch (std::invalid_argument const &) {
        // Operands whose annotations now disagree about a letter: a node built from them would be
        // refused, and the one captured keeps what capture saw.
        return letters;
    }
    for (auto const &[letter, space] : current) {
        if (!space.valid()) {
            continue; // No operand annotates the axis; what capture saw stands.
        }
        auto const hit = std::ranges::find_if(letters, [&](auto const &entry) { return entry.first == letter; });
        if (hit == letters.end()) {
            letters.emplace_back(letter, space);
        } else {
            hit->second = space;
        }
    }
    return letters;
}

} // namespace detail
EINSUMS_NAMESPACE_END(compute_graph)

EINSUMS_NAMESPACE_BEGIN(compute_graph)

#define EINSUMS_INSTANTIATE_GRAPH_TENSOR_MEMBERS(...) EINSUMS_GRAPH_TENSOR_MEMBERS(template EINSUMS_EXPORT, __VA_ARGS__)
EINSUMS_CG_COMMON_TENSOR_TYPES(EINSUMS_INSTANTIATE_GRAPH_TENSOR_MEMBERS)
#undef EINSUMS_INSTANTIATE_GRAPH_TENSOR_MEMBERS

EINSUMS_NAMESPACE_END(compute_graph)

EINSUMS_NAMESPACE_BEGIN(compute_graph)

#define EINSUMS_INSTANTIATE_GRAPH_ELEMENT_MEMBERS(T) EINSUMS_GRAPH_ELEMENT_MEMBERS(template EINSUMS_EXPORT, T)
EINSUMS_CG_ELEMENT_TYPES(EINSUMS_INSTANTIATE_GRAPH_ELEMENT_MEMBERS)
#undef EINSUMS_INSTANTIATE_GRAPH_ELEMENT_MEMBERS

EINSUMS_NAMESPACE_END(compute_graph)
