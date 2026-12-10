//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file Operations.cpp
/// @brief Making nodes and the closures that run them, and checking the operands.
///
/// The factories a pass calls when it rewrites a graph: create one tensor,
/// build one node, or build the `std::function` a node executes. They are here
/// rather than in `Execute.cpp` because they run at CAPTURE and rewrite time,
/// not at replay, and what they mostly do is type erasure, turning a dtype and a
/// rank into a concrete call.
///
/// @ref Graph::validate_tensors and @ref Graph::validate_shapes_at_capture end
/// the file because they answer the same question from the other side: given the
/// nodes these factories made, do the operands agree.

#include <Einsums/CXX23/Expected.hpp>
#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/Detail/MixedPrecision.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/Error.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Optimizer.hpp> // For OptimizerPass and PassManager
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/ComputeGraph/SpaceRegistryAccess.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Profile/Profile.hpp>
#include <Einsums/Tensor/Tensor.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <ostream>
#include <queue>
#include <ranges>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

void Graph::update_prefactors(NodeId node_id, PrefactorScalar c_pf, PrefactorScalar ab_pf) {
    auto const it = std::ranges::find(_node_list.nodes(), node_id, &Node::id);
    if (it == _node_list.nodes().end()) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': no node with id {}", _name, node_id);
    }
    if (!it->op_data.holds<EinsumDescriptor>()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "Graph '{}': node {} ({}) is not an einsum; update_prefactors only applies to einsum nodes", _name, node_id,
                                it->kind);
    }
    // An edit, so the commit builds the executor from the new prefactors and lists C as an input
    // exactly when the new C prefactor reads it.
    edit(static_cast<std::size_t>(it - _node_list.nodes().begin()), [&](NodeEdit &e) {
        auto *desc         = e->op_data.get_if<EinsumDescriptor>();
        desc->c_prefactor  = c_pf;
        desc->ab_prefactor = ab_pf;
    });
}

expected<std::pair<TensorId, void *>, GraphError> Graph::create_tensor_dynamic(std::string name, packed_gemm::ScalarType dtype,
                                                                               std::vector<size_t> const &dims) {
    if (dims.empty()) {
        return unexpected(GraphError::type_error("create_tensor_dynamic: dims must not be empty"));
    }

    // Typed-tensor create-by-rank dispatch. Caps at rank 8 because the
    // typed Tensor<T, K> family requires a compile-time switch case per
    // rank; passes that consume the void* result static_cast it back to
    // Tensor<T, K> (e.g. DistributiveFactoring's slot-redirect trick),
    // so we can't transparently substitute RuntimeTensor here. Callers
    // that need higher ranks or want a single runtime-rank surface should
    // use Graph::create_runtime_tensor / create_zero_runtime_tensor
    // directly.
    auto make = [&]<typename T>(T /*tag*/) -> expected<std::pair<TensorId, void *>, GraphError> {
        // One arm per rank, each spelling create_zero_tensor<T, Rank>(name, dims[0], ..., dims[Rank-1]).
        auto const make_rank = [&]<std::size_t... Axis>(std::index_sequence<Axis...>) -> std::pair<TensorId, void *> {
            auto &t = create_zero_tensor<T, sizeof...(Axis)>(std::move(name), dims[Axis]...);
            return {find_tensor_id_by_ptr(&t), static_cast<void *>(&t)};
        };
        switch (dims.size()) {
        case 1:
            return make_rank(std::make_index_sequence<1>{});
        case 2:
            return make_rank(std::make_index_sequence<2>{});
        case 3:
            return make_rank(std::make_index_sequence<3>{});
        case 4:
            return make_rank(std::make_index_sequence<4>{});
        case 5:
            return make_rank(std::make_index_sequence<5>{});
        case 6:
            return make_rank(std::make_index_sequence<6>{});
        case 7:
            return make_rank(std::make_index_sequence<7>{});
        case 8:
            return make_rank(std::make_index_sequence<8>{});
        default:
            return unexpected(GraphError::type_error(
                fmt::format("create_tensor_dynamic: unsupported rank {}; use create_runtime_tensor for higher ranks", dims.size())));
        }
    };

    if (dtype == packed_gemm::ScalarType::Unknown) {
        return unexpected(GraphError::type_error("create_tensor_dynamic: unknown ScalarType"));
    }
    return detail::dispatch_scalar_type(dtype, make);
}

expected<std::pair<TensorId, void *>, GraphError> Graph::create_zero_runtime_tensor_dynamic(std::string name, packed_gemm::ScalarType dtype,
                                                                                            std::vector<size_t> const &dims) {
    if (dims.empty()) {
        return unexpected(GraphError::type_error("create_zero_runtime_tensor_dynamic: dims must not be empty"));
    }

    auto make = [&]<typename T>(T /*tag*/) -> std::pair<TensorId, void *> {
        auto &t = create_zero_runtime_tensor<T, std::allocator<T>>(std::move(name), dims, /*intermediate=*/true);
        return {find_tensor_id_by_ptr(&t), static_cast<void *>(&t)};
    };

    if (dtype == packed_gemm::ScalarType::Unknown) {
        return unexpected(GraphError::type_error("create_zero_runtime_tensor_dynamic: unknown ScalarType"));
    }
    return detail::dispatch_scalar_type(dtype, make);
}

Node Graph::make_einsum_node(TensorId a_id, TensorId b_id, TensorId c_id, ParsedEinsumSpec const &spec, PrefactorScalar c_pf,
                             PrefactorScalar ab_pf, bool conj_a, bool conj_b, std::string label) {
    auto const &a_h = tensor(a_id);
    auto const &b_h = tensor(b_id);
    auto const &c_h = tensor(c_id);

    // Every operand must expose a rank-erased TensorImpl. That covers runtime
    // tensors AND statically typed Tensor<T, Rank>: the impl carries data, dims and
    // strides as runtime values, so one dtype dispatch serves every rank and no
    // static-rank cast is needed. Only tile-wise sparse tensors lack an impl; they have no single
    // buffer to contract over, so a pass must not route them here.
    if (!a_h.has_impl() || !b_h.has_impl() || !c_h.has_impl()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "Graph::make_einsum_node: every operand needs a rank-erased impl (a={} b={} c={}); tile-wise sparse "
                                "tensors have none and cannot be contracted through this path",
                                a_h.has_impl(), b_h.has_impl(), c_h.has_impl());
    }
    if (a_h.dtype != c_h.dtype || b_h.dtype != c_h.dtype) {
        // Operands of different element types contract through the mixed-precision generic loop,
        // whose executor reads each operand's type from its accessor. What cannot store its result
        // is rejected here, where the node is built, rather than when it first runs: a complex
        // contraction or a complex prefactor into a real output, and the permutation operators the
        // mixed loop does not implement.
        detail::check_mixed_einsum(c_h.dtype, a_h.dtype, b_h.dtype, !is_real_valued(c_pf) || !is_real_valued(ab_pf),
                                   "Graph::make_einsum_node");
        if (!spec.operators.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "Graph::make_einsum_node: '{}' has permutation operators, which are not supported when the "
                                    "operands' element types differ",
                                    spec.raw);
        }
    }
    auto const dtype = c_h.dtype;

    auto desc = detail::build_einsum_descriptor(spec, c_pf, ab_pf, conj_a, conj_b);
    desc.site = std::make_shared<packed_gemm::ContractionSite>();

    // Same derivation the capture path uses, from the operand handles this node was handed. A
    // pass that rebuilds a node must not drop its letter map, and re-deriving it (rather than
    // copying the old node's) is what keeps the map right when the pass changed the operands.
    desc.letter_spaces =
        detail::bind_einsum_spaces(*this, a_id, b_id, c_id, spec.a_indices, spec.b_indices, spec.c_indices, "Graph::make_einsum_node");

    // BLAS batching hint. One derivation, shared with the capture path in
    // Operations.hpp: the gate, the m/n/k arithmetic and the roles clause used
    // to be duplicated here, and two copies of a rule whose failures are
    // invisible until GEMMBatching forms a batch is one copy too many.
    //
    // Building this at pass time is no weaker than building it at capture. The
    // dims come from the same place either way, and GEMMBatching consumes the
    // hint BEFORE DistributionPlanning and Materialization run, so a captured
    // hint on graph-owned scratch is derived from the same shell geometry this
    // is. (A deferred shell carries valid dims and strides; only data() is null.)
    desc.gemm_hint = derive_gemm_hint(dtype, desc.spec, *this, a_id, b_id, c_id);

    Node node;
    node.id    = reserve_node_id();
    node.kind  = OpKind::Einsum;
    node.label = label.empty() ? fmt::format("einsum({} <- {} ; {})", fmt::join(spec.c_indices, ","), fmt::join(spec.a_indices, ","),
                                             fmt::join(spec.b_indices, ","))
                               : std::move(label);
    // RMW convention: a nonzero output prefactor means the node READS its output,
    // so the output must appear as an input too or the schedulers and the liveness
    // passes cannot see the accumulation ordering.
    node.inputs  = is_zero(c_pf) ? std::vector<TensorId>{a_id, b_id} : std::vector<TensorId>{a_id, b_id, c_id};
    node.outputs = {c_id};

    // One lowering, shared with capture and the loader: the executor is derived
    // from (kind, dtype, rank, descriptor, operand ids). It resolves operands
    // through the graph's slots, so rebinds take effect on the next execute.
    node.op_data = std::move(desc);
    node.execute = build_executor(OpKind::Einsum, dtype, c_h.rank, node.op_data, *this, std::span<TensorId const>{node.inputs},
                                  std::span<TensorId const>{node.outputs});
    return node;
}

Node Graph::make_axpby_node(TensorId x, TensorId y, PrefactorScalar alpha, PrefactorScalar beta, std::string label) {
    // The descriptor is what downstream passes read AND what the executor is built from, so a fold
    // into alpha made through an edit reaches the replay.
    AxpbyDescriptor desc;
    desc.alpha = alpha;
    desc.beta  = beta;

    // Y is read as well as written, so it is an input too.
    return make_node(OpKind::Axpby, tensor(y).dtype, OpData{std::move(desc)}, {x, y}, {y}, std::move(label));
}

Node Graph::make_permute_node(TensorId a_id, TensorId c_id, ParsedPermuteSpec const &spec, PrefactorScalar alpha, PrefactorScalar beta,
                              std::string label) {
    auto const &a_h = tensor(a_id);
    auto const &c_h = tensor(c_id);

    // The rank-erased impl gate make_einsum_node states, for the same reason:
    // only tile-wise sparse tensors lack one, and they have no single buffer to
    // permute.
    if (!a_h.has_impl() || !c_h.has_impl()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "Graph::make_permute_node: both operands need a rank-erased impl (a={} c={}); tile-wise sparse "
                                "tensors have none",
                                a_h.has_impl(), c_h.has_impl());
    }
    if (a_h.dtype != c_h.dtype) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph::make_permute_node: operand dtypes disagree; a permute does not convert");
    }
    auto const dtype = c_h.dtype;

    // The descriptor is both what passes read and what the executor is built from, the contract
    // make_axpby_node states.
    PermuteDescriptor desc;
    desc.alpha     = alpha;
    desc.beta      = beta;
    desc.c_indices = spec.c_indices;
    desc.a_indices = spec.a_indices;
    desc.operators = spec.operators;

    if (label.empty()) {
        label = fmt::format("permute({} <- {})", fmt::join(spec.c_indices, ","), fmt::join(spec.a_indices, ","));
    }
    return make_node(OpKind::Permute, dtype, OpData{std::move(desc)}, {a_id}, {c_id}, std::move(label));
}

Node Graph::make_node(OpKind kind, packed_gemm::ScalarType dtype, OpData descriptor, std::vector<TensorId> inputs,
                      std::vector<TensorId> outputs, std::string label) {
    if (outputs.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph::make_node: node '{}' ({}) writes nothing", label, kind);
    }
    Node node;
    node.id      = reserve_node_id();
    node.kind    = kind;
    node.label   = std::move(label);
    node.inputs  = std::move(inputs);
    node.outputs = std::move(outputs);
    node.op_data = std::move(descriptor);
    node.execute = build_executor(kind, dtype, tensor(node.outputs.front()).rank, node.op_data, *this, node.inputs, node.outputs);
    sync_destination_input(node);
    return node;
}

void Graph::materialize_internal_tensors() {
    // The buffers some Materialize node, here or in any sub-graph, already brings to life, by the
    // tensor pointer two graphs' handles share.
    std::unordered_set<void const *> covered;
    auto const                       note = [&covered](Graph const &graph) {
        for (auto const &node : graph._node_list.nodes()) {
            if (node.kind != OpKind::Materialize) {
                continue;
            }
            for (TensorId const out : node.outputs) {
                if (auto const *target = graph.find_tensor(out); target != nullptr && target->tensor_ptr != nullptr) {
                    covered.insert(target->tensor_ptr);
                }
            }
        }
    };
    note(*this);
    std::as_const(*this).for_each_descendant(note);

    // An internal tensor no node uses has no value to hold: AxisTiling leaves one that way once a
    // block buffer stands in for it, and storage then would be the memory the tiling saved.
    auto const give = [&covered](Graph &graph) {
        std::unordered_set<TensorId> referenced;
        for (auto const &node : graph._node_list.nodes()) {
            referenced.insert(node.inputs.begin(), node.inputs.end());
            referenced.insert(node.outputs.begin(), node.outputs.end());
        }
        for (auto &[id, handle] : graph._registry.handles()) {
            if (!handle.materialize_on_execute || handle.alloc_state != AllocState::Deferred || !referenced.contains(id) ||
                handle.materialized_now().value_or(false) || (handle.tensor_ptr != nullptr && covered.contains(handle.tensor_ptr)) ||
                handle.ops->materialize == nullptr) {
                continue;
            }
            handle.ops->materialize(handle.live_ptr());
            handle.alloc_state = AllocState::Materialized;
        }
    };
    give(*this);
    for_each_descendant(give);
}

expected<void, GraphError> Graph::validate_tensors() const {
    // Lazily built: TensorIds and tensor_ptrs that some Materialize node in
    // this graph will bring to life during execution. (tensor_ptr matters for
    // the hoist/dedup case where the node carries a different TensorId than
    // the handle being checked but targets the same underlying buffer.)
    bool                             materialize_targets_built = false;
    std::unordered_set<TensorId>     materialize_tids;
    std::unordered_set<void const *> materialize_ptrs;
    std::unordered_set<TensorId>     referenced_tids;

    // A backed tiled tensor holds deferred tiles that its backing fills one at a time, for the
    // tile nodes tiled expansion emits. A node still using the tensor whole would read tiles no one
    // filled, so it is refused here, in this graph and in every body, by the storage they share.
    std::unordered_map<void const *, TensorBacking const *> backed_tiled;
    for (auto const &[id, handle] : _registry.handles()) {
        if (handle.tiled_backing && handle.tensor_ptr != nullptr) {
            backed_tiled.emplace(handle.tensor_ptr, handle.tiled_backing.get());
        }
    }
    if (!backed_tiled.empty()) {
        std::optional<GraphError> refused;
        auto const                check = [&](Graph const &graph) {
            for (auto const &node : graph._node_list.nodes()) {
                for (auto const &ids : {std::cref(node.inputs), std::cref(node.outputs)}) {
                    for (TensorId const tid : ids.get()) {
                        auto const *handle = graph.find_tensor(tid);
                        auto const  found  = handle != nullptr ? backed_tiled.find(handle->tensor_ptr) : backed_tiled.end();
                        if (refused || found == backed_tiled.end()) {
                            continue;
                        }
                        refused = GraphError::validation(fmt::format(
                            "Graph '{}': node '{}' uses tiled tensor '{}' whole, and its tiles live in storage ({}), filled one at a "
                            "time for the tile nodes tiled expansion emits. Run the default passes (graph.optimize() or "
                            "default_pass_manager()) before execute(); if they ran, tiled expansion declined this node, and "
                            "graph.explain() says why.",
                            graph.name(), node.label, handle->name, found->second->describe()));
                    }
                }
            }
        };
        check(*this);
        std::as_const(*this).for_each_descendant(check);
        if (refused) {
            return unexpected(std::move(*refused));
        }
    }

    for (auto const &[id, handle] : _registry.handles()) {
        if (handle.alloc_state == AllocState::Deferred) {
            if (!materialize_targets_built) {
                materialize_targets_built = true;
                for (auto const &node : _node_list.nodes()) {
                    for (auto in : node.inputs)
                        referenced_tids.insert(in);
                    for (auto out : node.outputs)
                        referenced_tids.insert(out);
                    if (node.kind != OpKind::Materialize)
                        continue;
                    for (auto out : node.outputs) {
                        materialize_tids.insert(out);
                        if (auto const *target = find_tensor(out); target != nullptr && target->tensor_ptr != nullptr) {
                            materialize_ptrs.insert(target->tensor_ptr);
                        }
                    }
                }
                // A Materialize can also live inside a sub-graph, and one that does still
                // brings the buffer to life before anything here reads it. This used never
                // to happen, because Materialization HOISTS a body tensor's lifecycle into
                // the parent; a setup body is the exception, since its lifecycle has to be
                // skipped on the replays that skip the fitting. Matched by tensor_ptr, which
                // is the identity two graphs share; ids are per-graph and would not.
                std::as_const(*this).for_each_descendant([&](Graph const &sub) {
                    for (auto const &node : sub._node_list.nodes()) {
                        if (node.kind != OpKind::Materialize) {
                            continue;
                        }
                        for (auto out : node.outputs) {
                            if (auto const *target = sub.find_tensor(out); target != nullptr && target->tensor_ptr != nullptr) {
                                materialize_ptrs.insert(target->tensor_ptr);
                            }
                        }
                    }
                });
            }
            // A deferred handle no node references cannot corrupt execution.
            // These exist by design: effective_io registers orphan parent
            // handles for buffers living only inside Loop/Conditional bodies
            // (the body's own handle gets the hoisted Materialize; the parent
            // orphan is just an id anchor for dependency edges).
            if (!referenced_tids.contains(id))
                continue;
            // The snapshot says "deferred", but the user may have called
            // tensor.materialize() directly since registration - ask the
            // tensor itself when possible. Only once a node is known to
            // reference it: a body validates at its first replay, inside its
            // loop node, and the parent orders that node against the tensors
            // the body's nodes name and no others. Asking a tensor none of
            // them names read its storage while a Materialize on another
            // branch of the parent was allocating it.
            if (handle.materialized_now().value_or(false))
                continue;
            // A bound tensor's storage is the caller's, so no Materialize gives it any, and running
            // on it would read through a null buffer.
            if (handle.caller_bound) {
                return unexpected(GraphError::validation(
                    fmt::format("Graph '{}': tensor '{}' (id={}) is bound to a tensor that has no storage. A bound tensor's storage "
                                "is the caller's, so the graph does not allocate it: materialize it, or run the graph that declared "
                                "it, before execute(), or bind a tensor that has storage.",
                                _name, handle.name, id)));
            }
            // A redirected id's slot reads another tensor's storage, so its own deferred shell is
            // never touched; the tensor it was redirected to is the one that needs storage, and
            // this loop checks that one on its own.
            if (_registry.redirects().contains(id))
                continue;
            if (materialize_tids.contains(id))
                continue;
            if (handle.tensor_ptr != nullptr && materialize_ptrs.contains(handle.tensor_ptr))
                continue;
            return unexpected(GraphError::validation(
                fmt::format("Graph '{}': tensor '{}' (id={}) is still deferred - it was declared (declare_tensor / "
                            "declare_runtime_tensor) but never given backing storage, and no Materialize node exists for it. "
                            "Run the Materialization pass (graph.optimize() or PassManager) or Workspace::materialize_all() "
                            "before execute().",
                            _name, handle.name, id)));
        }
        if (!handle.alive()) {
            return unexpected(
                GraphError::validation(fmt::format("Graph '{}': tensor '{}' (id={}) appears to have been destroyed. "
                                                   "Ensure all tensors outlive the graph, or use graph.create_tensor() for intermediates.",
                                                   _name, handle.name, id)));
        }
    }

    return {};
}

void Graph::validate_shapes_at_capture() const {
    // Verify tensor ranks match index counts for Einsum nodes
    for (auto const &node : _node_list.nodes()) {
        if (node.kind != OpKind::Einsum)
            continue;

        auto *desc = node.op_data.get_if<EinsumDescriptor>();
        if (!desc)
            continue;

        // Check each input tensor's rank matches its index count
        for (size_t inp = 0; inp < node.inputs.size() && inp < 2; inp++) {
            auto const *handle = find_tensor(node.inputs[inp]);
            if (handle == nullptr)
                continue;

            size_t expected_rank = (inp == 0) ? desc->spec.a_indices.size() : desc->spec.b_indices.size();

            if (handle->rank != 0 && handle->rank != expected_rank) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                        "Graph '{}': shape mismatch in node '{}': "
                                        "input tensor '{}' has rank {} but {} indices specified",
                                        _name, node.label, handle->name, handle->rank, expected_rank);
            }
        }

        // Check output tensor rank matches C index count
        if (!node.outputs.empty()) {
            if (auto const *handle = find_tensor(node.outputs[0])) {
                size_t expected_rank = desc->spec.c_indices.size();
                // Scalar output ("<- ij ; ij") carries no indices, and the
                // dispatch writes the result through C->data()[0]. The sink
                // for that is a one-element rank-1 tensor, which is the
                // convention every scalar-writing op here uses, so a rank
                // ABOVE the index count is allowed when the whole output holds
                // one element. Without this the contraction ran eagerly but
                // could not be captured.
                bool const scalar_sink = expected_rank == 0 && handle->total_elems() == 1;
                if (handle->rank != 0 && handle->rank != expected_rank && !scalar_sink) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                            "Graph '{}': shape mismatch in node '{}': "
                                            "output tensor '{}' has rank {} but {} indices specified",
                                            _name, node.label, handle->name, handle->rank, expected_rank);
                }
            }
        }
    }
}

EINSUMS_NAMESPACE_END(compute_graph)
