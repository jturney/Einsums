//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/Detail/BackedWrites.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

namespace {
bool moves_storage(OpKind kind) {
    return kind == OpKind::DiskRead || kind == OpKind::DiskWrite;
}

bool has_body(Node const &node) {
    bool out = false;
    for_each_child_graph(node, [&](Graph const &) { out = true; });
    return out;
}

/// Whether @p node itself, not a body below it, writes @p object in memory. A control-flow node's
/// own outputs restate what its body writes, which the walk into the body finds.
bool writes_in_memory(Graph const &graph, Node const &node, void const *object) {
    if (has_body(node) || is_lifecycle(node.kind) || node.kind == OpKind::View || moves_storage(node.kind)) {
        return false;
    }
    return std::ranges::any_of(node.outputs, [&](TensorId out) {
        TensorHandle const *handle = graph.find_tensor(graph.buffer_of(out));
        return handle != nullptr && handle->tensor_ptr == object;
    });
}
} // namespace

// NOLINTNEXTLINE(misc-no-recursion): sub-graphs nest.
bool written_in_memory(Graph const &graph, void const *object, Graph const *skip_subtree, Node const *skip_node) {
    if (&graph == skip_subtree) {
        return false;
    }
    for (auto const &node : graph.nodes()) {
        if (&node != skip_node && writes_in_memory(graph, node, object)) {
            return true;
        }
        bool found = false;
        for_each_child_graph(node, [&](Graph const &child) { found = found || written_in_memory(child, object, skip_subtree, skip_node); });
        if (found) {
            return true;
        }
    }
    return false;
}

// NOLINTNEXTLINE(misc-no-recursion): sub-graphs nest.
void memory_writers(Graph &graph, void const *object, std::vector<std::pair<Graph *, std::size_t>> &out) {
    for (std::size_t i = 0; i < graph.nodes().size(); ++i) {
        if (writes_in_memory(graph, graph.nodes()[i], object)) {
            out.emplace_back(&graph, i);
        }
        graph.for_each_child(i, [&](Graph &child) { memory_writers(child, object, out); });
    }
}

std::vector<std::pair<Graph *, std::size_t>> memory_writers(Graph &graph, void const *object) {
    std::vector<std::pair<Graph *, std::size_t>> out;
    memory_writers(graph, object, out);
    return out;
}

// NOLINTNEXTLINE(misc-no-recursion): sub-graphs nest.
bool written_to_storage(Graph const &graph, TensorBacking const &backing) {
    std::string const path = backing.describe();
    for (auto const &node : graph.nodes()) {
        if (node.kind == OpKind::DiskWrite) {
            if (auto const *io = node.op_data.get_if<DiskIODescriptor>(); io != nullptr && io->file_path == path) {
                return true;
            }
        }
        bool found = false;
        for_each_child_graph(node, [&](Graph const &child) { found = found || written_to_storage(child, backing); });
        if (found) {
            return true;
        }
    }
    return false;
}

DiskIODescriptor backing_io(TensorBacking const &backing, TensorId tensor, std::size_t bytes) {
    DiskIODescriptor io;
    io.file_path  = backing.describe();
    io.tensor_id  = tensor;
    io.size_bytes = bytes;
    return io;
}

std::string storage_key(TensorBacking const &backing) {
    // What disk_key makes of backing_io's descriptor: the storage, and no dataset within it.
    return fmt::format("disk:{}#", backing.describe());
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
