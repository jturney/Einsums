//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Comm/Runtime.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Workspace.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/TensorIO/Checkpoint.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <complex>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

EINSUMS_NAMESPACE_BEGIN(tensor_io::checkpoint)

namespace {

/**
 * Call @p visit with the TensorImpl of the dense tensor @p handle names.
 *
 * A handle's object may be a Tensor, a TensorView, a RuntimeTensor or a RuntimeTensorView of any
 * rank, and nothing on the handle tells the first two apart, so the tensor is reached through the
 * TensorImpl every one of them shares rather than by naming its type. A handle with no TensorImpl
 * (a bare scalar, LU pivots) or with no storage now holds nothing to save or fill, and is passed over.
 *
 * @throws std::invalid_argument for a tiled tensor, which has no single buffer to hold.
 */
template <typename Visit>
void with_dense(compute_graph::TensorHandle const &handle, std::string_view operation, Visit &&visit) {
    if (handle.is_tiled) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: '{}' is a tiled tensor, which a checkpoint cannot hold; leave it out with the tensor_names filter",
                                operation, handle.name);
    }
    void *const impl = handle.impl();
    if (impl == nullptr) {
        return;
    }
    auto go = [&]<typename T>(T /*tag*/) {
        auto &tensor = *static_cast<einsums::detail::TensorImpl<T> *>(impl);
        if (tensor.data() == nullptr && tensor.size() != 0) {
            return;
        }
        visit(tensor);
    };
    switch (handle.dtype) {
    case packed_gemm::ScalarType::Float32:
        go(float{});
        break;
    case packed_gemm::ScalarType::Float64:
        go(double{});
        break;
    case packed_gemm::ScalarType::Complex64:
        go(std::complex<float>{});
        break;
    case packed_gemm::ScalarType::Complex128:
        go(std::complex<double>{});
        break;
    default:
        break;
    }
}

void write_handle(TensorFile &file, compute_graph::TensorHandle const &handle) {
    with_dense(handle, "checkpoint::save", [&](auto const &tensor) { file.write(handle.name, tensor); });
}

/// Fill the tensor @p handle names from its entry; a tensor the file has no entry for is left alone.
void read_handle(TensorFile &file, compute_graph::TensorHandle const &handle) {
    if (!file.contains(handle.name)) {
        return;
    }
    with_dense(handle, "checkpoint::restore", [&](auto &tensor) { file.read(handle.name, tensor); });
}

/// A tensor distributed and not replicated is written as each rank's own part.
bool rank_local(compute_graph::TensorHandle const &handle) {
    return handle.is_distributed && !handle.is_replicated;
}

void write_handle_distributed(DistributedTensorFile &file, compute_graph::TensorHandle const &handle) {
    with_dense(handle, "checkpoint::save_distributed", [&](auto const &tensor) {
        if (rank_local(handle)) {
            file.write_local(handle.name, tensor);
        } else {
            file.write(handle.name, tensor);
        }
    });
}

void read_handle_distributed(DistributedTensorFile &file, compute_graph::TensorHandle const &handle) {
    if (!file.contains(handle.name)) {
        return;
    }
    with_dense(handle, "checkpoint::restore_distributed", [&](auto &tensor) {
        if (rank_local(handle)) {
            file.read_local(handle.name, tensor);
        } else {
            file.read(handle.name, tensor);
        }
    });
}

bool passes_filter(std::string const &name, std::unordered_set<std::string> const &filter) {
    return filter.empty() || filter.count(name) > 0;
}

} // namespace

// ═══════════════════════════════════════════════════════════════════════════════
// Graph
// ═══════════════════════════════════════════════════════════════════════════════

void save(std::string const &path, compute_graph::Graph const &graph, std::vector<std::string> const &tensor_names) {
    TensorFile                            file(path, TensorFile::Mode::Write);
    std::unordered_set<std::string> const filter(tensor_names.begin(), tensor_names.end());

    size_t count = 0;
    for (auto const &[tid, handle] : graph.tensors_map()) {
        if (passes_filter(handle.name, filter)) {
            write_handle(file, handle);
            count++;
        }
    }
    EINSUMS_LOG_INFO("checkpoint::save: wrote {} tensors to '{}'", count, path);
}

void restore(std::string const &path, compute_graph::Graph &graph) {
    TensorFile file(path, TensorFile::Mode::Read);

    size_t count = 0;
    for (auto const &[tid, handle] : graph.tensors_map()) {
        read_handle(file, handle);
        count++;
    }
    EINSUMS_LOG_INFO("checkpoint::restore: read {} tensors from '{}'", count, path);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Workspace
// ═══════════════════════════════════════════════════════════════════════════════

void save(std::string const &path, compute_graph::Workspace const &workspace, std::vector<std::string> const &tensor_names) {
    TensorFile                            file(path, TensorFile::Mode::Write);
    std::unordered_set<std::string> const filter(tensor_names.begin(), tensor_names.end());

    size_t count = 0;
    for (auto const &handle : workspace.tensor_handles()) {
        if (passes_filter(handle.name, filter)) {
            write_handle(file, handle);
            count++;
        }
    }
    EINSUMS_LOG_INFO("checkpoint::save(workspace): wrote {} tensors to '{}'", count, path);
}

void restore(std::string const &path, compute_graph::Workspace &workspace) {
    TensorFile file(path, TensorFile::Mode::Read);

    size_t count = 0;
    for (auto const &handle : workspace.tensor_handles()) {
        read_handle(file, handle);
        count++;
    }
    EINSUMS_LOG_INFO("checkpoint::restore(workspace): read {} tensors from '{}'", count, path);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Distributed
// ═══════════════════════════════════════════════════════════════════════════════

void save_distributed(std::string const &path, compute_graph::Graph const &graph, std::vector<std::string> const &tensor_names) {
    DistributedTensorFile                 file(path, DistributedTensorFile::Mode::Write);
    std::unordered_set<std::string> const filter(tensor_names.begin(), tensor_names.end());

    size_t count = 0;
    for (auto const &[tid, handle] : graph.tensors_map()) {
        if (passes_filter(handle.name, filter)) {
            write_handle_distributed(file, handle);
            count++;
        }
    }
    EINSUMS_LOG_INFO("checkpoint::save_distributed: wrote {} tensors to '{}' (rank {}/{})", count, path, comm::world_rank(),
                     comm::world_size());
}

void restore_distributed(std::string const &path, compute_graph::Graph &graph) {
    DistributedTensorFile file(path, DistributedTensorFile::Mode::Read);

    size_t count = 0;
    for (auto const &[tid, handle] : graph.tensors_map()) {
        read_handle_distributed(file, handle);
        count++;
    }
    EINSUMS_LOG_INFO("checkpoint::restore_distributed: read {} tensors from '{}' (rank {}/{})", count, path, comm::world_rank(),
                     comm::world_size());
}

EINSUMS_NAMESPACE_END(tensor_io::checkpoint)
