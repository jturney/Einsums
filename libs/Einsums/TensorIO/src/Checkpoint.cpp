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
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorIO/Checkpoint.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <complex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(tensor_io::checkpoint)

namespace {

/// Call @p go with a value of the element type @p dtype names; nothing for any other type.
template <typename Go>
void dispatch(packed_gemm::ScalarType dtype, Go &&go) {
    switch (dtype) {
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

/**
 * Call @p visit with the TensorImpl of the dense tensor @p handle names.
 *
 * A handle's object may be a Tensor, a TensorView, a RuntimeTensor or a RuntimeTensorView of any
 * rank, and nothing on the handle tells the first two apart, so the tensor is reached through the
 * TensorImpl every one of them shares rather than by naming its type. A handle with no TensorImpl
 * (a bare scalar, LU pivots) or with no storage now holds nothing to save or fill, and is passed over.
 */
template <typename Visit>
void with_dense(compute_graph::TensorHandle const &handle, Visit &&visit) {
    void *const impl = handle.impl();
    if (impl == nullptr) {
        return;
    }
    dispatch(handle.dtype, [&]<typename T>(T /*tag*/) {
        auto &tensor = *static_cast<einsums::detail::TensorImpl<T> *>(impl);
        if (tensor.data() == nullptr && tensor.size() != 0) {
            return;
        }
        visit(tensor);
    });
}

/// Call @p visit with the tiled tensor @p handle names; a handle whose tensor no longer exists is passed over.
template <typename Visit>
void with_tiled(compute_graph::TensorHandle const &handle, Visit &&visit) {
    void *const ptr = handle.live_ptr();
    if (ptr == nullptr) {
        return;
    }
    dispatch(handle.dtype, [&]<typename T>(T /*tag*/) { visit(*static_cast<TiledRuntimeTensor<T> *>(ptr)); });
}

/**
 * The storage of every tile a tiled tensor among @p handles holds.
 *
 * Expansion registers each tile it lowers as a dense tensor of its own, so a graph names a tile
 * both through its tiled tensor and alone. The tiled tensor's entry holds the tile, and a second,
 * loose entry would only be a copy a restore fills twice, so the tile's own handle is passed over.
 */
template <typename Handles, typename HandleOf>
std::unordered_set<void const *> tiles_of(Handles const &handles, HandleOf &&handle_of) {
    std::unordered_set<void const *> out;
    for (auto const &entry : handles) {
        auto const &handle = handle_of(entry);
        if (handle.is_tiled) {
            with_tiled(handle, [&](auto const &tensor) {
                for (auto const &[coords, tile] : tensor.tiles()) {
                    out.insert(&tile);
                }
            });
        }
    }
    return out;
}

/// Whether @p handle is one of the tiles in @p tiles (see @ref tiles_of).
bool is_tile(compute_graph::TensorHandle const &handle, std::unordered_set<void const *> const &tiles) {
    return !handle.is_tiled && tiles.contains(handle.live_ptr());
}

/**
 * Write the tiled tensor @p handle names as a tiled entry: its grid and every tile it stores.
 *
 * As a dense tensor with no storage is passed over, so is a tiled one with a tile that holds none:
 * a graph frees a scratch tile after its last reader and a backed tile once it is stored, and the
 * entry would record such a tile as zero. A tiled tensor that stores no tiles is written, as an
 * empty grid.
 */
void write_tiled(TensorFile &file, compute_graph::TensorHandle const &handle) {
    with_tiled(handle, [&](auto const &tensor) {
        bool const held = std::ranges::all_of(tensor.tiles(), [](auto const &kv) { return kv.second.is_materialized(); });
        if (held) {
            file.write(handle.name, tensor);
        }
    });
}

/**
 * Fill the tiled tensor @p handle names from its tiled entry, in place.
 *
 * A graph's nodes name the tensor's tiles, so a tile must stay the object it is: each tile the file
 * stores is read into the tensor's own tile (made and allocated when the tensor has none there),
 * and each tile the tensor stores that the file does not is zeroed rather than dropped, since an
 * absent tile is zero. A tensor still deferred, holding no allocated tile, is passed over, as a
 * dense tensor with no storage is.
 *
 * @throws std::invalid_argument when the entry is dense, or its grid is not the tensor's.
 */
void read_tiled(TensorFile &file, compute_graph::TensorHandle const &handle) {
    with_tiled(handle, [&](auto &tensor) {
        bool const any_held = std::ranges::any_of(tensor.tiles(), [](auto const &kv) { return kv.second.is_materialized(); });
        if (handle.alloc_state == compute_graph::AllocState::Deferred && !any_held) {
            return;
        }
        if (!file.is_tiled(handle.name)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "checkpoint::restore: '{}' is a tiled tensor, and the file holds it dense",
                                    handle.name);
        }
        if (file.tile_sizes(handle.name) != tensor.tile_sizes()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "checkpoint::restore: the file holds '{}' on another grid of tiles than the tensor's", handle.name);
        }
        auto const                       stored = file.tiles(handle.name);
        std::set<std::vector<int>> const in_file(stored.begin(), stored.end());
        for (auto &[coords, tile] : tensor.tiles()) {
            if (!in_file.contains(coords) && tile.is_materialized()) {
                tile.zero();
            }
        }
        for (auto const &coords : stored) {
            auto &tile = tensor.tile(coords);
            if (!tile.is_materialized()) {
                tile.materialize();
            }
            file.read_tile(handle.name, coords, tile);
        }
    });
}

void write_handle(TensorFile &file, compute_graph::TensorHandle const &handle) {
    if (handle.is_tiled) {
        write_tiled(file, handle);
        return;
    }
    with_dense(handle, [&](auto const &tensor) { file.write(handle.name, tensor); });
}

/// Fill the tensor @p handle names from its entry; a tensor the file has no entry for is left alone.
void read_handle(TensorFile &file, compute_graph::TensorHandle const &handle) {
    if (!file.contains(handle.name)) {
        return;
    }
    if (handle.is_tiled) {
        read_tiled(file, handle);
        return;
    }
    with_dense(handle, [&](auto &tensor) { file.read(handle.name, tensor); });
}

/// A tensor distributed and not replicated is written as each rank's own part.
bool rank_local(compute_graph::TensorHandle const &handle) {
    return handle.is_distributed && !handle.is_replicated;
}

/// A distributed file has no tiled entries, so a distributed checkpoint refuses a tiled tensor by name.
void refuse_tiled_distributed(compute_graph::TensorHandle const &handle, std::string_view operation) {
    if (handle.is_tiled) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "{}: '{}' is a tiled tensor, which a distributed checkpoint cannot hold; leave it out with the tensor_names "
            "filter, or use checkpoint::save",
            operation, handle.name);
    }
}

void write_handle_distributed(DistributedTensorFile &file, compute_graph::TensorHandle const &handle) {
    refuse_tiled_distributed(handle, "checkpoint::save_distributed");
    with_dense(handle, [&](auto const &tensor) {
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
    refuse_tiled_distributed(handle, "checkpoint::restore_distributed");
    with_dense(handle, [&](auto &tensor) {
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

    auto const tiles = tiles_of(graph.tensors_map(), [](auto const &kv) -> auto const & { return kv.second; });

    size_t count = 0;
    for (auto const &[tid, handle] : graph.tensors_map()) {
        if (passes_filter(handle.name, filter) && !is_tile(handle, tiles)) {
            write_handle(file, handle);
            count++;
        }
    }
    // The destructor could only log a commit that fails.
    file.close();
    EINSUMS_LOG_INFO("checkpoint::save: wrote {} tensors to '{}'", count, path);
}

void restore(std::string const &path, compute_graph::Graph &graph) {
    TensorFile file(path, TensorFile::Mode::Read);
    auto const tiles = tiles_of(graph.tensors_map(), [](auto const &kv) -> auto const & { return kv.second; });

    size_t count = 0;
    for (auto const &[tid, handle] : graph.tensors_map()) {
        if (!is_tile(handle, tiles)) {
            read_handle(file, handle);
            count++;
        }
    }
    EINSUMS_LOG_INFO("checkpoint::restore: read {} tensors from '{}'", count, path);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Workspace
// ═══════════════════════════════════════════════════════════════════════════════

void save(std::string const &path, compute_graph::Workspace const &workspace, std::vector<std::string> const &tensor_names) {
    TensorFile                            file(path, TensorFile::Mode::Write);
    std::unordered_set<std::string> const filter(tensor_names.begin(), tensor_names.end());

    auto const &handles = workspace.tensor_handles();
    auto const  tiles   = tiles_of(handles, [](auto const &handle) -> auto const  &{ return handle; });

    size_t count = 0;
    for (auto const &handle : handles) {
        if (passes_filter(handle.name, filter) && !is_tile(handle, tiles)) {
            write_handle(file, handle);
            count++;
        }
    }
    // The destructor could only log a commit that fails.
    file.close();
    EINSUMS_LOG_INFO("checkpoint::save(workspace): wrote {} tensors to '{}'", count, path);
}

void restore(std::string const &path, compute_graph::Workspace &workspace) {
    TensorFile file(path, TensorFile::Mode::Read);

    auto const &handles = workspace.tensor_handles();
    auto const  tiles   = tiles_of(handles, [](auto const &handle) -> auto const  &{ return handle; });

    size_t count = 0;
    for (auto const &handle : handles) {
        if (!is_tile(handle, tiles)) {
            read_handle(file, handle);
            count++;
        }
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
