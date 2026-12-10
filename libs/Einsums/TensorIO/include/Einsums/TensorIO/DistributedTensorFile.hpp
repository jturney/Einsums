//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file DistributedTensorFile.hpp
/// @brief Tensor file for distributed parallel I/O.
///
/// File operations use POSIX I/O on every rank; MPI handles only the
/// offset coordination, not the data transfer.
///
/// All ranks open the same file. Each rank writes its local tensor partitions
/// at computed offsets. The file is a standard .etn binary file, readable
/// by the serial TensorFile without MPI.
///
/// @code
/// using namespace einsums::tensor_io;
///
/// // All ranks collectively write
/// DistributedTensorFile out("checkpoint.etn", DistributedTensorFile::Mode::Write);
/// out.write("ERI", eri);           // Replicated tensor (rank 0 writes)
/// out.write_local("C", C_local);   // Each rank writes its partition
/// out.close();
///
/// // All ranks collectively read
/// DistributedTensorFile in("checkpoint.etn", DistributedTensorFile::Mode::Read);
/// in.read("ERI", eri);             // All ranks read the same data
/// in.read_local("C", C_local);     // Each rank reads its partition
/// @endcode

#include <Einsums/Config.hpp>

#include <Einsums/Comm/Collectives.hpp>
#include <Einsums/Comm/Runtime.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorIO/Format.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(tensor_io)

class EINSUMS_EXPORT DistributedTensorFile {
  public:
    enum class Mode : std::uint8_t { Read, Write };

    /// All ranks collectively open the file.
    explicit DistributedTensorFile(std::string path, Mode mode);

    /// Flushes and closes (collective).
    ~DistributedTensorFile();

    // Non-copyable
    DistributedTensorFile(DistributedTensorFile const &)            = delete;
    DistributedTensorFile &operator=(DistributedTensorFile const &) = delete;

    // ── Write (collective) ───────────────────────────────────────────────

    /// Write a replicated tensor. Rank 0 writes; others skip.
    template <typename T, size_t Rank>
    void write(std::string_view name, Tensor<T, Rank> const &tensor);

    /// Write each rank's local partition. All ranks participate.
    /// Each rank's data is stored at a unique offset. The entry table
    /// records one TensorEntry per rank with owning_rank set.
    template <typename T, size_t Rank>
    void write_local(std::string_view name, Tensor<T, Rank> const &tensor);

    // ── Read (collective) ────────────────────────────────────────────────

    /// Read a replicated tensor. All ranks read the same data.
    template <typename T, size_t Rank>
    void read(std::string_view name, Tensor<T, Rank> &tensor);

    /// Read this rank's local partition.
    template <typename T, size_t Rank>
    void read_local(std::string_view name, Tensor<T, Rank> &tensor);

    // ── Rank-erased overloads, for code that holds only a tensor's TensorImpl ──

    /// Write a replicated tensor of any rank, layout or owning type. Rank 0 writes; others skip.
    template <typename T>
    void write(std::string_view name, einsums::detail::TensorImpl<T> const &tensor);

    /// Write each rank's local partition of a tensor of any rank, layout or owning type.
    template <typename T>
    void write_local(std::string_view name, einsums::detail::TensorImpl<T> const &tensor);

    /// Read a replicated tensor into one whose extents are already the entry's.
    template <typename T>
    void read(std::string_view name, einsums::detail::TensorImpl<T> &tensor);

    /// Read this rank's local partition into a tensor whose extents are already the entry's.
    template <typename T>
    void read_local(std::string_view name, einsums::detail::TensorImpl<T> &tensor);

    // ── Query ────────────────────────────────────────────────────────────

    [[nodiscard]] bool                     contains(std::string_view name) const;
    [[nodiscard]] std::vector<std::string> tensor_names() const;
    [[nodiscard]] size_t                   num_tensors() const { return _entries.size(); }

    /// Close the file (collective). Called automatically by destructor.
    void close();

  private:
    std::string                             _path;
    Mode                                    _mode;
    int                                     _my_rank;
    int                                     _num_ranks;
    FileHeader                              _header;
    std::vector<TensorEntry>                _entries;
    std::unordered_map<std::string, size_t> _name_to_index;
    uint64_t                                _next_data_offset;
    bool                                    _closed{false};

    int _fd{-1}; // POSIX file descriptor (used on all platforms)

    void write_at(uint64_t offset, void const *data, size_t bytes);
    void read_at(uint64_t offset, void *data, size_t bytes) const;

    /// Write every element of @p tensor at @p offset, in the file's column-major order.
    template <typename T>
    void write_elements(uint64_t offset, einsums::detail::TensorImpl<T> const &tensor) {
        detail::write_elements([this](uint64_t off, void const *data, size_t bytes) { write_at(off, data, bytes); }, offset,
                               reinterpret_cast<char const *>(tensor.data()), detail::memory_layout<T>(tensor, tensor.rank()), 0,
                               tensor.size());
    }

    /// Read every element of @p entry into @p tensor, already sized to it, in the entry's declared
    /// axis order whatever order it is stored in.
    template <typename T>
    void read_entry(TensorEntry const &entry, einsums::detail::TensorImpl<T> &tensor) const {
        auto const box = detail::stored_box(entry, detail::whole_box(entry), detail::memory_layout<T>(tensor, tensor.rank()));
        char      *dst = reinterpret_cast<char *>(tensor.data());
        detail::walk_slab<T>(entry.data_offset, box.dims, box.ranges, [&](uint64_t file_off, size_t dst_off, size_t bytes) {
            detail::read_elements([this](uint64_t off, void *data, size_t count) { read_at(off, data, count); }, file_off, dst, box.layout,
                                  dst_off / sizeof(T), bytes / sizeof(T));
        });
    }
    void write_metadata();
    void read_metadata();

    /// Compute this rank's data offset via an MPI_Exscan exclusive prefix sum.
    uint64_t compute_distributed_offset(size_t local_bytes);

    /// The entry of @p name that @p owner holds (@ref ETN_ALL_RANKS for a replicated one).
    /// @throws std::runtime_error when there is none.
    /// @throws std::invalid_argument when it is a tiled tensor's grid.
    [[nodiscard]] TensorEntry const &find_owned(std::string_view name, uint32_t owner) const {
        std::string const name_str(name);
        for (auto const &entry : _entries) {
            if (entry.get_name() == name_str && entry.owning_rank == owner) {
                if (entry.is_grid()) {
                    throw std::invalid_argument("DistributedTensorFile: '" + name_str + "' is a tiled tensor, which it does not read");
                }
                return entry;
            }
        }
        if (owner == ETN_ALL_RANKS) {
            throw std::runtime_error("DistributedTensorFile: replicated tensor '" + std::string(name) + "' not found");
        }
        throw std::runtime_error("DistributedTensorFile: local tensor '" + std::string(name) + "' for rank " + std::to_string(_my_rank) +
                                 " not found");
    }

    /// The entry of @p name that @p owner holds, checked against @p tensor's type and extents.
    template <typename T>
    TensorEntry const &entry_for(std::string_view operation, std::string_view name, uint32_t owner,
                                 einsums::detail::TensorImpl<T> const &tensor) const;

    /// A new entry for @p tensor, its data region not yet placed.
    template <typename T>
    TensorEntry new_entry(std::string_view operation, std::string_view name, einsums::detail::TensorImpl<T> const &tensor) const;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Template implementations
// ═══════════════════════════════════════════════════════════════════════════════

template <typename T>
TensorEntry DistributedTensorFile::new_entry(std::string_view operation, std::string_view name,
                                             einsums::detail::TensorImpl<T> const &tensor) const {
    detail::check_writable_rank(_path, operation, name, tensor.rank());
    TensorEntry entry;
    entry.init();
    entry.set_name(name);
    entry.dtype = static_cast<uint8_t>(dtype_for<T>());
    entry.rank  = static_cast<uint8_t>(tensor.rank());
    for (size_t d = 0; d < tensor.rank(); d++)
        entry.dims[d] = tensor.dim(d);
    entry.data_size = tensor.size() * sizeof(T);
    return entry;
}

template <typename T>
TensorEntry const &DistributedTensorFile::entry_for(std::string_view operation, std::string_view name, uint32_t owner,
                                                    einsums::detail::TensorImpl<T> const &tensor) const {
    TensorEntry const &entry = find_owned(name, owner);
    detail::check_entry_type(_path, operation, entry, dtype_for<T>(), tensor.rank());
    for (size_t d = 0; d < tensor.rank(); ++d) {
        if (entry.dims[d] != tensor.dim(d)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: '{}' in {} is {} long on axis {} where the tensor is {}", operation, name,
                                    _path, entry.dims[d], d, tensor.dim(d));
        }
    }
    return entry;
}

template <typename T>
void DistributedTensorFile::write(std::string_view name, einsums::detail::TensorImpl<T> const &tensor) {
    TensorEntry entry = new_entry("DistributedTensorFile::write", name, tensor);
    entry.owning_rank = ETN_ALL_RANKS;

    // All ranks agree on the offset; only rank 0 writes the data.
    entry.data_offset = align_up(_next_data_offset, ETN_DATA_ALIGNMENT);
    _next_data_offset = entry.data_offset + entry.data_size;
    if (_my_rank == 0) {
        write_elements<T>(entry.data_offset, tensor);
    }

    _entries.push_back(entry);
    _name_to_index[std::string(name)] = _entries.size() - 1;
}

template <typename T>
void DistributedTensorFile::write_local(std::string_view name, einsums::detail::TensorImpl<T> const &tensor) {
    TensorEntry entry = new_entry("DistributedTensorFile::write_local", name, tensor);
    entry.owning_rank = static_cast<uint32_t>(_my_rank);

    // A prefix sum gives each rank its own offset, and each rank writes its own data there.
    entry.data_offset = compute_distributed_offset(entry.data_size);
    write_elements<T>(entry.data_offset, tensor);

    _entries.push_back(entry);
    _header.flags |= 0x1;
    _header.num_ranks = static_cast<uint32_t>(_num_ranks);
}

template <typename T>
void DistributedTensorFile::read(std::string_view name, einsums::detail::TensorImpl<T> &tensor) {
    read_entry<T>(entry_for("DistributedTensorFile::read", name, ETN_ALL_RANKS, tensor), tensor);
}

template <typename T>
void DistributedTensorFile::read_local(std::string_view name, einsums::detail::TensorImpl<T> &tensor) {
    read_entry<T>(entry_for("DistributedTensorFile::read_local", name, static_cast<uint32_t>(_my_rank), tensor), tensor);
}

template <typename T, size_t Rank>
void DistributedTensorFile::write(std::string_view name, Tensor<T, Rank> const &tensor) {
    static_assert(Rank <= ETN_MAX_RANK, "an .etn entry holds at most ETN_MAX_RANK extents");
    write(name, tensor.impl());
}

template <typename T, size_t Rank>
void DistributedTensorFile::write_local(std::string_view name, Tensor<T, Rank> const &tensor) {
    static_assert(Rank <= ETN_MAX_RANK, "an .etn entry holds at most ETN_MAX_RANK extents");
    write_local(name, tensor.impl());
}

template <typename T, size_t Rank>
void DistributedTensorFile::read(std::string_view name, Tensor<T, Rank> &tensor) {
    TensorEntry const &entry = find_owned(name, ETN_ALL_RANKS);
    detail::check_entry_type(_path, "DistributedTensorFile::read", entry, dtype_for<T>(), Rank);
    Dim<Rank> dims;
    for (size_t d = 0; d < Rank; d++)
        dims[d] = entry.dims[d];
    tensor.resize(dims);
    read_entry<T>(entry, tensor.impl());
}

template <typename T, size_t Rank>
void DistributedTensorFile::read_local(std::string_view name, Tensor<T, Rank> &tensor) {
    TensorEntry const &entry = find_owned(name, static_cast<uint32_t>(_my_rank));
    detail::check_entry_type(_path, "DistributedTensorFile::read_local", entry, dtype_for<T>(), Rank);
    Dim<Rank> dims;
    for (size_t d = 0; d < Rank; d++)
        dims[d] = entry.dims[d];
    tensor.resize(dims);
    read_entry<T>(entry, tensor.impl());
}

EINSUMS_NAMESPACE_END(tensor_io)
