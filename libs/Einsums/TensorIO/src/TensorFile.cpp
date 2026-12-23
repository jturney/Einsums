//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BufferAllocator/ModuleVars.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/TensorIO/Options.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "FileLock.hpp"
#include "PosixFileCompat.hpp"

EINSUMS_NAMESPACE_BEGIN(tensor_io)

namespace detail {

namespace {

constexpr std::array<uint32_t, 256> make_crc32c_table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t crc = i;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1U) != 0 ? (crc >> 1U) ^ 0x82F63B78U : crc >> 1U;
        }
        table[i] = crc;
    }
    return table;
}

constexpr std::array<uint32_t, 256> crc32c_table = make_crc32c_table();

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): a test seam, set only by tests.
std::function<bool(FileCall const &)> file_call_hook;

/// Whether the call @p call happens: always, unless a test's hook says otherwise.
bool file_call(FileCall const &call) {
    return !file_call_hook || file_call_hook(call);
}

} // namespace

uint32_t crc32c(void const *data, size_t bytes, uint32_t crc) {
    auto const *p = static_cast<unsigned char const *>(data);
    crc           = ~crc;
    for (size_t i = 0; i < bytes; ++i) {
        crc = crc32c_table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8U);
    }
    return ~crc;
}

uint32_t header_checksum(FileHeader const &header) {
    FileHeader copy = header;
    copy.header_crc = 0;
    return crc32c(&copy, sizeof(copy));
}

void set_file_call_hook(std::function<bool(FileCall const &)> hook) {
    file_call_hook = std::move(hook);
}

void check_entry_type(std::string_view path, std::string_view operation, TensorEntry const &entry, DType want,
                      std::optional<size_t> want_rank) {
    std::string const name   = entry.get_name();
    auto const        stored = static_cast<DType>(entry.dtype);

    if (entry.rank > ETN_MAX_RANK) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: entry '{}' in '{}' is damaged: stored rank {} exceeds the maximum {}", operation,
                                name, path, entry.rank, ETN_MAX_RANK);
    }
    if (dtype_size(stored) == 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: entry '{}' in '{}' is damaged: unknown dtype code {}", operation, name, path,
                                entry.dtype);
    }
    if (stored != want) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: entry '{}' in '{}' holds {} data, but the tensor holds {}; element types are never converted",
                                operation, name, path, dtype_name(stored), dtype_name(want));
    }
    if (want_rank.has_value() && *want_rank != entry.rank) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: entry '{}' in '{}' has rank {}, but the tensor has rank {}", operation, name,
                                path, entry.rank, *want_rank);
    }
    // A grid's data is its tile sizes, which TensorFile::grid_of checks against its extents.
    if (entry.is_grid()) {
        return;
    }

    // The copy sizes the destination from dims and moves data_size bytes, so the two must agree.
    uint64_t elements = 1;
    for (size_t d = 0; d < entry.rank; ++d) {
        if (entry.dims[d] != 0 && elements > std::numeric_limits<uint64_t>::max() / entry.dims[d]) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: entry '{}' in '{}' is damaged: its dims overflow", operation, name, path);
        }
        elements *= entry.dims[d];
    }
    uint64_t const elem_bytes = dtype_size(stored);
    if (elements > std::numeric_limits<uint64_t>::max() / elem_bytes || entry.data_size != elements * elem_bytes) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "{}: entry '{}' in '{}' is damaged: {} {} elements need {} bytes, but the entry records {}", operation,
                                name, path, elements, dtype_name(stored), elements * elem_bytes, entry.data_size);
    }
}

void check_writable_rank(std::string_view path, std::string_view operation, std::string_view name, size_t rank) {
    if (rank > ETN_MAX_RANK) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: '{}' in '{}' has rank {}, and an .etn entry holds at most {} extents",
                                operation, name, path, rank, ETN_MAX_RANK);
    }
}

void check_entry_name(std::string_view path, std::string_view operation, std::string_view name) {
    if (name.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: an entry of '{}' needs a name", operation, path);
    }
    if (name.size() >= ETN_MAX_NAME || name.find('\0') != std::string_view::npos) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: '{}' cannot name an entry of '{}': an entry holds a name of at most {} bytes, with no NUL byte",
                                operation, name, path, ETN_MAX_NAME - 1);
    }
}

std::string tile_entry_name(std::string_view tensor, std::vector<int> const &coords) {
    return fmt::format("{}[{}]", tensor, fmt::join(coords, ","));
}

std::optional<std::pair<std::string, std::vector<int>>> parse_tile_name(std::string_view name) {
    if (name.empty() || name.back() != ']') {
        return std::nullopt;
    }
    size_t const open = name.rfind('[');
    if (open == std::string_view::npos || open == 0) {
        return std::nullopt;
    }
    std::string_view const inner = name.substr(open + 1, name.size() - open - 2);
    std::vector<int>       coords;
    size_t                 at = 0;
    while (at <= inner.size() && !inner.empty()) {
        size_t const     comma  = std::min(inner.find(',', at), inner.size());
        std::string_view digits = inner.substr(at, comma - at);
        if (digits.empty() || digits.size() > 9 || !std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) {
            return std::nullopt;
        }
        int value = 0;
        for (char const c : digits) {
            value = value * 10 + (c - '0');
        }
        coords.push_back(value);
        at = comma + 1;
    }
    return std::make_pair(std::string(name.substr(0, open)), std::move(coords));
}

void check_slab_ranges(std::string_view path, std::string_view operation, TensorEntry const &entry,
                       std::vector<std::pair<size_t, size_t>> const &ranges) {
    std::string const name = entry.get_name();
    if (ranges.size() != entry.rank) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: {} ranges given for entry '{}' in '{}', which has rank {}", operation,
                                ranges.size(), name, path, entry.rank);
    }
    for (size_t d = 0; d < ranges.size(); ++d) {
        auto const [first, last] = ranges[d];
        if (first > last) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: range [{}, {}) for dim {} of entry '{}' in '{}' is reversed", operation,
                                    first, last, d, name, path);
        }
        if (last > entry.dims[d]) {
            EINSUMS_THROW_EXCEPTION(std::out_of_range, "{}: range [{}, {}) for dim {} of entry '{}' in '{}' runs past the stored extent {}",
                                    operation, first, last, d, name, path, entry.dims[d]);
        }
    }
}

MemoryLayout dense_layout(std::vector<size_t> const &dims, size_t elem_size) {
    MemoryLayout layout;
    layout.dims      = dims;
    layout.elem_size = elem_size;
    layout.strides.resize(dims.size());
    size_t stride = 1;
    for (size_t d = 0; d < dims.size(); ++d) {
        layout.strides[d] = stride;
        stride *= dims[d];
    }
    layout.file_order = true;
    return layout;
}

StoredBox stored_box(TensorEntry const &entry, std::vector<std::pair<size_t, size_t>> const &ranges, MemoryLayout const &memory) {
    StoredBox box;
    if (!entry.permuted()) {
        box.dims.assign(entry.dims, entry.dims + entry.rank);
        box.ranges = ranges;
        box.layout = memory;
        return box;
    }
    std::vector<size_t> const order = entry.stored_order();
    box.layout.elem_size            = memory.elem_size;
    for (size_t const declared : order) {
        box.dims.push_back(entry.dims[declared]);
        box.ranges.push_back(ranges[declared]);
        box.layout.dims.push_back(memory.dims[declared]);
        box.layout.strides.push_back(memory.strides[declared]);
    }
    box.layout.file_order = is_file_order(box.layout.dims, box.layout.strides);
    return box;
}

std::vector<std::pair<size_t, size_t>> whole_box(TensorEntry const &entry) {
    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t d = 0; d < entry.rank; ++d) {
        ranges.emplace_back(0, entry.dims[d]);
    }
    return ranges;
}

bool is_file_order(std::vector<size_t> const &dims, std::vector<size_t> const &strides) {
    size_t expected = 1;
    for (size_t d = 0; d < dims.size(); ++d) {
        if (dims[d] > 1 && strides[d] != expected) {
            return false;
        }
        expected *= dims[d];
    }
    return true;
}

namespace {

/// Walk @p count elements in column-major order from linear index @p first, calling
/// @p visit(memory_offset_in_elements) for each.
template <typename Visit>
void walk_file_order(MemoryLayout const &layout, size_t first, size_t count, Visit &&visit) {
    if (count == 0) {
        return;
    }
    size_t const        rank = layout.dims.size();
    std::vector<size_t> index(rank);
    size_t              offset    = 0;
    size_t              remaining = first;
    for (size_t d = 0; d < rank; ++d) {
        index[d] = remaining % layout.dims[d];
        remaining /= layout.dims[d];
        offset += index[d] * layout.strides[d];
    }
    for (size_t n = 0; n < count; ++n) {
        visit(offset);
        for (size_t d = 0; d < rank; ++d) {
            if (++index[d] < layout.dims[d]) {
                offset += layout.strides[d];
                break;
            }
            offset -= (layout.dims[d] - 1) * layout.strides[d];
            index[d] = 0;
        }
    }
}

} // namespace

void gather_file_order(char *dst, char const *tensor, MemoryLayout const &layout, size_t first, size_t count) {
    size_t const es = layout.elem_size;
    walk_file_order(layout, first, count, [&](size_t offset) {
        std::memcpy(dst, tensor + offset * es, es);
        dst += es;
    });
}

void scatter_file_order(char *tensor, char const *src, MemoryLayout const &layout, size_t first, size_t count) {
    size_t const es = layout.elem_size;
    walk_file_order(layout, first, count, [&](size_t offset) {
        std::memcpy(tensor + offset * es, src, es);
        src += es;
    });
}

} // namespace detail

TensorFile::TensorFile(std::string path, Mode mode) : _path(std::move(path)), _mode(mode) {
    open();
}

TensorFile::TensorFile(std::string path, Hold hold) : _path(std::move(path)), _mode(Mode::ReadWrite), _hold(hold) {
    open();
}

void TensorFile::open() {
    // A file opened to be written anew is truncated once it is held, not as it is opened, so another
    // handle's uncommitted changes are never cut off under it.
    auto const open_mode = _mode == Mode::Read ? detail::OpenMode::Read : detail::OpenMode::ReadWrite;
    for (bool loaded = false; !loaded;) {
        _fd = detail::open_file(_path, open_mode);
        if (_fd < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: cannot open '{}': {}", _path, std::strerror(errno));
        }
        try {
            _identity = detail::file_identity(_fd);
            _lock     = std::make_unique<detail::FileLock>(_fd, _identity, _path);
            loaded    = load();
        } catch (...) {
            close_descriptor();
            throw;
        }
        if (!loaded) {
            close_descriptor();
        }
    }
}

bool TensorFile::load() {
    auto const file_size = [this] {
        struct stat st{};
        return ::fstat(_fd, &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
    };

    if (_hold == Hold::Shared) {
        _lock->lock_shared();
    } else if (_hold == Hold::Exclusive || _mode == Mode::Write || (_mode == Mode::ReadWrite && file_size() == 0)) {
        // Writing the first header is a change too: another handle may be about to do the same, and
        // may have done it by the time this one holds the file.
        _lock->lock_exclusive(detail::LockHolder::Operation);
    }
    bool const held = _hold == Hold::Shared || _lock->exclusive();
    // The file may have been replaced, as a compaction does, while this handle waited for it.
    if (held && detail::path_identity(_path) != _identity) {
        return false;
    }

    if (_mode == Mode::Write && detail::truncate_file(_fd, 0) != 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: cannot truncate '{}': {}", _path, std::strerror(errno));
    }
    if (_mode != Mode::Write && file_size() > 0) {
        read_settled_metadata();
    } else {
        // A new file, or an empty one: it holds a header once something is written to it.
        _header.init();
        _entries.clear();
        _committed.clear();
        _has_header = false;
        _dirty      = false;
        index_entries();
        if (_mode != Mode::Read && _hold != Hold::Shared) {
            _dirty = true;
            commit(false);
        }
    }
    if (_hold == Hold::None) {
        _lock->unlock_exclusive();
    }
    return true;
}

void TensorFile::read_settled_metadata() {
    // Damage is the same header failing twice: the second reading started after that header was in
    // place, so no commit was under way that would explain what does not match it.
    std::optional<FileHeader> failed;
    while (true) {
        try {
            read_metadata();
            return;
        } catch (std::runtime_error const &) {
            if (failed.has_value() && std::memcmp(&*failed, &_header, sizeof(FileHeader)) == 0) {
                throw;
            }
            failed = _header;
        }
    }
}

void TensorFile::close_descriptor() noexcept {
    _lock.reset();
    if (_fd >= 0) {
        detail::close_file(_fd);
        _fd = -1;
    }
}

void TensorFile::release_if_clean() noexcept {
    if (!_dirty && _hold == Hold::None && _lock) {
        _lock->unlock_exclusive();
    }
}

void TensorFile::abandon() noexcept {
    _dirty = false;
    close_descriptor();
}

// NOLINTNEXTLINE(bugprone-exception-escape): the commit's failure is caught; logging it cannot throw.
TensorFile::~TensorFile() {
    if (_fd < 0) {
        return;
    }
    try {
        commit(false);
    } catch (std::exception const &e) {
        EINSUMS_LOG_WARN("TensorFile: the changes to '{}' since its last commit were dropped: {}", _path, e.what());
    } catch (...) {
        EINSUMS_LOG_WARN("TensorFile: the changes to '{}' since its last commit were dropped", _path);
    }
    close_descriptor();
}

TensorFile::TensorFile(TensorFile &&other) noexcept
    : _path(std::move(other._path)), _mode(other._mode), _fd(std::exchange(other._fd, -1)), _header(other._header),
      _entries(std::move(other._entries)), _name_to_index(std::move(other._name_to_index)), _dirty(std::exchange(other._dirty, false)),
      _has_header(other._has_header), _committed(std::move(other._committed)), _identity(other._identity), _hold(other._hold),
      _lock(std::move(other._lock)), _grids(std::move(other._grids)) {
}

TensorFile &TensorFile::operator=(TensorFile &&other) noexcept {
    if (this != &other) {
        TensorFile const old(std::move(*this));
        _path          = std::move(other._path);
        _mode          = other._mode;
        _fd            = std::exchange(other._fd, -1);
        _header        = other._header;
        _entries       = std::move(other._entries);
        _name_to_index = std::move(other._name_to_index);
        _dirty         = std::exchange(other._dirty, false);
        _has_header    = other._has_header;
        _committed     = std::move(other._committed);
        _identity      = other._identity;
        _hold          = other._hold;
        _lock          = std::move(other._lock);
        _grids         = std::move(other._grids);
    }
    return *this;
}

namespace {
/// The most one pread or pwrite is asked to move. macOS rejects a request over INT_MAX bytes with
/// EINVAL, and the Windows shim narrows the count to a 32-bit DWORD, which turns a request of a
/// multiple of 4 GiB into a read of nothing; a merged slab run can be that long. The loops below
/// move the rest.
constexpr size_t kMaxIoBytes = size_t{1} << 30;
} // namespace

void TensorFile::write_at(uint64_t offset, void const *data, size_t bytes) {
    if (bytes == 0)
        return;
    auto  *ptr   = static_cast<char const *>(data);
    size_t total = 0;
    while (total < bytes) {
        size_t const chunk = std::min(bytes - total, kMaxIoBytes);
        if (!detail::file_call({.kind = detail::FileCall::Kind::Write, .offset = offset + total, .data = ptr + total, .bytes = chunk})) {
            total += chunk;
            continue;
        }
        detail::io_result_t const written =
            detail::pwrite_file(_fd, ptr + total, chunk, static_cast<detail::file_offset_t>(offset + total));
        if (written < 0) {
            if (errno == EINTR)
                continue;
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: pwrite failed at offset {}: {}", offset, std::strerror(errno));
        }
        total += static_cast<size_t>(written);
    }
}

void TensorFile::read_at(uint64_t offset, void *data, size_t bytes) const {
    if (bytes == 0)
        return;
    auto  *ptr   = static_cast<char *>(data);
    size_t total = 0;
    while (total < bytes) {
        detail::io_result_t const nread =
            detail::pread_file(_fd, ptr + total, std::min(bytes - total, kMaxIoBytes), static_cast<detail::file_offset_t>(offset + total));
        if (nread < 0) {
            if (errno == EINTR)
                continue;
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: pread failed at offset {}: {}", offset, std::strerror(errno));
        }
        if (nread == 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: unexpected EOF at offset {} (read {}/{})", offset + total, total,
                                    bytes);
        }
        total += static_cast<size_t>(nread);
    }
}

std::vector<size_t> TensorEntry::stored_order() const {
    std::vector<size_t> out(rank);
    if (!permuted()) {
        for (size_t s = 0; s < rank; ++s) {
            out[s] = s;
        }
        return out;
    }
    uint32_t const bits =
        static_cast<uint32_t>(order[0]) | (static_cast<uint32_t>(order[1]) << 8U) | (static_cast<uint32_t>(order[2]) << 16U);
    std::vector<bool> seen(rank, false);
    for (size_t s = 0; s < rank; ++s) {
        size_t const declared = (bits >> (3U * s)) & 0x7U;
        if (declared >= rank || seen[declared]) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                    "TensorFile: entry '{}' records a stored order that is not a permutation of its {} axes", get_name(),
                                    rank);
        }
        seen[declared] = true;
        out[s]         = declared;
    }
    return out;
}

void TensorEntry::set_stored_order(std::vector<size_t> const &stored) {
    std::vector<bool> seen(rank, false);
    bool              identity = true;
    uint32_t          bits     = 0;
    if (stored.size() != rank) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "TensorFile: a stored order for entry '{}' names {} axes, not its {}", get_name(),
                                stored.size(), rank);
    }
    for (size_t s = 0; s < stored.size(); ++s) {
        if (stored[s] >= rank || seen[stored[s]]) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "TensorFile: the stored order given for entry '{}' is not a permutation of its {} axes", get_name(),
                                    rank);
        }
        seen[stored[s]] = true;
        identity        = identity && stored[s] == s;
        bits |= static_cast<uint32_t>(stored[s]) << (3U * s);
    }
    if (identity) {
        bits = 0;
    }
    order[0] = static_cast<uint8_t>(bits & 0xFFU);
    order[1] = static_cast<uint8_t>((bits >> 8U) & 0xFFU);
    order[2] = static_cast<uint8_t>((bits >> 16U) & 0xFFU);
}

std::vector<size_t> TensorFile::stored_order(std::string_view name) const {
    return find_dense("TensorFile::stored_order", name).stored_order();
}

void TensorFile::set_stored_order(std::string_view name, std::vector<size_t> const &order) {
    auto const &entry = find_dense("TensorFile::set_stored_order", name);
    auto const  index = static_cast<size_t>(&entry - _entries.data());
    commit_change([&] { _entries[index].set_stored_order(order); });
}

namespace {

/// Merge @p extents, sorted by start, into disjoint ranges.
std::vector<std::pair<uint64_t, uint64_t>> merged(std::vector<std::pair<uint64_t, uint64_t>> extents) {
    std::ranges::sort(extents);
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (auto const &extent : extents) {
        if (!out.empty() && extent.first <= out.back().second) {
            out.back().second = std::max(out.back().second, extent.second);
        } else {
            out.push_back(extent);
        }
    }
    return out;
}

/// The extents a header and the table it names reach: the table and every non-empty region.
std::vector<std::pair<uint64_t, uint64_t>> reached_extents(FileHeader const &header, std::vector<TensorEntry> const &entries) {
    std::vector<std::pair<uint64_t, uint64_t>> extents;
    extents.reserve(entries.size() + 1);
    if (header.num_tensors != 0) {
        extents.emplace_back(header.entry_table_offset, header.entry_table_offset + uint64_t{header.num_tensors} * sizeof(TensorEntry));
    }
    for (auto const &entry : entries) {
        if (entry.data_size != 0) {
            extents.emplace_back(entry.data_offset, entry.data_offset + entry.data_size);
        }
    }
    return merged(std::move(extents));
}

/// Holds a file exclusively for its lifetime, or does nothing when its handle holds it already, so
/// that a commit inside a longer hold does not end it.
class CommitLock {
  public:
    explicit CommitLock(detail::FileLock &lock) : _lock(lock), _taken(lock.lock_exclusive(detail::LockHolder::Operation)) {}
    ~CommitLock() {
        if (_taken) {
            _lock.unlock_exclusive();
        }
    }

    CommitLock(CommitLock const &)            = delete;
    CommitLock &operator=(CommitLock const &) = delete;
    CommitLock(CommitLock &&)                 = delete;
    CommitLock &operator=(CommitLock &&)      = delete;

  private:
    detail::FileLock &_lock;
    bool              _taken;
};

} // namespace

std::vector<TensorFile::Extent> TensorFile::used_extents() const {
    std::vector<Extent> extents = _committed;
    for (auto const &entry : _entries) {
        if (entry.data_size != 0) {
            extents.emplace_back(entry.data_offset, entry.data_offset + entry.data_size);
        }
    }
    return merged(std::move(extents));
}

void TensorFile::require_current() const {
    if (_fd < 0 || _mode == Mode::Read) {
        return;
    }
    if (detail::path_identity(_path) != _identity) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "TensorFile: '{}' was replaced since this handle opened it, so it changes nothing more; reopen it", _path);
    }
    if (_has_header) {
        FileHeader on_disk{};
        read_at(0, &on_disk, sizeof(on_disk));
        if (on_disk.generation != _header.generation) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                    "TensorFile: another handle committed to '{}' since this one read it, so this one changes nothing "
                                    "more; make the changes through one handle, or reopen",
                                    _path);
        }
    }
}

uint64_t TensorFile::allocate(uint64_t bytes) const {
    // Space this handle thinks free may be another handle's to fill, so the file is this handle's
    // until the changes are committed; and it may hold what another has committed already.
    // A closed or read-only handle changes nothing, and its write reports that.
    bool const taken = _fd >= 0 && _mode != Mode::Read && _lock->lock_exclusive(detail::LockHolder::OpenHandle);
    try {
        require_current();
    } catch (...) {
        if (taken) {
            _lock->unlock_exclusive();
        }
        throw;
    }
    uint64_t cursor = _header.data_offset;
    for (auto const &[first, last] : used_extents()) {
        uint64_t const start = align_up(cursor, ETN_DATA_ALIGNMENT);
        if (bytes != 0 && start + bytes <= first) {
            return start;
        }
        cursor = std::max(cursor, last);
    }
    return align_up(cursor, ETN_DATA_ALIGNMENT);
}

void TensorFile::sync_to_disk() {
    if (detail::file_call({.kind = detail::FileCall::Kind::Sync, .offset = 0, .data = nullptr, .bytes = 0}) &&
        detail::sync_file(_fd) != 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: cannot sync '{}' to disk: {}", _path, std::strerror(errno));
    }
}

void TensorFile::commit(bool sync) {
    if (_fd < 0 || _mode == Mode::Read) {
        return;
    }
    if (!_dirty) {
        if (sync) {
            sync_to_disk();
        }
        return;
    }
    bool const do_sync = sync || config::get(option::IoSync);

    // The table goes into space the header on disk does not reach, so until the header names it
    // the file reads as the last commit left it. The lock keeps another handle from committing
    // between the check that this one is current and its header write.
    CommitLock const lock(*_lock);
    require_current();
    // An empty table sits where the data starts, which is inside the file however it is truncated.
    uint64_t const table_bytes  = _entries.size() * sizeof(TensorEntry);
    uint64_t const table_offset = table_bytes != 0 ? allocate(table_bytes) : _header.data_offset;
    write_at(table_offset, _entries.data(), table_bytes);
    if (do_sync) {
        sync_to_disk();
    }

    FileHeader next = _header;
    next.version = std::ranges::any_of(_entries, [](TensorEntry const &e) { return e.is_grid(); }) ? ETN_VERSION_TILED : ETN_VERSION_DENSE;
    next.num_tensors        = static_cast<uint32_t>(_entries.size());
    next.entry_table_offset = table_offset;
    next.table_crc          = detail::crc32c(_entries.data(), table_bytes);
    next.generation         = _header.generation + 1;
    auto reached            = reached_extents(next, _entries);
    next.total_size         = std::max<uint64_t>(next.data_offset, reached.empty() ? 0 : reached.back().second);
    next.header_crc         = detail::header_checksum(next);
    write_at(0, &next, sizeof(next));
    if (do_sync) {
        sync_to_disk();
    }
    _header     = next;
    _committed  = std::move(reached);
    _has_header = true;
    _dirty      = false;

    // Nothing past the last byte the header reaches is read again.
    struct stat st{};
    if (::fstat(_fd, &st) == 0 && std::cmp_greater(st.st_size, _header.total_size) &&
        detail::file_call({.kind = detail::FileCall::Kind::Truncate, .offset = _header.total_size, .data = nullptr, .bytes = 0})) {
        (void)detail::truncate_file(_fd, static_cast<detail::file_offset_t>(_header.total_size));
    }
    release_if_clean();
}

TensorFile::SlabWrite::SlabWrite(TensorFile const &file) {
    if (file._fd < 0 || file._mode == Mode::Read) {
        return; // The write itself reports this.
    }
    if (!file._lock->exclusive()) {
        file._lock->lock_shared();
        _lock = file._lock.get();
    }
    try {
        // Another handle may since have removed the entry and given its bytes to another.
        file.require_current();
    } catch (...) {
        if (_lock != nullptr) {
            _lock->unlock_shared();
        }
        throw;
    }
}

TensorFile::SlabWrite::~SlabWrite() {
    if (_lock != nullptr) {
        _lock->unlock_shared();
    }
}

void TensorFile::read_metadata() {
    struct stat st{};
    if (::fstat(_fd, &st) != 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: cannot stat '{}': {}", _path, std::strerror(errno));
    }
    auto const file_size = static_cast<uint64_t>(st.st_size);
    if (file_size < sizeof(FileHeader)) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: '{}' is damaged: it is {} bytes, shorter than an .etn header", _path,
                                file_size);
    }
    read_at(0, &_header, sizeof(FileHeader));
    if (!_header.is_valid()) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: '{}' is not a valid .etn file (bad magic or version)", _path);
    }
    bool const checksummed = _header.version >= ETN_VERSION_CHECKSUMS;
    if (checksummed && detail::header_checksum(_header) != _header.header_crc) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: '{}' is damaged: its header does not match the checksum it records",
                                _path);
    }

    uint64_t const table_bytes = uint64_t{_header.num_tensors} * sizeof(TensorEntry);
    if (_header.data_offset < sizeof(FileHeader) || _header.entry_table_offset < sizeof(FileHeader) ||
        _header.entry_table_offset > file_size || table_bytes > file_size - _header.entry_table_offset) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "TensorFile: '{}' is damaged: its entry table of {} records at offset {} runs past the end of the file ({} "
                                "bytes)",
                                _path, _header.num_tensors, _header.entry_table_offset, file_size);
    }
    _entries.resize(_header.num_tensors);
    read_at(_header.entry_table_offset, _entries.data(), table_bytes);
    if (checksummed && detail::crc32c(_entries.data(), table_bytes) != _header.table_crc) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "TensorFile: '{}' is damaged: its entry table does not match the checksum its header records", _path);
    }

    for (auto const &entry : _entries) {
        if (entry.kind > static_cast<uint8_t>(EntryKind::Tile) || (entry.kind != 0 && _header.version < ETN_VERSION_TILED)) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: entry '{}' in '{}' is damaged: kind {} in a version {} file",
                                    entry.get_name(), _path, entry.kind, _header.version);
        }
        detail::check_entry_type(_path, "TensorFile", entry, static_cast<DType>(entry.dtype), std::nullopt);
        (void)entry.stored_order();
        if (entry.data_size != 0 &&
            (entry.data_offset < _header.data_offset || entry.data_offset > file_size || entry.data_size > file_size - entry.data_offset)) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                    "TensorFile: entry '{}' in '{}' is damaged: its {} bytes at offset {} run past the end of the file ({} "
                                    "bytes)",
                                    entry.get_name(), _path, entry.data_size, entry.data_offset, file_size);
        }
    }

    // A writer before entries were replaced appended a rewritten entry beside the old one. Keep only
    // the last record of each name and owning rank, which is the one lookups always found; the next
    // commit drops the rest.
    std::vector<TensorEntry>                   kept;
    std::set<std::pair<std::string, uint32_t>> seen;
    kept.reserve(_entries.size());
    for (auto const &entry : std::ranges::reverse_view(_entries)) {
        if (seen.emplace(entry.get_name(), entry.owning_rank).second) {
            kept.push_back(entry);
        }
    }
    std::ranges::reverse(kept);
    bool const dropped = kept.size() != _entries.size();
    _entries           = std::move(kept);

    // No two of the rest share a byte, nor any of them the table: a writer would fill one with
    // another's elements.
    std::vector<std::pair<Extent, std::string>> regions;
    regions.reserve(_entries.size() + 1);
    if (_header.num_tensors != 0) {
        regions.push_back({{_header.entry_table_offset, _header.entry_table_offset + table_bytes}, "the entry table"});
    }
    for (auto const &entry : _entries) {
        if (entry.data_size != 0) {
            regions.push_back({{entry.data_offset, entry.data_offset + entry.data_size}, fmt::format("entry '{}'", entry.get_name())});
        }
    }
    std::ranges::sort(regions);
    for (size_t i = 1; i < regions.size(); ++i) {
        if (regions[i].first.first < regions[i - 1].first.second) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: '{}' is damaged: {} and {} share bytes", _path, regions[i - 1].second,
                                    regions[i].second);
        }
    }

    try {
        index_entries();
    } catch (std::invalid_argument const &e) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: '{}' is damaged: {}", _path, e.what());
    }
    _committed  = reached_extents(_header, _entries);
    _has_header = true;
    _dirty      = dropped;
}

size_t TensorFile::add_entry(TensorEntry entry) {
    size_t const idx                 = _entries.size();
    _name_to_index[entry.get_name()] = idx;
    _entries.push_back(entry);
    return idx;
}

void TensorFile::restore(TableState state) {
    _entries = std::move(state.entries);
    _dirty   = state.dirty;
    index_entries();
    release_if_clean();
}

void TensorFile::commit_change(std::function<void()> const &change) {
    auto saved = table_state();
    try {
        change();
        index_entries();
        _dirty = true;
        commit(false);
    } catch (...) {
        restore(std::move(saved));
        throw;
    }
}

void TensorFile::index_entries() {
    _name_to_index.clear();
    for (size_t i = 0; i < _entries.size(); i++) {
        _name_to_index[_entries[i].get_name()] = i;
    }
    classify_tiles();
}

void TensorFile::require_writable(std::string_view operation) const {
    if (_mode == Mode::Read) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: '{}' is open for reading only", operation, _path);
    }
}

namespace {

/// Where each name of @p group, the names that move with @p from, goes when @p from becomes @p to:
/// @p from itself to @p to, and each tile of it to the same tile of @p to.
std::map<std::string, std::string> moved_names(std::string_view from, std::string_view to, std::vector<std::string> const &group) {
    std::map<std::string, std::string> out;
    for (auto const &name : group) {
        if (name == from) {
            out.emplace(name, std::string(to));
        } else if (auto const tile = detail::parse_tile_name(name); tile.has_value()) {
            out.emplace(name, detail::tile_entry_name(to, tile->second));
        }
    }
    return out;
}

} // namespace

void TensorFile::rename(std::string_view old_name, std::string_view new_name) {
    require_writable("TensorFile::rename");
    (void)find_entry(old_name);
    detail::check_entry_name(_path, "TensorFile::rename", new_name);
    if (old_name == new_name) {
        return;
    }
    if (contains(new_name)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "TensorFile::rename: '{}' already holds an entry named '{}'; swap the two instead",
                                _path, new_name);
    }
    // A tiled tensor moves with its tiles, each to the tile name under the new name.
    auto const moves = moved_names(old_name, new_name, group_of(old_name));
    for (auto const &[from, to] : moves) {
        detail::check_entry_name(_path, "TensorFile::rename", to);
        if (from != old_name && contains(to)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "TensorFile::rename: '{}' already holds an entry named '{}'", _path, to);
        }
    }
    if (is_tiled(old_name)) {
        check_no_stray_tiles("TensorFile::rename", new_name, group_of(old_name));
    }
    commit_change([&] {
        for (auto &entry : _entries) {
            if (auto const it = moves.find(entry.get_name()); it != moves.end()) {
                entry.set_name(it->second);
            }
        }
    });
}

// NOLINTNEXTLINE(bugprone-exception-escape): an entry operation that commits to a file, not a value swap.
void TensorFile::swap(std::string_view first, std::string_view second) {
    require_writable("TensorFile::swap");
    (void)find_entry(first);
    (void)find_entry(second);
    if (first == second) {
        return;
    }
    // Each name moves with its tiles when it is tiled.
    auto const first_group  = group_of(first);
    auto const second_group = group_of(second);
    auto       moves        = moved_names(first, second, first_group);
    moves.merge(moved_names(second, first, second_group));
    std::vector<std::string> moving = first_group;
    moving.insert(moving.end(), second_group.begin(), second_group.end());
    for (auto const &[from, to] : moves) {
        detail::check_entry_name(_path, "TensorFile::swap", to);
    }
    if (is_tiled(first)) {
        check_no_stray_tiles("TensorFile::swap", second, moving);
    }
    if (is_tiled(second)) {
        check_no_stray_tiles("TensorFile::swap", first, moving);
    }
    commit_change([&] {
        for (auto &entry : _entries) {
            if (auto const it = moves.find(entry.get_name()); it != moves.end()) {
                entry.set_name(it->second);
            }
        }
    });
}

namespace {

/// The buffer a copy moves elements through: @p asked bytes, or the work buffer when zero.
size_t copy_buffer_bytes(size_t asked) {
    return asked != 0 ? asked : einsums::detail::Einsums_BufferAllocator_vars::get_singleton().get_work_buffer_size();
}

} // namespace

void TensorFile::copy_elements(TensorFile const &source, TensorEntry const &from, TensorEntry const &to, size_t buffer_bytes) {
    auto const   dtype  = static_cast<DType>(from.dtype);
    size_t const elem   = dtype_size(dtype);
    size_t const budget = std::max(copy_buffer_bytes(buffer_bytes), elem);
    if (from.data_size == 0) {
        return;
    }
    std::vector<size_t> const dims(from.dims, from.dims + from.rank);
    std::vector<size_t> const order = from.stored_order();
    if (order == to.stored_order()) {
        // The same layout: the data regions are the same bytes, moved as runs of the file.
        std::vector<std::byte> buffer(static_cast<size_t>(std::min<uint64_t>(budget, from.data_size)));
        for (uint64_t done = 0; done < from.data_size; done += buffer.size()) {
            size_t const bytes = static_cast<size_t>(std::min<uint64_t>(buffer.size(), from.data_size - done));
            source.read_at(from.data_offset + done, buffer.data(), bytes);
            write_at(to.data_offset + done, buffer.data(), bytes);
        }
        return;
    }

    // Boxes cut along the source's order: the axes it stores fastest whole while they fit, the next
    // in blocks, and the rest one index at a time, so each read is long runs.
    size_t const rank  = dims.size();
    size_t const limit = budget / elem;
    size_t       run   = 1;
    size_t       whole = 0;
    while (whole < rank && run * dims[order[whole]] <= limit) {
        run *= dims[order[whole]];
        ++whole;
    }
    size_t const block = whole < rank ? limit / run : 1;

    std::vector<std::pair<size_t, size_t>> ranges(rank);
    std::vector<size_t>                    at(rank, 0);
    for (size_t s = 0; s < whole; ++s) {
        ranges[order[s]] = {0, dims[order[s]]};
    }
    std::vector<std::byte> buffer(run * block * elem);
    for (bool more = true; more;) {
        for (size_t s = whole; s < rank; ++s) {
            size_t const step = s == whole ? block : 1;
            ranges[order[s]]  = {at[s], std::min(at[s] + step, dims[order[s]])};
        }
        source.read_entry_slab(from, buffer.data(), ranges);
        write_entry_slab(to, buffer.data(), ranges);

        more = false;
        for (size_t s = whole; s < rank; ++s) {
            at[s] += s == whole ? block : 1;
            if (at[s] < dims[order[s]]) {
                more = true;
                break;
            }
            at[s] = 0;
        }
    }
}

void TensorFile::copy(TensorFile const &source, std::string_view source_name, std::string_view name, size_t buffer_bytes) {
    require_writable("TensorFile::copy");
    // By value: placing the destination may move the records of this file, which may be the source.
    TensorEntry const from  = source.find_entry(source_name);
    auto const        dtype = static_cast<DType>(from.dtype);
    detail::check_entry_type(source._path, "TensorFile::copy", from, dtype, std::nullopt);
    if (&source == this && source_name == name) {
        return;
    }
    if (from.is_grid()) {
        copy_tiled(source, from, source_name, name, buffer_bytes);
        return;
    }
    if (contains(name) && find_entry(name).is_grid()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "TensorFile::copy: entry '{}' of '{}' is dense, and entry '{}' of '{}' is tiled; a copy never changes an "
                                "entry's shape or type",
                                source_name, source._path, name, _path);
    }

    std::vector<size_t> const dims(from.dims, from.dims + from.rank);
    if (contains(name)) {
        TensorEntry const &existing = find_entry(name);
        if (existing.dtype != from.dtype || existing.rank != from.rank || !std::equal(dims.begin(), dims.end(), existing.dims)) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "TensorFile::copy: entry '{}' of '{}' holds {} elements of extents {}, and entry '{}' of '{}' holds {} "
                                    "elements of extents {}; a copy never changes an entry's shape or type",
                                    source_name, source._path, dtype_name(dtype), dims, name, _path,
                                    dtype_name(static_cast<DType>(existing.dtype)),
                                    std::vector<size_t>(existing.dims, existing.dims + existing.rank));
        }
    }

    auto saved = table_state();
    try {
        bool const   existed = contains(name);
        TensorEntry &placed  = place_entry("TensorFile::copy", name, dtype, dims, ETN_ALL_RANKS);
        if (!existed) {
            placed.set_stored_order(from.stored_order());
        }
        TensorEntry const to = placed;
        copy_elements(source, from, to, buffer_bytes);
        commit(false);
    } catch (...) {
        restore(std::move(saved));
        throw;
    }
}

void TensorFile::replace(std::string_view source, std::string_view target) {
    replace(std::vector<std::pair<std::string, std::string>>{{std::string(source), std::string(target)}});
}

void TensorFile::replace(std::vector<std::pair<std::string, std::string>> const &moves) {
    require_writable("TensorFile::replace");
    std::vector<std::pair<std::string, std::string>> changes;
    std::set<std::string>                            named;
    for (auto const &[source, target] : moves) {
        (void)find_entry(source);
        detail::check_entry_name(_path, "TensorFile::replace", target);
        if (source == target) {
            continue;
        }
        for (std::string const &name : {source, target}) {
            if (!named.insert(name).second) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                        "TensorFile::replace: '{}': '{}' is named by more than one replacement, whose outcome would then "
                                        "depend on the order they were made in",
                                        _path, name);
            }
        }
        changes.emplace_back(source, target);
    }
    if (changes.empty()) {
        return;
    }
    // Each source moves with its tiles when it is tiled, and each target is dropped with its tiles.
    std::map<std::string, std::string> renames;
    std::set<std::string>              dropped;
    for (auto const &[source, target] : changes) {
        auto const source_group = group_of(source);
        renames.merge(moved_names(source, target, source_group));
        if (contains(target)) {
            for (auto &name : group_of(target)) {
                dropped.insert(std::move(name));
            }
        }
        if (is_tiled(source)) {
            std::vector<std::string> moving = source_group;
            moving.insert(moving.end(), dropped.begin(), dropped.end());
            check_no_stray_tiles("TensorFile::replace", target, moving);
        }
    }
    for (auto const &[from, to] : renames) {
        detail::check_entry_name(_path, "TensorFile::replace", to);
        dropped.erase(from);
    }
    commit_change([&] {
        std::erase_if(_entries, [&](TensorEntry const &entry) { return dropped.contains(entry.get_name()); });
        for (auto &entry : _entries) {
            if (auto const it = renames.find(entry.get_name()); it != renames.end()) {
                entry.set_name(it->second);
            }
        }
    });
}

void TensorFile::remove(std::string_view name) {
    require_writable("TensorFile::remove");
    (void)find_entry(name);
    // A tiled tensor goes with its tiles.
    std::set<std::string> const names = [&] {
        auto group = group_of(name);
        return std::set<std::string>(group.begin(), group.end());
    }();
    commit_change([&] { std::erase_if(_entries, [&](TensorEntry const &entry) { return names.contains(entry.get_name()); }); });
}

void TensorFile::restage(std::string_view name, std::vector<size_t> const &order, size_t buffer_bytes) {
    require_writable("TensorFile::restage");
    TensorEntry const old = find_dense("TensorFile::restage", name);
    detail::check_entry_type(_path, "TensorFile::restage", old, static_cast<DType>(old.dtype), std::nullopt);
    TensorEntry next = old;
    next.set_stored_order(order);
    if (next.stored_order() == old.stored_order()) {
        return;
    }

    auto saved = table_state();
    try {
        next.data_offset = allocate(next.data_size);
        copy_elements(*this, old, next, buffer_bytes);
        _entries[_name_to_index.at(std::string(name))] = next;
        _dirty                                         = true;
        commit(false);
    } catch (...) {
        restore(std::move(saved));
        throw;
    }
}

void TensorFile::write_compacted(std::string const &packed_path, size_t buffer_bytes) {
    std::error_code ec;
    std::filesystem::remove(packed_path, ec);
    TensorFile packed(packed_path, Mode::Write);
    packed._header.flags     = _header.flags;
    packed._header.num_ranks = _header.num_ranks;
    for (auto const &entry : _entries) {
        TensorEntry moved = entry;
        moved.data_offset = packed.allocate(moved.data_size);
        packed._entries.push_back(moved);
        packed.copy_elements(*this, entry, moved, buffer_bytes);
    }
    packed.index_entries();
    packed._dirty = true;
    packed.commit(true);
    packed.close();
}

void TensorFile::compact(size_t buffer_bytes) {
    require_writable("TensorFile::compact");
    commit(false);
    std::string const packed_path = _path + ".compact";
    // Held until the compacted file has the path: what another handle committed to this file after
    // it was copied would be lost with it. Closing the file lets go of it.
    if (_lock) {
        _lock->lock_exclusive(detail::LockHolder::Operation);
    }
    try {
        require_current();
        write_compacted(packed_path, buffer_bytes);
    } catch (...) {
        release_if_clean();
        throw;
    }

    std::error_code ec;
    if (detail::file_call({.kind = detail::FileCall::Kind::Rename, .offset = 0, .data = nullptr, .bytes = 0})) {
        ec = detail::replace_file(packed_path, _path);
#if defined(EINSUMS_WINDOWS)
        if (ec) {
            // A file system without POSIX renames replaces only a file nobody has open.
            close_descriptor();
            ec = detail::replace_file(packed_path, _path);
        }
#endif
    }
    if (!ec) {
        auto const directory = std::filesystem::absolute(_path).parent_path().string();
        if (detail::file_call({.kind = detail::FileCall::Kind::Sync, .offset = 0, .data = nullptr, .bytes = 0})) {
            (void)detail::sync_directory(directory);
        }
    }
    // This handle holds nothing uncommitted, so it closes without writing and reopens on whichever
    // file now has the path.
    close_descriptor();
    open();
    if (ec) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile::compact: cannot replace '{}' with its compacted copy: {}", _path,
                                ec.message());
    }
}

size_t TensorFile::unused_bytes() const {
    struct stat st{};
    if (_fd < 0 || ::fstat(_fd, &st) != 0) {
        return 0;
    }
    uint64_t used = sizeof(FileHeader);
    for (auto const &[first, last] : _committed) {
        used += last - first;
    }
    auto const size = static_cast<uint64_t>(st.st_size);
    return size > used ? static_cast<size_t>(size - used) : 0;
}

TensorEntry &TensorFile::place_entry(std::string_view operation, std::string_view name, DType dtype, std::vector<size_t> const &dims,
                                     uint32_t owning_rank) {
    detail::check_entry_name(_path, operation, name);

    // A dense write over a tiled tensor replaces it, so its tiles go.
    bool const replaces_grid = contains(name) && find_entry(name).is_grid();
    if (replaces_grid) {
        auto const                  group = group_of(name);
        std::set<std::string> const tiles(std::next(group.begin()), group.end());
        std::erase_if(_entries, [&](TensorEntry const &existing) { return tiles.contains(existing.get_name()); });
        index_entries();
    }

    TensorEntry entry;
    entry.init();
    entry.set_name(name);
    entry.dtype       = static_cast<uint8_t>(dtype);
    entry.rank        = static_cast<uint8_t>(dims.size());
    uint64_t elements = 1;
    for (size_t d = 0; d < dims.size(); ++d) {
        entry.dims[d] = dims[d];
        elements *= dims[d];
    }
    entry.data_size   = elements * dtype_size(dtype);
    entry.owning_rank = owning_rank;
    // A new region, never the replaced entry's: until the commit that drops that region, the
    // header on disk still reaches it.
    // An entry of no elements takes no space, and still takes the file, as its record is a change.
    uint64_t const place = allocate(entry.data_size);
    entry.data_offset    = entry.data_size != 0 ? place : _header.data_offset;

    auto const same = std::ranges::find_if(
        _entries, [&](TensorEntry const &existing) { return existing.get_name() == name && existing.owning_rank == owning_rank; });
    _dirty = true;
    if (same != _entries.end()) {
        if (!replaces_grid && static_cast<DType>(same->dtype) == dtype && same->rank == dims.size() &&
            std::equal(dims.begin(), dims.end(), same->dims)) {
            entry.set_stored_order(same->stored_order());
        }
        *same = entry;
        if (replaces_grid) {
            index_entries();
        } else {
            classify_entry(*same);
        }
        return *same;
    }
    TensorEntry &placed = _entries[add_entry(entry)];
    classify_entry(placed);
    return placed;
}

TensorEntry const &TensorFile::find_entry(std::string_view name) const {
    auto const it = _name_to_index.find(std::string(name));
    if (it == _name_to_index.end()) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: tensor '{}' not found in '{}'", name, _path);
    }
    // An entry of rank above the maximum was written by a writer that did not refuse it, and its
    // extents past the maximum overwrote the fields after them; nothing in it can be trusted.
    if (TensorEntry const &entry = _entries[it->second]; entry.rank > ETN_MAX_RANK) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: entry '{}' in '{}' is damaged: stored rank {} exceeds the maximum {}",
                                name, _path, entry.rank, ETN_MAX_RANK);
    }
    return _entries[it->second];
}

namespace {
/// An element of @p Bytes bytes, for walking a slab when only the element SIZE matters.
template <size_t Bytes>
struct RawElement {
    std::array<std::byte, Bytes> bytes;
};
} // namespace

void TensorFile::read_slab(std::string_view name, void *destination, std::vector<std::pair<size_t, size_t>> const &ranges) const {
    read_entry_slab(find_dense("TensorFile::read_slab", name), destination, ranges);
}

void TensorFile::read_entry_slab(TensorEntry const &entry, void *destination, std::vector<std::pair<size_t, size_t>> const &ranges) const {
    detail::check_slab_ranges(_path, "TensorFile::read_slab", entry, ranges);

    // The destination holds the slab densely in the entry's declared order, which the walk restates
    // in its stored order; an entry stored as declared is read straight into it.
    size_t const        size = dtype_size(static_cast<DType>(entry.dtype));
    std::vector<size_t> extents;
    for (auto const &[first, last] : ranges) {
        extents.push_back(last - first);
    }
    auto const  box   = detail::stored_box(entry, ranges, detail::dense_layout(extents, size));
    auto *const dst   = static_cast<char *>(destination);
    auto const  visit = [&](uint64_t file_off, size_t dst_off, size_t bytes) {
        detail::read_elements(reader(), file_off, dst, box.layout, dst_off / size, bytes / size);
    };

    switch (size) {
    case 4:
        detail::walk_slab<RawElement<4>>(entry.data_offset, box.dims, box.ranges, visit);
        break;
    case 8:
        detail::walk_slab<RawElement<8>>(entry.data_offset, box.dims, box.ranges, visit);
        break;
    case 16:
        detail::walk_slab<RawElement<16>>(entry.data_offset, box.dims, box.ranges, visit);
        break;
    default:
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "TensorFile::read_slab: entry '{}' in '{}' has elements of {} bytes, which is not a size "
                                "this reads",
                                entry.get_name(), _path, size);
    }
}

void TensorFile::write_slab(std::string_view name, void const *source, std::vector<std::pair<size_t, size_t>> const &ranges) {
    write_entry_slab(find_dense("TensorFile::write_slab", name), source, ranges);
}

void TensorFile::write_entry_slab(TensorEntry const &entry, void const *source, std::vector<std::pair<size_t, size_t>> const &ranges) {
    detail::check_slab_ranges(_path, "TensorFile::write_slab", entry, ranges);
    SlabWrite const writing(*this);

    size_t const        size = dtype_size(static_cast<DType>(entry.dtype));
    std::vector<size_t> extents;
    for (auto const &[first, last] : ranges) {
        extents.push_back(last - first);
    }
    auto const        box   = detail::stored_box(entry, ranges, detail::dense_layout(extents, size));
    auto const *const src   = static_cast<char const *>(source);
    auto const        visit = [&](uint64_t file_off, size_t src_off, size_t bytes) {
        detail::write_elements(writer(), file_off, src, box.layout, src_off / size, bytes / size);
    };

    switch (size) {
    case 4:
        detail::walk_slab<RawElement<4>>(entry.data_offset, box.dims, box.ranges, visit);
        break;
    case 8:
        detail::walk_slab<RawElement<8>>(entry.data_offset, box.dims, box.ranges, visit);
        break;
    case 16:
        detail::walk_slab<RawElement<16>>(entry.data_offset, box.dims, box.ranges, visit);
        break;
    default:
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "TensorFile::write_slab: entry '{}' in '{}' has elements of {} bytes, which is not a size "
                                "this writes",
                                entry.get_name(), _path, size);
    }
}

// ── Tiled tensors ────────────────────────────────────────────────────

TensorEntry const &TensorFile::find_dense(std::string_view operation, std::string_view name) const {
    TensorEntry const &entry = find_entry(name);
    if (entry.is_grid()) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "{}: '{}' in '{}' is a tiled tensor; read it into a TiledRuntimeTensor, or one tile of it by the tile's name", operation, name,
            _path);
    }
    return entry;
}

TensorEntry const &TensorFile::find_grid(std::string_view operation, std::string_view name) const {
    if (!contains(name)) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: tensor '{}' not found in '{}'", operation, name, _path);
    }
    TensorEntry const &entry = find_entry(name);
    if (!entry.is_grid()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: '{}' in '{}' is not a tiled tensor", operation, name, _path);
    }
    return entry;
}

std::vector<std::vector<int>> TensorFile::grid_of(TensorEntry const &grid) const {
    auto const damaged = [&](std::string const &why) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: the grid of tiled tensor '{}' in '{}' is damaged: {}", grid.get_name(),
                                _path, why);
    };
    size_t const rank = grid.rank;
    if (grid.data_size % sizeof(int64_t) != 0 || grid.data_size < rank * sizeof(int64_t)) {
        damaged(fmt::format("its {} bytes are not a count of tiles for each of its {} axes", grid.data_size, rank));
    }
    std::vector<int64_t> words(grid.data_size / sizeof(int64_t));
    if (!words.empty()) {
        read_at(grid.data_offset, words.data(), grid.data_size);
    }
    size_t expected = rank;
    for (size_t d = 0; d < rank; ++d) {
        if (words[d] < 0 || std::cmp_greater(words[d], std::numeric_limits<int>::max())) {
            damaged(fmt::format("axis {} has {} tiles", d, words[d]));
        }
        expected += static_cast<size_t>(words[d]);
    }
    if (expected != words.size()) {
        damaged(fmt::format("it counts {} words of tile sizes and holds {}", expected - rank, words.size() - rank));
    }
    std::vector<std::vector<int>> sizes(rank);
    size_t                        at = rank;
    for (size_t d = 0; d < rank; ++d) {
        uint64_t extent = 0;
        for (int64_t t = 0; t < words[d]; ++t, ++at) {
            if (words[at] < 0 || std::cmp_greater(words[at], std::numeric_limits<int>::max())) {
                damaged(fmt::format("a tile on axis {} is {} long", d, words[at]));
            }
            sizes[d].push_back(static_cast<int>(words[at]));
            extent += static_cast<uint64_t>(words[at]);
        }
        if (extent != grid.dims[d]) {
            damaged(fmt::format("its tiles on axis {} add to {}, not its extent {}", d, extent, grid.dims[d]));
        }
    }
    return sizes;
}

std::vector<size_t> TensorFile::tile_dims(std::string_view operation, std::string_view name, std::vector<int> const &coords) const {
    TensorEntry const &grid  = find_grid(operation, name);
    auto const        &sizes = _grids.at(grid.get_name()).sizes;
    if (coords.size() != sizes.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: tiled tensor '{}' in '{}' has rank {}, and the coordinates {} name {} axes",
                                operation, name, _path, sizes.size(), detail::tile_entry_name("", coords), coords.size());
    }
    std::vector<size_t> dims(coords.size());
    for (size_t d = 0; d < coords.size(); ++d) {
        if (coords[d] < 0 || std::cmp_greater_equal(coords[d], sizes[d].size())) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "{}: tiled tensor '{}' in '{}' has {} tiles on axis {}, and the coordinates {} name tile {}", operation,
                                    name, _path, sizes[d].size(), d, detail::tile_entry_name("", coords), coords[d]);
        }
        dims[d] = static_cast<size_t>(sizes[d][static_cast<size_t>(coords[d])]);
    }
    return dims;
}

void TensorFile::check_tile_shape(std::string_view operation, std::string_view name, std::vector<int> const &coords,
                                  std::vector<size_t> const &have) const {
    if (auto const dims = tile_dims(operation, name, coords); have != dims) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: the tile of '{}' at {} in '{}' is [{}], and the tensor is [{}]", operation,
                                name, detail::tile_entry_name("", coords), _path, fmt::join(dims, ","), fmt::join(have, ","));
    }
}

TensorEntry const &TensorFile::find_tile(std::string_view operation, std::string_view name, std::vector<int> const &coords) const {
    (void)tile_dims(operation, name, coords);
    std::string const tile = detail::tile_entry_name(name, coords);
    if (!contains(tile)) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "{}: tiled tensor '{}' in '{}' stores no tile at {}, which is zero", operation, name,
                                _path, detail::tile_entry_name("", coords));
    }
    return find_entry(tile);
}

std::vector<std::string> TensorFile::group_of(std::string_view name) const {
    std::vector<std::string> group{std::string(name)};
    if (!contains(name) || !find_entry(name).is_grid()) {
        return group;
    }
    for (auto const &entry : _entries) {
        if (entry.entry_kind() == EntryKind::Tile) {
            if (auto const tile = detail::parse_tile_name(entry.get_name()); tile.has_value() && tile->first == name) {
                group.push_back(entry.get_name());
            }
        }
    }
    return group;
}

void TensorFile::check_no_stray_tiles(std::string_view operation, std::string_view name, std::vector<std::string> const &moving) const {
    for (auto const &entry : _entries) {
        std::string const entry_name = entry.get_name();
        if (auto const tile = detail::parse_tile_name(entry_name);
            tile.has_value() && tile->first == name && std::ranges::find(moving, entry_name) == moving.end()) {
            EINSUMS_THROW_EXCEPTION(
                std::invalid_argument,
                "{}: '{}' already holds an entry named '{}', which would be read as a tile of tiled tensor '{}'; rename or "
                "remove it first",
                operation, _path, entry_name, name);
        }
    }
}

void TensorFile::place_grid(std::string_view operation, std::string_view name, DType dtype,
                            std::vector<std::vector<int>> const &tile_sizes) {
    require_writable(operation);
    detail::check_entry_name(_path, operation, name);
    detail::check_writable_rank(_path, operation, name, tile_sizes.size());
    std::vector<int64_t> words;
    words.reserve(tile_sizes.size());
    for (auto const &axis : tile_sizes) {
        words.push_back(static_cast<int64_t>(axis.size()));
    }
    TensorEntry grid;
    grid.init();
    grid.set_name(name);
    grid.dtype = static_cast<uint8_t>(dtype);
    grid.rank  = static_cast<uint8_t>(tile_sizes.size());
    grid.kind  = static_cast<uint8_t>(EntryKind::TiledGrid);
    for (size_t d = 0; d < tile_sizes.size(); ++d) {
        uint64_t extent = 0;
        for (int const size : tile_sizes[d]) {
            if (size < 0) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: tiled tensor '{}' has a tile {} long on axis {}", operation, name, size,
                                        d);
            }
            words.push_back(size);
            extent += static_cast<uint64_t>(size);
        }
        grid.dims[d] = extent;
    }

    // Whatever the name held goes, its tiles too; an unrelated entry with a tile's name is refused.
    auto const group = group_of(name);
    check_no_stray_tiles(operation, name, group);
    std::set<std::string> const replaced(group.begin(), group.end());
    std::erase_if(_entries, [&](TensorEntry const &entry) { return replaced.contains(entry.get_name()); });

    grid.data_size   = words.size() * sizeof(int64_t);
    grid.data_offset = allocate(grid.data_size);
    write_at(grid.data_offset, words.data(), grid.data_size);
    _entries.push_back(grid);
    _dirty = true;
    index_entries();
}

TensorEntry &TensorFile::place_tile(std::string_view operation, std::string_view name, std::vector<int> const &coords, DType dtype) {
    auto const dims = tile_dims(operation, name, coords);
    if (auto const grid_dtype = _grids.at(std::string(name)).dtype; grid_dtype != dtype) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: tiled tensor '{}' in '{}' holds {} data, but the tile holds {}", operation,
                                name, _path, dtype_name(grid_dtype), dtype_name(dtype));
    }
    return place_entry(operation, detail::tile_entry_name(name, coords), dtype, dims, ETN_ALL_RANKS);
}

void TensorFile::classify_entry(TensorEntry &entry) const {
    if (entry.is_grid()) {
        return;
    }
    entry.kind       = static_cast<uint8_t>(EntryKind::Dense);
    auto const tile  = detail::parse_tile_name(entry.get_name());
    auto const owner = tile.has_value() ? _grids.find(tile->first) : _grids.end();
    if (owner == _grids.end()) {
        return;
    }
    auto const &[coords_owner, coords] = *tile;
    auto const &sizes                  = owner->second.sizes;
    bool        inside                 = coords.size() == sizes.size();
    for (size_t d = 0; inside && d < coords.size(); ++d) {
        inside = std::cmp_less(coords[d], sizes[d].size());
    }
    if (!inside) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "TensorFile: entry '{}' in '{}' has the form of a tile name of tiled tensor '{}', whose grid has no tile there",
            entry.get_name(), _path, owner->first);
    }
    std::vector<size_t> want(coords.size());
    for (size_t d = 0; d < coords.size(); ++d) {
        want[d] = static_cast<size_t>(sizes[d][static_cast<size_t>(coords[d])]);
    }
    std::vector<size_t> const have(entry.dims, entry.dims + entry.rank);
    if (have != want || static_cast<DType>(entry.dtype) != owner->second.dtype) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "TensorFile: entry '{}' in '{}' has the name of a tile of tiled tensor '{}', which holds [{}] {} elements, "
                                "and it holds [{}] {} elements",
                                entry.get_name(), _path, owner->first, fmt::join(want, ","), dtype_name(owner->second.dtype),
                                fmt::join(have, ","), dtype_name(static_cast<DType>(entry.dtype)));
    }
    entry.kind = static_cast<uint8_t>(EntryKind::Tile);
}

void TensorFile::classify_tiles() {
    _grids.clear();
    for (auto const &entry : _entries) {
        if (entry.is_grid()) {
            _grids.emplace(entry.get_name(), GridInfo{.dtype = static_cast<DType>(entry.dtype), .sizes = grid_of(entry)});
        }
    }
    for (auto &entry : _entries) {
        classify_entry(entry);
    }
}

void TensorFile::copy_tiled(TensorFile const &source, TensorEntry const &grid, std::string_view source_name, std::string_view name,
                            size_t buffer_bytes) {
    auto const dtype = static_cast<DType>(grid.dtype);
    auto const sizes = source.grid_of(grid);
    if (contains(name)) {
        TensorEntry const &existing = find_entry(name);
        if (!existing.is_grid() || existing.dtype != grid.dtype || _grids.at(std::string(name)).sizes != sizes) {
            EINSUMS_THROW_EXCEPTION(
                std::invalid_argument,
                "TensorFile::copy: entry '{}' of '{}' is a tiled tensor of {} elements, and entry '{}' of '{}' is not one "
                "with its grid; a copy never changes an entry's shape or type",
                source_name, source._path, dtype_name(dtype), name, _path);
        }
    }
    // By value: placing tiles may move the records of this file, which may be the source.
    std::vector<std::pair<std::vector<int>, TensorEntry>> from_tiles;
    for (auto const &coords : source.tiles(source_name)) {
        from_tiles.emplace_back(coords, source.find_entry(detail::tile_entry_name(source_name, coords)));
    }

    auto saved = table_state();
    try {
        if (!contains(name)) {
            place_grid("TensorFile::copy", name, dtype, sizes);
        } else {
            // The destination holds exactly the source's tiles afterwards.
            std::set<std::string> keep;
            for (auto const &[coords, entry] : from_tiles) {
                keep.insert(detail::tile_entry_name(name, coords));
            }
            auto const group = group_of(name);
            std::erase_if(_entries, [&](TensorEntry const &entry) {
                std::string const entry_name = entry.get_name();
                return entry_name != name && std::ranges::find(group, entry_name) != group.end() && !keep.contains(entry_name);
            });
            index_entries();
        }
        for (auto const &[coords, from] : from_tiles) {
            bool const   existed = contains(detail::tile_entry_name(name, coords));
            TensorEntry &placed  = place_tile("TensorFile::copy", name, coords, dtype);
            if (!existed) {
                placed.set_stored_order(from.stored_order());
            }
            TensorEntry const to = placed;
            copy_elements(source, from, to, buffer_bytes);
        }
        commit(false);
    } catch (...) {
        restore(std::move(saved));
        throw;
    }
}

bool TensorFile::is_tiled(std::string_view name) const {
    return contains(name) && find_entry(name).is_grid();
}

std::vector<std::vector<int>> TensorFile::tile_sizes(std::string_view name) const {
    return _grids.at(find_grid("TensorFile::tile_sizes", name).get_name()).sizes;
}

std::vector<std::vector<int>> TensorFile::tiles(std::string_view name) const {
    (void)find_grid("TensorFile::tiles", name);
    std::vector<std::vector<int>> out;
    for (auto const &entry : _entries) {
        if (entry.entry_kind() == EntryKind::Tile) {
            if (auto tile = detail::parse_tile_name(entry.get_name()); tile.has_value() && tile->first == name) {
                out.push_back(std::move(tile->second));
            }
        }
    }
    std::ranges::sort(out);
    return out;
}

bool TensorFile::contains(std::string_view name) const {
    return _name_to_index.count(std::string(name)) > 0;
}

std::vector<size_t> TensorFile::dims(std::string_view name) const {
    auto const         &entry = find_entry(name);
    std::vector<size_t> result(entry.rank);
    for (size_t d = 0; d < entry.rank; d++)
        result[d] = entry.dims[d];
    return result;
}

DType TensorFile::dtype(std::string_view name) const {
    return static_cast<DType>(find_entry(name).dtype);
}

std::vector<std::string> TensorFile::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(_entries.size());
    for (auto const &e : _entries) {
        if (e.entry_kind() != EntryKind::Tile) {
            names.push_back(e.get_name());
        }
    }
    return names;
}

size_t TensorFile::num_tensors() const {
    return static_cast<size_t>(std::ranges::count_if(_entries, [](TensorEntry const &e) { return e.entry_kind() != EntryKind::Tile; }));
}

void TensorFile::flush() {
    commit(true);
}

void TensorFile::close() {
    if (_fd < 0) {
        return;
    }
    try {
        commit(false);
    } catch (...) {
        abandon();
        throw;
    }
    close_descriptor();
}

namespace detail {

FileTransaction::FileTransaction(std::string const &path, bool shared)
    : _file(path, shared ? TensorFile::Hold::Shared : TensorFile::Hold::Exclusive) {
}

FileTransaction::~FileTransaction() {
    _file.abandon();
}

void FileTransaction::finish() {
    if (_file._hold == TensorFile::Hold::Shared) {
        _file.abandon();
    } else {
        _file.close();
    }
}

} // namespace detail

EINSUMS_NAMESPACE_END(tensor_io)
