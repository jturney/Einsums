//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file FileLock.hpp
/// @brief The lock that keeps the writers of one .etn file apart, within a process and between them.

#include <Einsums/Config.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(tensor_io::detail)

/// Who holds a file exclusively, which decides what another writer of this process does about it.
enum class LockHolder : std::uint8_t {
    /// One call that only does I/O and then lets go: another writer waits for it.
    Operation,
    /// A handle with uncommitted changes, which lets go when its owner commits. The owner may be the
    /// very thread that asks next, so another writer throws instead of waiting.
    OpenHandle,
};

/**
 * @brief One handle's hold on its file.
 *
 * A change to the entry table holds the file exclusively from before the table is read, or before
 * the first new data is placed, until after the commit. A write into entries that already exist holds
 * it shared, so such writes run beside each other and never beside a change to the table.
 *
 * Two layers make up a hold. A registry of this process's holds, by file identity, comes first: it
 * knows the holder, so it can tell a wait that ends from one that would not. The operating system's
 * lock on the file then keeps other processes out.
 *
 * The descriptor must stay open while anything is held, and @ref release_all must run before it is
 * closed. Shared holds may be taken and dropped by several threads at once; the exclusive one is
 * taken and dropped by the thread using the handle.
 */
class FileLock {
  public:
    using Identity = std::pair<std::uint64_t, std::uint64_t>;

    FileLock(int fd, Identity identity, std::string path) : _fd(fd), _identity(identity), _path(std::move(path)) {}
    ~FileLock() { release_all(); }

    FileLock(FileLock const &)            = delete;
    FileLock &operator=(FileLock const &) = delete;
    FileLock(FileLock &&)                 = delete;
    FileLock &operator=(FileLock &&)      = delete;

    /// Hold the file exclusively as @p holder, waiting for operations of this process and, up to
    /// ``--einsums:io:lock-timeout``, for other processes.
    /// @return False when this handle held it already, and nothing changed.
    /// @throws std::runtime_error when an open handle of this process has uncommitted changes, when
    ///         this thread is inside an operation on the file, or when the wait for another process
    ///         runs out.
    bool lock_exclusive(LockHolder holder);
    void unlock_exclusive() noexcept;

    [[nodiscard]] bool exclusive() const { return _exclusive; }

    /// Hold the file shared, once more. Waits and throws as @ref lock_exclusive does.
    void lock_shared();
    void unlock_shared() noexcept;

    /// Drop whatever is held.
    void release_all() noexcept;

  private:
    int         _fd;
    Identity    _identity;
    std::string _path;
    bool        _exclusive{false};
    std::mutex  _shared_mutex; ///< Guards @ref _shared, and the taking and dropping of the first and last.
    std::size_t _shared{0};
};

EINSUMS_NAMESPACE_END(tensor_io::detail)
