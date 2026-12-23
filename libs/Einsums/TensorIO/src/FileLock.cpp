//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include "FileLock.hpp"

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/TensorIO/Options.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "PosixFileCompat.hpp"

EINSUMS_NAMESPACE_BEGIN(tensor_io::detail)

namespace {

/// The holds of this process on one file.
struct FileHolds {
    bool            exclusive{false};
    LockHolder      holder{LockHolder::Operation};
    std::thread::id owner;
    std::size_t     shared{0};
    std::size_t     waiting{0}; ///< Threads waiting on this record, which keep it in the registry.

    [[nodiscard]] bool idle() const { return !exclusive && shared == 0 && waiting == 0; }
};

struct Registry {
    std::mutex                              mutex;
    std::condition_variable                 released;
    std::map<FileLock::Identity, FileHolds> files;
};

/// Never destroyed: a handle with static storage may be closed after any static here would be.
Registry &registry() {
    static auto *instance = new Registry; // NOLINT(cppcoreguidelines-owning-memory)
    return *instance;
}

/// Wait until @p available holds for the record of @p identity, then make @p claim on it.
template <typename Available, typename Claim>
void claim_in_process(FileLock::Identity const &identity, std::string const &path, Available const &available, Claim const &claim) {
    Registry        &all = registry();
    std::unique_lock guard(all.mutex);
    FileHolds       &holds = all.files[identity];
    while (!available(holds)) {
        if (holds.exclusive && holds.holder == LockHolder::OpenHandle) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                    "TensorFile: another handle of this process has uncommitted changes to '{}'; flush or close that "
                                    "handle first, or make this change through it",
                                    path);
        }
        if (holds.exclusive && holds.owner == std::this_thread::get_id()) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: '{}' is written from inside another write to it by the same thread",
                                    path);
        }
        ++holds.waiting;
        all.released.wait(guard);
        --holds.waiting;
    }
    claim(holds);
}

/// Undo a claim with @p drop, forget a record nothing uses, and wake whoever waits.
template <typename Drop>
void drop_in_process(FileLock::Identity const &identity, Drop const &drop) noexcept {
    Registry &all = registry();
    {
        std::scoped_lock const guard(all.mutex);
        auto const             it = all.files.find(identity);
        if (it != all.files.end()) {
            drop(it->second);
            if (it->second.idle()) {
                all.files.erase(it);
            }
        }
    }
    all.released.notify_all();
}

/// Take the operating system's lock on @p fd, waiting for other processes up to the option's limit.
/// Nothing the system offers waits for a limited time, so this asks again, ever less often.
void lock_between_processes(int fd, std::string const &path, bool shared) {
    using clock            = std::chrono::steady_clock;
    double const   limit   = std::max(0.0, config::get(option::IoLockTimeout));
    auto const     started = clock::now();
    auto           pause   = std::chrono::microseconds(50);
    constexpr auto longest = std::chrono::microseconds(10000);
    while (true) {
        LockAttempt const attempt = try_lock_file(fd, shared);
        if (attempt == LockAttempt::Locked) {
            return;
        }
        if (attempt == LockAttempt::Failed) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TensorFile: cannot lock '{}' to write to it: {}", path, std::strerror(errno));
        }
        if (std::chrono::duration<double>(clock::now() - started).count() >= limit) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                    "TensorFile: another process has held '{}' for longer than the {} s of --einsums:io:lock-timeout; it "
                                    "may have the file open with uncommitted changes",
                                    path, limit);
        }
        std::this_thread::sleep_for(pause);
        pause = std::min(pause * 2, longest);
    }
}

} // namespace

bool FileLock::lock_exclusive(LockHolder holder) {
    if (_exclusive) {
        return false;
    }
    claim_in_process(
        _identity, _path, [](FileHolds const &holds) { return !holds.exclusive && holds.shared == 0; },
        [&](FileHolds &holds) {
            holds.exclusive = true;
            holds.holder    = holder;
            holds.owner     = std::this_thread::get_id();
        });
    try {
        lock_between_processes(_fd, _path, false);
    } catch (...) {
        drop_in_process(_identity, [](FileHolds &holds) { holds.exclusive = false; });
        throw;
    }
    _exclusive = true;
    return true;
}

void FileLock::unlock_exclusive() noexcept {
    if (!_exclusive) {
        return;
    }
    _exclusive = false;
    (void)unlock_file(_fd);
    drop_in_process(_identity, [](FileHolds &holds) { holds.exclusive = false; });
}

void FileLock::lock_shared() {
    std::scoped_lock const guard(_shared_mutex);
    if (_shared == 0) {
        claim_in_process(
            _identity, _path, [](FileHolds const &holds) { return !holds.exclusive; }, [](FileHolds &holds) { ++holds.shared; });
        try {
            lock_between_processes(_fd, _path, true);
        } catch (...) {
            drop_in_process(_identity, [](FileHolds &holds) { --holds.shared; });
            throw;
        }
    }
    ++_shared;
}

void FileLock::unlock_shared() noexcept {
    std::scoped_lock const guard(_shared_mutex);
    if (_shared == 0 || --_shared != 0) {
        return;
    }
    (void)unlock_file(_fd);
    drop_in_process(_identity, [](FileHolds &holds) { --holds.shared; });
}

void FileLock::release_all() noexcept {
    unlock_exclusive();
    std::scoped_lock const guard(_shared_mutex);
    if (_shared != 0) {
        _shared = 0;
        (void)unlock_file(_fd);
        drop_in_process(_identity, [](FileHolds &holds) { --holds.shared; });
    }
}

EINSUMS_NAMESPACE_END(tensor_io::detail)
