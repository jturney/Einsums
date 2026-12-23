//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file ConcurrentWrites.cpp
/// @brief Several writers of one .etn file: every write lands whole or throws before it touches
///        what another committed.
///
/// Every check compares elements. Writers that did not exclude each other left entries that were
/// present and held another tensor's data, which a check of the names alone passes.

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Executor.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Operations.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorIO/Backing.hpp>
#include <Einsums/TensorIO/Checkpoint.hpp>
#include <Einsums/TensorIO/Entries.hpp>
#include <Einsums/TensorIO/GraphIO.hpp>
#include <Einsums/TensorIO/Options.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>

#include <fmt/format.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(EINSUMS_WINDOWS)
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>
#endif

#include "FileCalls.hpp"

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::tensor_io;
namespace cg = einsums::compute_graph;

namespace {

constexpr int num_threads = 4;

struct TempFile {
    std::string path;
    explicit TempFile(std::string const &name) : path((std::filesystem::temp_directory_path() / ("einsums_concurrent_" + name)).string()) {
        clean();
    }
    ~TempFile() { clean(); }
    TempFile(TempFile const &)            = delete;
    TempFile &operator=(TempFile const &) = delete;
    TempFile(TempFile &&)                 = delete;
    TempFile &operator=(TempFile &&)      = delete;

  private:
    void clean() const noexcept {
        std::remove(path.c_str());
        std::remove((path + ".compact").c_str());
    }
};

/// Turns the syncs of every commit off for its lifetime: these tests make hundreds of commits, and
/// what a power loss leaves is tested in TensorFileCommit.cpp.
class WithoutSyncs {
  public:
    WithoutSyncs() : _saved(config::get(option::IoSync)) { config::set(option::IoSync, false); }
    ~WithoutSyncs() { config::set(option::IoSync, _saved); }
    WithoutSyncs(WithoutSyncs const &)            = delete;
    WithoutSyncs &operator=(WithoutSyncs const &) = delete;
    WithoutSyncs(WithoutSyncs &&)                 = delete;
    WithoutSyncs &operator=(WithoutSyncs &&)      = delete;

  private:
    bool _saved;
};

/// Tensor @p n: its shape and every element tell it from the others.
RuntimeTensor<double> numbered(size_t n, double offset = 0.0) {
    RuntimeTensor<double> out(fmt::format("t{}", n), std::vector<size_t>{4 + n % 3, 5});
    for (size_t i = 0; i < out.size(); ++i) {
        out.data()[i] = 1000.0 * static_cast<double>(n + 1) + static_cast<double>(i) + offset;
    }
    return out;
}

std::string numbered_name(size_t n) {
    return fmt::format("t{}", n);
}

/// How many of the entries @p name(0), @p name(1), ... the file at @p path does not hold with the
/// elements of @p expected.
size_t wrong_entries(std::string const &path, size_t count, std::function<std::string(size_t)> const &name,
                     std::function<RuntimeTensor<double>(size_t)> const &expected) {
    TensorFile file(path, TensorFile::Mode::Read);
    size_t     wrong = 0;
    for (size_t n = 0; n < count; ++n) {
        if (!file.contains(name(n))) {
            ++wrong;
            continue;
        }
        RuntimeTensor<double> const want = expected(n);
        RuntimeTensor<double>       got("got", std::vector<size_t>{1});
        file.read(name(n), got);
        bool same = got.rank() == want.rank() && got.dim(0) == want.dim(0) && got.dim(1) == want.dim(1);
        for (size_t i = 0; same && i < want.size(); ++i) {
            same = got.data()[i] == want.data()[i];
        }
        wrong += same ? 0 : 1;
    }
    return wrong;
}

/// Run @p body(n) for every n below @p count, shared between threads that start together. Returns
/// the messages of what the calls threw.
std::vector<std::string> on_threads(size_t count, std::function<void(size_t)> const &body) {
    std::atomic<int>                      waiting{num_threads};
    std::atomic<size_t>                   next{0};
    std::vector<std::vector<std::string>> thrown(num_threads);
    std::vector<std::thread>              pool;
    pool.reserve(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        pool.emplace_back([&, t] {
            --waiting;
            while (waiting > 0) {
                std::this_thread::yield();
            }
            for (size_t n = next++; n < count; n = next++) {
                try {
                    body(n);
                } catch (std::exception const &error) {
                    thrown[static_cast<size_t>(t)].emplace_back(error.what());
                }
            }
        });
    }
    for (auto &thread : pool) {
        thread.join();
    }
    std::vector<std::string> all;
    for (auto &messages : thrown) {
        all.insert(all.end(), messages.begin(), messages.end());
    }
    return all;
}

/// Fails every write to a file, as a full disk does.
bool full_disk(tensor_io::detail::FileCall const &call) {
    if (call.kind == tensor_io::detail::FileCall::Kind::Write) {
        throw std::runtime_error("no space left on device");
    }
    return true;
}

} // namespace

// Each write_etn opened its own handle, chose free space from its own view of the file and left the
// commit to the destructor: most tensors were dropped with a log line, and the ones that survived
// held the data of writers whose commit was refused.
TEST_CASE("write_etn calls from several threads all land", "[TensorIO][Concurrent]") {
    TempFile const     tmp("write_etn.etn");
    WithoutSyncs const fast;
    constexpr size_t   count = 60;

    // The file does not exist yet, so the threads also race to create it.
    auto const thrown = on_threads(count, [&](size_t n) {
        auto const tensor = numbered(n);
        write_etn(tmp.path, numbered_name(n), &tensor);
    });
    CAPTURE(thrown);
    CHECK(thrown.empty());
    CHECK(wrong_entries(tmp.path, count, numbered_name, [](size_t n) { return numbered(n); }) == 0);

    // Rewriting reuses the space of what is replaced, which other writers are choosing from too.
    auto const again = on_threads(count, [&](size_t n) {
        auto const tensor = numbered(n, 0.5);
        write_etn(tmp.path, numbered_name(n), &tensor);
    });
    CAPTURE(again);
    CHECK(again.empty());
    CHECK(wrong_entries(tmp.path, count, numbered_name, [](size_t n) { return numbered(n, 0.5); }) == 0);
}

TEST_CASE("write_etn nodes of one file all land under every executor", "[TensorIO][Concurrent][Graph]") {
    TempFile const     tmp("graph.etn");
    WithoutSyncs const fast;
    constexpr size_t   count = 60;

    std::vector<RuntimeTensor<double>> tensors;
    tensors.reserve(count);
    for (size_t n = 0; n < count; ++n) {
        tensors.push_back(numbered(n));
    }
    cg::Graph graph("writes");
    {
        cg::CaptureGuard const guard(graph);
        for (size_t n = 0; n < count; ++n) {
            write_etn(tmp.path, numbered_name(n), &tensors[n]);
        }
    }

    std::unique_ptr<cg::Executor> executor;
    SECTION("sequential") {
        executor = std::make_unique<cg::SequentialExecutor>();
    }
    SECTION("OpenMP") {
        executor = std::make_unique<cg::OpenMPExecutor>();
    }
    SECTION("dataflow") {
        executor = std::make_unique<cg::DataflowExecutor>();
    }
    graph.execute(*executor);
    CHECK(wrong_entries(tmp.path, count, numbered_name, [](size_t n) { return numbered(n); }) == 0);
}

// No threads are needed: the second handle used to place its data over the first one's, and then the
// first to close committed an entry that held the other's elements.
TEST_CASE("A second handle cannot place data while another holds uncommitted changes", "[TensorIO][Concurrent]") {
    TempFile const tmp("two_handles.etn");
    auto const     a = numbered(0);
    auto const     b = numbered(3);
    {
        TensorFile const created(tmp.path, TensorFile::Mode::Write);
    }

    TensorFile first(tmp.path, TensorFile::Mode::ReadWrite);
    TensorFile second(tmp.path, TensorFile::Mode::ReadWrite);
    first.write("a", a);
    CHECK_THROWS_WITH(second.write("b", b), Catch::Matchers::ContainsSubstring("uncommitted changes"));
    first.close();
    // The second handle read the file before that commit, so it is stale from here on.
    CHECK_THROWS_WITH(second.write("b", b), Catch::Matchers::ContainsSubstring("another handle"));
    second.close();

    CHECK(wrong_entries(tmp.path, 1, [](size_t) { return "a"; }, [&](size_t) { return a; }) == 0);
    CHECK(TensorFile(tmp.path, TensorFile::Mode::Read).num_tensors() == 1);
}

// Waiting here would be waiting for this same thread.
TEST_CASE("A write beside a handle with uncommitted changes throws rather than waits", "[TensorIO][Concurrent]") {
    TempFile const tmp("open_handle.etn");
    auto const     a = numbered(0);
    auto const     b = numbered(1);
    TensorFile     file(tmp.path, TensorFile::Mode::Write);
    file.write("a", a);
    CHECK_THROWS_WITH(write_etn(tmp.path, "b", &b), Catch::Matchers::ContainsSubstring("uncommitted changes"));

    SECTION("a flush lets the write through") {
        file.flush();
        write_etn(tmp.path, "b", &b);
        CHECK(TensorFile(tmp.path, TensorFile::Mode::Read).num_tensors() == 2);
    }
    SECTION("so does closing the handle") {
        file.close();
        write_etn(tmp.path, "b", &b);
        CHECK(TensorFile(tmp.path, TensorFile::Mode::Read).num_tensors() == 2);
    }
    SECTION("and a change that failed and was put back") {
        file.flush();
        {
            file_calls::FileCallHook const hook(full_disk);
            CHECK_THROWS_WITH(file.write("c", b), Catch::Matchers::ContainsSubstring("no space left"));
        }
        write_etn(tmp.path, "b", &b);
        CHECK(TensorFile(tmp.path, TensorFile::Mode::Read).num_tensors() == 2);
    }
}

TEST_CASE("Reserving an entry of no elements takes the file as any other does", "[TensorIO][Concurrent]") {
    TempFile const tmp("empty_entry.etn");
    auto const     b = numbered(1);
    TensorFile     file(tmp.path, TensorFile::Mode::Write);
    file.reserve<double>("empty", {0, 3});
    CHECK_THROWS_WITH(write_etn(tmp.path, "b", &b), Catch::Matchers::ContainsSubstring("uncommitted changes"));
    file.close();
    CHECK(TensorFile(tmp.path, TensorFile::Mode::Read).dims("empty") == std::vector<size_t>{0, 3});
}

TEST_CASE("Opening for writing refuses to truncate a file with uncommitted changes", "[TensorIO][Concurrent]") {
    TempFile const tmp("truncate.etn");
    auto const     a = numbered(0);
    TensorFile     file(tmp.path, TensorFile::Mode::Write);
    file.write("a", a);
    CHECK_THROWS_WITH(TensorFile(tmp.path, TensorFile::Mode::Write), Catch::Matchers::ContainsSubstring("uncommitted changes"));
    file.close();
    CHECK(wrong_entries(tmp.path, 1, [](size_t) { return "a"; }, [&](size_t) { return a; }) == 0);
}

TEST_CASE("Slabs of one file are written from several threads", "[TensorIO][Concurrent]") {
    TempFile const     tmp("slabs.etn");
    WithoutSyncs const fast;
    constexpr size_t   rows = 8, cols = 200;
    auto const         value  = [](size_t i, size_t j) { return static_cast<double>(i + 100 * j); };
    auto const         column = [&](size_t j) {
        RuntimeTensor<double> out("column", std::vector<size_t>{rows, 1});
        for (size_t i = 0; i < rows; ++i) {
            out.data()[i] = value(i, j);
        }
        return out;
    };

    std::vector<std::string> thrown;
    SECTION("each through write_slice_etn, beside writes of new entries") {
        TensorFile(tmp.path, TensorFile::Mode::Write).reserve<double>("m", {rows, cols});
        thrown = on_threads(cols, [&](size_t j) {
            auto const block = column(j);
            Slab const slab({{0, rows}, {j, j + 1}});
            write_slice_etn(tmp.path, "m", slab, &block);
            if (j % 10 == 0) {
                auto const extra = numbered(j / 10);
                write_etn(tmp.path, numbered_name(j / 10), &extra);
            }
        });
        CHECK(wrong_entries(tmp.path, cols / 10, numbered_name, [](size_t n) { return numbered(n); }) == 0);
    }
    SECTION("all through one handle that has flushed") {
        TensorFile file(tmp.path, TensorFile::Mode::Write);
        file.reserve<double>("m", {rows, cols});
        file.flush();
        thrown = on_threads(cols, [&](size_t j) { file.write_slice("m", column(j), {{0, rows}, {j, j + 1}}); });
        // Every slab gave its lock back, so another handle can commit.
        auto const extra = numbered(0);
        write_etn(tmp.path, "extra", &extra);
    }
    CAPTURE(thrown);
    CHECK(thrown.empty());

    RuntimeTensor<double> got("m", std::vector<size_t>{1});
    TensorFile(tmp.path, TensorFile::Mode::Read).read("m", got);
    size_t wrong = 0;
    for (size_t j = 0; j < cols; ++j) {
        for (size_t i = 0; i < rows; ++i) {
            wrong += got.data()[i + rows * j] == value(i, j) ? 0 : 1;
        }
    }
    CHECK(wrong == 0);
}

// A compaction replaces the file, so a writer waiting for the old one has to find the new one, and
// nothing may be committed to the old one between its last read and the replacement.
TEST_CASE("Writes, reads and entry operations of one file mix", "[TensorIO][Concurrent]") {
    TempFile const     tmp("mixed.etn");
    WithoutSyncs const fast;
    constexpr size_t   count = 60;
    auto const         kept  = numbered(count);
    write_etn(tmp.path, "kept", &kept);

    auto const thrown = on_threads(count, [&](size_t n) {
        auto const        tensor  = numbered(n);
        std::string const scratch = fmt::format("scratch{}", n);
        std::string const copied  = fmt::format("copy{}", n);
        write_etn(tmp.path, scratch, &tensor);
        copy_entry(tmp.path, scratch, tmp.path, copied);
        rename_entry(tmp.path, scratch, numbered_name(n));
        remove_entry(tmp.path, copied);
        if (n % 7 == 0) {
            compact_file(tmp.path);
        }
        RuntimeTensor<double> got("got", std::vector<size_t>{1});
        read_etn(tmp.path, "kept", &got);
        for (size_t i = 0; i < kept.size(); ++i) {
            if (got.data()[i] != kept.data()[i]) {
                throw std::runtime_error("the entry read beside the writes changed");
            }
        }
    });
    CAPTURE(thrown);
    CHECK(thrown.empty());
    CHECK(wrong_entries(tmp.path, count, numbered_name, [](size_t n) { return numbered(n); }) == 0);
    CHECK(TensorFile(tmp.path, TensorFile::Mode::Read).num_tensors() == count + 1);
}

// The first write of a replay makes each entry's scratch entry, and those commits dropped each other.
TEST_CASE("Update backings of one file replay under every executor", "[TensorIO][Concurrent][Backing]") {
    TempFile const     tmp("updates.etn");
    WithoutSyncs const fast;
    constexpr size_t   count = 12;
    {
        TensorFile out(tmp.path, TensorFile::Mode::Write);
        for (size_t n = 0; n < count; ++n) {
            out.write(numbered_name(n), numbered(n));
        }
    }
    cg::Graph graph("updates");
    {
        std::vector<RuntimeTensor<double> *> tensors;
        tensors.reserve(count);
        for (size_t n = 0; n < count; ++n) {
            tensors.push_back(
                &graph.declare_runtime_tensor<double>(numbered_name(n), etn_backing(tmp.path, numbered_name(n), false, {}, true)));
        }
        cg::CaptureGuard const guard(graph);
        for (auto *tensor : tensors) {
            // Doubling, so an entry left at its old value or given another's is told apart.
            cg::permute("i,j <- i,j", 0.0, tensor, 2.0, *tensor);
        }
    }
    graph.optimize();

    std::unique_ptr<cg::Executor> executor;
    SECTION("sequential") {
        executor = std::make_unique<cg::SequentialExecutor>();
    }
    SECTION("OpenMP") {
        executor = std::make_unique<cg::OpenMPExecutor>();
    }
    SECTION("dataflow") {
        executor = std::make_unique<cg::DataflowExecutor>();
    }
    double factor = 1.0;
    for (int replay = 0; replay < 3; ++replay) {
        graph.execute(*executor);
        factor *= 2.0;
        auto const scaled = [&](size_t n) {
            auto out = numbered(n);
            for (size_t i = 0; i < out.size(); ++i) {
                out.data()[i] *= factor;
            }
            return out;
        };
        CHECK(wrong_entries(tmp.path, count, numbered_name, scaled) == 0);
    }
}

// The commit was left to the destructor, which can only log a failure.
TEST_CASE("A checkpoint whose last commit fails throws", "[TensorIO][Concurrent][Checkpoint]") {
    TempFile const tmp("checkpoint.etn");
    auto const     x = numbered(0);
    auto           y = numbered(0);
    cg::Graph      graph("saved");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("i,j <- i,j", 0.0, &y, 2.0, x);
    }
    size_t                         headers = 0;
    file_calls::FileCallHook const hook([&](tensor_io::detail::FileCall const &call) -> bool {
        // The first header is the empty file's; the second names what was saved.
        if (call.kind == tensor_io::detail::FileCall::Kind::Write && call.offset == 0 && ++headers == 2) {
            throw std::runtime_error("no space left on device");
        }
        return true;
    });
    CHECK_THROWS_WITH(checkpoint::save(tmp.path, graph), Catch::Matchers::ContainsSubstring("no space left"));
}

#if !defined(EINSUMS_WINDOWS)
namespace {

/// A lock on a file taken without the library's knowledge, as another process takes it.
class ForeignLock {
  public:
    ForeignLock(std::string const &path, int operation) : _fd(::open(path.c_str(), O_RDWR)) {
        REQUIRE(_fd >= 0);
        REQUIRE(::flock(_fd, operation | LOCK_NB) == 0);
    }
    ~ForeignLock() { ::close(_fd); }
    ForeignLock(ForeignLock const &)            = delete;
    ForeignLock &operator=(ForeignLock const &) = delete;
    ForeignLock(ForeignLock &&)                 = delete;
    ForeignLock &operator=(ForeignLock &&)      = delete;

  private:
    int _fd;
};

} // namespace

TEST_CASE("A writer waits for another process, and not forever", "[TensorIO][Concurrent]") {
    TempFile const tmp("foreign.etn");
    auto const     a     = numbered(0);
    auto const     b     = numbered(1);
    double const   saved = config::get(option::IoLockTimeout);
    write_etn(tmp.path, "a", &a);
    auto const before = file_calls::file_bytes(tmp.path);

    SECTION("past the limit it throws, naming the file, and leaves it alone") {
        config::set(option::IoLockTimeout, 0.05);
        {
            ForeignLock const other(tmp.path, LOCK_EX);
            CHECK_THROWS_WITH(write_etn(tmp.path, "b", &b),
                              Catch::Matchers::ContainsSubstring(tmp.path) && Catch::Matchers::ContainsSubstring("another process"));
            Slab const slab({{0, 4}, {0, 5}});
            CHECK_THROWS_WITH(write_slice_etn(tmp.path, "a", slab, &a), Catch::Matchers::ContainsSubstring("another process"));
        }
        CHECK(file_calls::file_bytes(tmp.path) == before);
        // The refused writers left nothing held.
        write_etn(tmp.path, "b", &b);
    }
    SECTION("within it the write goes through") {
        config::set(option::IoLockTimeout, 60.0);
        auto        other = std::make_unique<ForeignLock>(tmp.path, LOCK_EX);
        std::thread writer([&] { write_etn(tmp.path, "b", &b); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(file_calls::file_bytes(tmp.path) == before);
        other.reset();
        writer.join();
    }
    SECTION("slabs are written beside another process that writes slabs") {
        config::set(option::IoLockTimeout, 0.0);
        ForeignLock const other(tmp.path, LOCK_SH);
        Slab const        slab({{0, 4}, {0, 5}});
        write_slice_etn(tmp.path, "a", slab, &a);
        CHECK_THROWS_WITH(write_etn(tmp.path, "b", &b), Catch::Matchers::ContainsSubstring("another process"));
        config::set(option::IoLockTimeout, saved);
        return;
    }
    config::set(option::IoLockTimeout, saved);
    CHECK(wrong_entries(tmp.path, 2, [](size_t n) { return n == 0 ? "a" : "b"; }, [](size_t n) { return numbered(n); }) == 0);
}
#endif
