//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/InterfaceManifest.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorIO/Backing.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <atomic>
#include <complex>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(tensor_io)

namespace {

/// The graph's name for an entry's element type; an integer entry has none.
packed_gemm::ScalarType scalar_type_of(DType dtype) {
    switch (dtype) {
    case DType::Float32:
        return packed_gemm::ScalarType::Float32;
    case DType::Float64:
        return packed_gemm::ScalarType::Float64;
    case DType::Complex64:
        return packed_gemm::ScalarType::Complex64;
    case DType::Complex128:
        return packed_gemm::ScalarType::Complex128;
    default:
        return packed_gemm::ScalarType::Unknown;
    }
}

/// The extents and graph element type of @p entry in @p file, refusing an integer entry.
std::pair<std::vector<size_t>, packed_gemm::ScalarType> describe_entry(TensorFile const &file, std::string const &entry) {
    auto       dims  = file.dims(entry);
    auto const dtype = scalar_type_of(file.dtype(entry));
    if (dtype == packed_gemm::ScalarType::Unknown) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "entry '{}' in '{}' holds integers, and a graph tensor holds floating-point values",
                                entry, file.path());
    }
    return {std::move(dims), dtype};
}

} // namespace

namespace {

/// The backing of an entry whose shape is known: its reader and, for a write backing, its writer.
///
/// Both open the file at every call rather than holding it open: a file replaced between
/// replays is then the one used, and the entry is checked again, so one rewritten with another
/// shape is refused rather than read or written as the wrong elements.
/// What a write backing knows about the entry's order: whether it may still choose it, which it may
/// only for an entry it created, whose order its caller left open, before any slab is written.
struct OrderState {
    bool              may_choose{false};
    std::atomic<bool> written{false};
};

compute_graph::TensorBacking complete(std::string const &path, std::string const &entry, std::vector<size_t> const &dims,
                                      packed_gemm::ScalarType dtype, bool write, std::shared_ptr<OrderState> const &order_state = {}) {
    compute_graph::TensorBacking out;
    out.kind     = std::string{etn_backing_kind};
    out.location = {{"entry", entry}, {"path", path}};
    out.dims     = dims;
    out.dtype    = dtype;
    out.write    = write;

    auto const check = [path, entry, dims, dtype](TensorFile const &file) {
        auto const [now_dims, now_dtype] = describe_entry(file, entry);
        if (now_dims != dims || now_dtype != dtype) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "entry '{}' in '{}' is now [{}], not the [{}] the graph was built against", entry,
                                    path, fmt::join(now_dims, ","), fmt::join(dims, ","));
        }
    };
    out.read_slab = [path, entry, check](void *destination, std::vector<std::pair<size_t, size_t>> const &ranges) {
        TensorFile const file(path, TensorFile::Mode::Read);
        check(file);
        file.read_slab(entry, destination, ranges);
    };
    out.stored_order = [path, entry]() {
        TensorFile const file(path, TensorFile::Mode::Read);
        return file.stored_order(entry);
    };
    if (write) {
        out.write_slab = [path, entry, check, order_state](void const *source, std::vector<std::pair<size_t, size_t>> const &ranges) {
            if (order_state) {
                order_state->written = true;
            }
            detail::with_shared_file(path, [&](TensorFile &file) {
                check(file);
                file.write_slab(entry, source, ranges);
            });
        };
        out.order_open = [order_state]() { return order_state && order_state->may_choose && !order_state->written; };
        out.reorder    = [path, entry, order_state](std::vector<size_t> const &order) {
            if (!order_state || !order_state->may_choose || order_state->written) {
                return false;
            }
            detail::with_exclusive_file(path, [&](TensorFile &file) { file.set_stored_order(entry, order); });
            return true;
        };
    }
    return out;
}

/// Make @p file hold an entry of @p dims and @p dtype under @p entry: reuse one that already
/// does, refuse one that holds another shape or type, and reserve a new one otherwise, stored in
/// @p order when it is given. An order given for an entry that already exists has to be the one it
/// is stored in, since the elements another run wrote are laid out by it.
/// @return True when the entry was reserved here, false when an existing one was reused.
bool hold(TensorFile &file, std::string const &entry, std::vector<size_t> const &dims, packed_gemm::ScalarType dtype,
          std::vector<size_t> const &order) {
    if (file.contains(entry) && file.is_tiled(entry)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "entry '{}' in '{}' already holds a tiled tensor, and a dense tensor's write backing stores one dense "
                                "entry; remove it or name another entry",
                                entry, file.path());
    }
    if (file.contains(entry)) {
        auto const [now_dims, now_dtype] = describe_entry(file, entry);
        if (now_dims != dims || now_dtype != dtype) {
            EINSUMS_THROW_EXCEPTION(
                std::invalid_argument,
                "entry '{}' in '{}' already holds [{}] of another shape or type than the tensor's [{}]; remove it or name "
                "another entry",
                entry, file.path(), fmt::join(now_dims, ","), fmt::join(dims, ","));
        }
        if (!order.empty() && file.stored_order(entry) != order) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "entry '{}' in '{}' is already stored with its axes in the order [{}], not the [{}] asked for; remove "
                                    "it or name another entry",
                                    entry, file.path(), fmt::join(file.stored_order(entry), ","), fmt::join(order, ","));
        }
        return false;
    }
    switch (dtype) {
    case packed_gemm::ScalarType::Float32:
        file.reserve<float>(entry, dims, order);
        break;
    case packed_gemm::ScalarType::Float64:
        file.reserve<double>(entry, dims, order);
        break;
    case packed_gemm::ScalarType::Complex64:
        file.reserve<std::complex<float>>(entry, dims, order);
        break;
    case packed_gemm::ScalarType::Complex128:
        file.reserve<std::complex<double>>(entry, dims, order);
        break;
    default:
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "entry '{}' in '{}': a tensor of unknown element type cannot be stored", entry,
                                file.path());
    }
    return true;
}

/// The scratch entry an update backing writes the next value of @p entry into.
std::string next_entry_of(std::string const &entry) {
    return entry + ".next";
}

/// The backing of a tensor the graph reads from @p entry and whose next value it writes into
/// @p next, which @ref compute_graph::TensorBacking::publish then makes @p entry.
compute_graph::TensorBacking update_backing(std::string const &path, std::string const &entry, std::string const &next,
                                            std::vector<size_t> const &dims, packed_gemm::ScalarType dtype,
                                            std::vector<size_t> const &order) {
    // The reader and the order are the entry's, as for a read backing.
    compute_graph::TensorBacking out = complete(path, entry, dims, dtype, false);
    out.location                     = {{"entry", entry}, {"next", next}, {"path", path}};
    out.write                        = true;
    out.update                       = true;
    out.prepare = [path, entry, next, dims, dtype, order](std::vector<size_t> const &tensor_dims, packed_gemm::ScalarType tensor_dtype) {
        // Refused before the scratch entry is touched, with the words annotate_backing would use.
        if (tensor_dims != dims) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the tensor is [{}] and the storage holds [{}]", fmt::join(tensor_dims, ","),
                                    fmt::join(dims, ","));
        }
        if (tensor_dtype != dtype) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "the tensor holds {} and the storage holds {}",
                                    compute_graph::scalar_type_name(tensor_dtype), compute_graph::scalar_type_name(dtype));
        }
        // The scratch entry is the graph's own, made by the first write of each replay: one a crash
        // left behind may hold part of a value, and is removed rather than published.
        detail::with_exclusive_file(path, [&](TensorFile &file) {
            if (file.contains(next)) {
                file.remove(next);
            }
        });
        compute_graph::TensorBacking prepared = update_backing(path, entry, next, dims, dtype, order);
        prepared.prepare                      = nullptr;
        prepared.write_slab = [path, entry, next, dims, dtype, order](void const                                   *source,
                                                                      std::vector<std::pair<size_t, size_t>> const &ranges) {
            auto const store = [&](TensorFile &file) {
                if (auto const [now_dims, now_dtype] = describe_entry(file, next); now_dims != dims || now_dtype != dtype) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error, "entry '{}' in '{}' is now [{}], not the [{}] the graph was built against",
                                            next, path, fmt::join(now_dims, ","), fmt::join(dims, ","));
                }
                file.write_slab(next, source, ranges);
            };
            // Every write but the first of a replay finds the scratch entry, and runs beside the
            // writes of other slabs.
            bool stored = false;
            detail::with_shared_file(path, [&](TensorFile &file) {
                if (file.contains(next)) {
                    store(file);
                    stored = true;
                }
            });
            if (stored) {
                return;
            }
            // The publish at the end of each replay turns the scratch entry into the entry, so the
            // first write of the next replay makes it again, in the space the old value freed. A
            // first write of part of the tensor, a box, starts it as a copy of the entry, so what no
            // write of the replay reaches keeps the value the replay started from. Another write may
            // have been first by the time this one holds the file.
            detail::with_exclusive_file(path, [&](TensorFile &file) {
                bool const made = !file.contains(next);
                if (made) {
                    bool const whole = std::ranges::equal(ranges, dims, [](std::pair<size_t, size_t> const &range, size_t extent) {
                        return range.first == 0 && range.second == extent;
                    });
                    if (whole) {
                        hold(file, next, dims, dtype, order);
                    } else {
                        file.copy(file, entry, next);
                    }
                }
                try {
                    store(file);
                } catch (...) {
                    // A failed first write leaves no scratch entry holding part of a value for a
                    // later write to take as started.
                    if (made) {
                        file.remove(next);
                    }
                    throw;
                }
            });
        };
        // Every update backing of one file publishes in one call, as one commit of the file: a crash
        // leaves all of the graph's entries at the values the replay started from, or all at the new.
        prepared.publish_scope = fmt::format("{}:{}", etn_backing_kind, path);
        prepared.publish       = [path](std::vector<compute_graph::TensorBacking const *> const &group) {
            std::vector<std::pair<std::string, std::string>> moves;
            moves.reserve(group.size());
            for (compute_graph::TensorBacking const *member : group) {
                std::string member_entry;
                std::string member_next;
                for (auto const &[key, value] : member->location) {
                    if (key == "entry") {
                        member_entry = value;
                    } else if (key == "next") {
                        member_next = value;
                    }
                }
                moves.emplace_back(std::move(member_next), std::move(member_entry));
            }
            detail::with_exclusive_file(path, [&](TensorFile &file) { file.replace(moves); });
        };
        return prepared;
    };
    return out;
}

/// Store a zero tile at @p coords of the tiled entry @p entry, so an update has a value to start from.
/// Call @p store with the element type @p dtype names, as its template argument.
/// @throws std::invalid_argument for an unknown element type, which nothing can be stored as.
template <typename Store>
void with_element_type(packed_gemm::ScalarType dtype, std::string const &entry, std::string const &path, Store &&store) {
    switch (dtype) {
    case packed_gemm::ScalarType::Float32:
        store.template operator()<float>();
        break;
    case packed_gemm::ScalarType::Float64:
        store.template operator()<double>();
        break;
    case packed_gemm::ScalarType::Complex64:
        store.template operator()<std::complex<float>>();
        break;
    case packed_gemm::ScalarType::Complex128:
        store.template operator()<std::complex<double>>();
        break;
    default:
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "tiled entry '{}' in '{}': a tile of unknown element type cannot be stored", entry,
                                path);
    }
}

void store_zero_tile(TensorFile &file, std::string const &entry, std::vector<int> const &coords, packed_gemm::ScalarType dtype) {
    auto const sizes = file.tile_sizes(entry);
    if (coords.size() != sizes.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "tiled entry '{}' in '{}' has rank {}, and the tile [{}] has {} coordinates", entry,
                                file.path(), sizes.size(), fmt::join(coords, ","), coords.size());
    }
    std::vector<size_t> dims(coords.size());
    for (size_t d = 0; d < coords.size(); ++d) {
        if (coords[d] < 0 || std::cmp_greater_equal(coords[d], sizes[d].size())) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "tiled entry '{}' in '{}' has {} tiles on axis {}, and the tile [{}] is outside",
                                    entry, file.path(), sizes[d].size(), d, fmt::join(coords, ","));
        }
        dims[d] = static_cast<size_t>(sizes[d][static_cast<size_t>(coords[d])]);
    }
    with_element_type(dtype, entry, file.path(), [&]<typename T>() {
        RuntimeTensor<T> zero("zero", dims);
        zero.zero();
        file.write_tile(entry, coords, zero);
    });
}

/// The backing of the tiled entry @p entry: no reader or writer of its own, and for each tile the
/// dense backing of the tile's entry, a reader or an update.
compute_graph::TensorBacking tiled_backing(std::string const &path, std::string const &entry, bool update) {
    compute_graph::TensorBacking out;
    {
        TensorFile const file(path, TensorFile::Mode::Read);
        std::tie(out.dims, out.dtype) = describe_entry(file, entry);
        out.tile_sizes                = file.tile_sizes(entry);
    }
    out.kind         = std::string{etn_backing_kind};
    out.location     = {{"entry", entry}, {"path", path}};
    out.write        = update;
    out.update       = update;
    out.stored_tiles = [path, entry]() {
        TensorFile const file(path, TensorFile::Mode::Read);
        return file.tiles(entry);
    };
    out.tile = [path, entry, update, dtype = out.dtype](std::vector<int> const &coords) {
        std::string const name = detail::tile_entry_name(entry, coords);
        if (!update) {
            return etn_backing(path, name);
        }
        // A tile the file does not store is zero, and an update starts from the value stored.
        detail::with_exclusive_file(path, [&](TensorFile &file) {
            if (!file.contains(name)) {
                store_zero_tile(file, entry, coords, dtype);
            }
        });
        return etn_backing(path, name, false, {}, true);
    };
    return out;
}

/// Whether @p entry in the file at @p path is a tiled tensor.
bool names_tiled(std::string const &path, std::string const &entry) {
    TensorFile const file(path, TensorFile::Mode::Read);
    return file.contains(entry) && file.is_tiled(entry);
}

} // namespace

compute_graph::TensorBacking etn_backing(std::string path, std::string entry, bool write, std::vector<std::size_t> order, bool update) {
    if (update) {
        if (write || !order.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "etn: an update backing of entry '{}' reads and writes it in the order it is stored, so it takes "
                                    "neither write nor order",
                                    entry);
        }
        if (names_tiled(path, entry)) {
            return tiled_backing(path, entry, true);
        }
        std::string const next = next_entry_of(entry);
        detail::check_entry_name(path, "etn", next);
        std::vector<size_t>     dims;
        packed_gemm::ScalarType dtype{packed_gemm::ScalarType::Unknown};
        std::vector<size_t>     stored;
        {
            TensorFile const file(path, TensorFile::Mode::Read);
            std::tie(dims, dtype) = describe_entry(file, entry);
            stored                = file.stored_order(entry);
        }
        return update_backing(path, entry, next, dims, dtype, stored);
    }
    if (!write && names_tiled(path, entry)) {
        return tiled_backing(path, entry, false);
    }
    if (!write) {
        std::vector<size_t>     dims;
        packed_gemm::ScalarType dtype{packed_gemm::ScalarType::Unknown};
        {
            TensorFile const file(path, TensorFile::Mode::Read);
            std::tie(dims, dtype) = describe_entry(file, entry);
        }
        return complete(path, entry, dims, dtype, false);
    }

    // A write backing names storage the graph fills, which may not exist yet: it is completed by
    // the tensor it is annotated on, whose shape and type the entry then takes.
    compute_graph::TensorBacking out;
    out.kind     = std::string{etn_backing_kind};
    out.location = {{"entry", entry}, {"path", path}};
    out.write    = true;
    // Read before the dense preparation below takes the order.
    bool const ordered = !order.empty();
    out.prepare        = [path = std::move(path), entry = std::move(entry), order = std::move(order)](std::vector<size_t> const &dims,
                                                                                                      packed_gemm::ScalarType    dtype) {
        // The graph may choose how a new entry is laid out, unless its caller already has.
        auto state = std::make_shared<OrderState>();
        detail::with_exclusive_file(path,
                                    [&](TensorFile &file) { state->may_choose = hold(file, entry, dims, dtype, order) && order.empty(); });
        return complete(path, entry, dims, dtype, true, state);
    };
    out.prepare_tiled = [path = out.location[1].second, entry = out.location[0].second,
                         ordered](std::vector<std::vector<int>> const &tile_sizes, packed_gemm::ScalarType dtype) {
        if (ordered) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "etn: entry '{}' is written as a tiled tensor, whose tiles are stored in the declared order, so its "
                                    "backing takes no order",
                                    entry);
        }
        // The grid replaces whatever the entry held, tiles included: the file then holds exactly the
        // tiles the graph writes, each made when the graph makes it.
        detail::with_exclusive_file(path, [&](TensorFile &file) {
            with_element_type(dtype, entry, path, [&]<typename T>() { file.template write_grid<T>(entry, tile_sizes); });
        });
        compute_graph::TensorBacking prepared;
        prepared.kind       = std::string{etn_backing_kind};
        prepared.location   = {{"entry", entry}, {"path", path}};
        prepared.write      = true;
        prepared.dtype      = dtype;
        prepared.tile_sizes = tile_sizes;
        for (auto const &axis : tile_sizes) {
            prepared.dims.push_back(static_cast<size_t>(std::accumulate(axis.begin(), axis.end(), 0)));
        }
        prepared.stored_tiles = [path, entry]() {
            TensorFile const file(path, TensorFile::Mode::Read);
            return file.tiles(entry);
        };
        prepared.tile = [path, entry](std::vector<int> const &coords) {
            return etn_backing(path, detail::tile_entry_name(entry, coords), true);
        };
        return prepared;
    };
    return out;
}

namespace {

/// Opens a saved ``.etn`` location, which names exactly a path and an entry.
compute_graph::TensorBacking open_saved(std::vector<std::pair<std::string, std::string>> const &location, bool write) {
    std::string path;
    std::string entry;
    std::string next;
    for (auto const &[key, value] : location) {
        if (key == "path") {
            path = value;
        } else if (key == "entry") {
            entry = value;
        } else if (key == "next") {
            next = value;
        } else {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                    "an {} location has no key '{}'; it names a 'path' and an 'entry', and an update backing a 'next'",
                                    etn_backing_kind, key);
        }
    }
    if (path.empty() || entry.empty()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "an {} location needs both a 'path' and an 'entry'", etn_backing_kind);
    }
    // An update backing names its scratch entry, which is always the entry's own.
    bool const update = !next.empty();
    if (update && (!write || next != next_entry_of(entry))) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "an {} location names the scratch entry '{}', and an update of '{}' writes '{}'",
                                etn_backing_kind, next, entry, next_entry_of(entry));
    }
    try {
        return update ? etn_backing(std::move(path), std::move(entry), false, {}, true)
                      : etn_backing(std::move(path), std::move(entry), write);
    } catch (std::invalid_argument const &) {
        throw;
    } catch (std::exception const &error) {
        // The loader reports invalid_argument against the tensor; a missing file is that too.
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}", error.what());
    }
}

// NOLINTNEXTLINE(bugprone-throwing-static-initialization): registering a fresh, qualified name cannot throw.
[[maybe_unused]] bool const registered = [] {
    compute_graph::register_backing_kind({.name = std::string{etn_backing_kind}, .open = open_saved});
    return true;
}();

} // namespace

EINSUMS_NAMESPACE_END(tensor_io)
