//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CaptureContext.hpp>
#include <Einsums/ComputeGraph/Detail/BackedWrites.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Operations.hpp>
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/ComputeGraph/Passes/SlabStreaming.hpp>
#include <Einsums/ComputeGraph/Prefactor.hpp>
#include <Einsums/ComputeGraph/View.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "BackingFill.hpp"
#include "BudgetShare.hpp"
#include "LoopEmission.hpp"
#include "StorageCost.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::passes)

namespace {

using detail::AxisWalk;
using detail::declare_walk_bounds;
using detail::declared_order;
using detail::einsum_spec;
using detail::runs_in;
using detail::walk_iterations;

/// An operand of a contraction that reads a backed tensor: the tensor itself, or a full,
/// unpermuted view of it.
struct BackedOperand {
    std::size_t                          slot{0};    ///< 0 for the destination, 1 for A, 2 for B.
    TensorId                             operand{0}; ///< The id the node names.
    std::optional<std::size_t>           view_node;  ///< The View node that made it, for a view.
    std::string                          name;       ///< The backed tensor's name.
    std::shared_ptr<TensorBacking const> backing;
    void const                          *object{nullptr};        ///< The backed tensor object.
    bool                                 written_outside{false}; ///< See SlabStreaming::BackedEntry.
    bool                                 update_after{false};    ///< See SlabStreaming::BackedEntry.
    bool                                 held{false};            ///< See SlabStreaming::BackedEntry.
    bool                                 full{true};             ///< False for a view that slices or permutes.
    /// The operand's own extents: the tensor's, or the view's.
    std::vector<std::size_t> dims;
    /// For a view whose box is fixed (constant bounds, no permutation, no dropped axis, straight
    /// over the backed tensor): its axes over the stored tensor. Empty otherwise, and for a full
    /// operand, which needs none.
    std::vector<ViewAxis> box;
};

/// Where an operand's last axis starts in the stored tensor's last axis: the box's offset, or zero.
std::size_t last_offset(BackedOperand const &operand) {
    if (operand.box.empty() || operand.box.back().kind != ViewAxis::Kind::Range) {
        return 0;
    }
    return static_cast<std::size_t>(operand.box.back().lo.const_value());
}

/// Whether two view boxes name the same elements.
bool same_box(std::vector<ViewAxis> const &lhs, std::vector<ViewAxis> const &rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t p = 0; p < lhs.size(); ++p) {
        if (lhs[p].kind != rhs[p].kind) {
            return false;
        }
        if (lhs[p].kind == ViewAxis::Kind::Range &&
            (lhs[p].lo.const_value() != rhs[p].lo.const_value() || lhs[p].hi.const_value() != rhs[p].hi.const_value())) {
            return false;
        }
    }
    return true;
}

/// The position of the first node of @p graph that writes the tensor @p object in memory, itself
/// or in a body below it; the node count when none does.
std::size_t first_writer(Graph const &graph, void const *object) {
    auto const &nodes = graph.nodes();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        Node const &node     = nodes[i];
        bool        has_body = false;
        bool        writes   = false;
        for_each_child_graph(node, [&](Graph const &child) {
            has_body = true;
            writes   = writes || compute_graph::detail::written_in_memory(child, object);
        });
        if (!has_body && !is_lifecycle(node.kind) && node.kind != OpKind::View && node.kind != OpKind::DiskRead &&
            node.kind != OpKind::DiskWrite) {
            writes = std::ranges::any_of(node.outputs, [&](TensorId out) {
                TensorHandle const *handle = graph.find_tensor(graph.buffer_of(out));
                return handle != nullptr && handle->tensor_ptr == object;
            });
        }
        if (writes) {
            return i;
        }
    }
    return nodes.size();
}

/// Whether @p node of @p graph, or a node of a body below it, reads the tensor @p object other than
/// as the destination it writes, which a streamed writer finds in its box.
bool node_reads(Graph const &graph, Node const &node, void const *object) {
    bool reads = false;
    for_each_child_graph(node, [&](Graph const &child) {
        reads = reads || std::ranges::any_of(child.nodes(), [&](Node const &inner) { return node_reads(child, inner, object); });
    });
    if (reads || is_lifecycle(node.kind) || node.kind == OpKind::View) {
        return reads;
    }
    return std::ranges::any_of(node.inputs, [&](TensorId input) {
        if (std::ranges::find(node.outputs, input) != node.outputs.end()) {
            return false;
        }
        TensorHandle const *handle = graph.find_tensor(graph.buffer_of(input));
        return handle != nullptr && handle->tensor_ptr == object;
    });
}

/// Whether the update-backed tensor @p object is read in @p root after its first write: by a node
/// after the first writer, or by the first writer's own body, whose iterations read the writes of
/// the ones before. Its storage holds the value the replay started from until the replay ends, so
/// a box streamed into it cannot be read back from there.
bool update_read_after_write(Graph const &root, void const *object) {
    auto const       &nodes = root.nodes();
    std::size_t const first = first_writer(root, object);
    for (std::size_t i = first; i < nodes.size(); ++i) {
        bool body = false;
        for_each_child_graph(nodes[i], [&](Graph const &) { body = true; });
        if ((i > first || body) && node_reads(root, nodes[i], object)) {
            return true;
        }
    }
    return false;
}

/// Where the View node that produced @p tid sits, if a View node did.
std::optional<std::size_t> producing_view(Graph const &graph, TensorId tid) {
    auto const &nodes = graph.nodes();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].kind == OpKind::View && std::ranges::find(nodes[i].outputs, tid) != nodes[i].outputs.end()) {
            return i;
        }
    }
    return std::nullopt;
}

/// The backed tensor @p tid reads, if it reads one.
template <typename Backed>
std::optional<BackedOperand> backed_operand(Graph const &graph, Backed const &backed, TensorId tid, std::size_t slot) {
    TensorHandle const *handle = graph.find_tensor(tid);
    if (handle == nullptr) {
        return std::nullopt;
    }
    TensorHandle const *owner = graph.find_tensor(graph.buffer_of(tid));
    if (owner == nullptr || owner->tensor_ptr == nullptr) {
        return std::nullopt;
    }
    auto const hit = backed.find(owner->tensor_ptr);
    if (hit == backed.end()) {
        return std::nullopt;
    }
    BackedOperand out{.slot            = slot,
                      .operand         = tid,
                      .name            = hit->second.name,
                      .backing         = hit->second.backing,
                      .object          = owner->tensor_ptr,
                      .written_outside = hit->second.written_outside,
                      .update_after    = hit->second.update_after,
                      .held            = hit->second.held};
    if (handle->is_tensor_view) {
        out.view_node    = producing_view(graph, tid);
        auto const *view = out.view_node ? graph.nodes()[*out.view_node].op_data.get_if<ViewDescriptor>() : nullptr;
        out.full         = view != nullptr && graph.buffer_of(view->parent_id) == graph.buffer_of(tid) && view->permutation.empty() &&
                           std::ranges::all_of(view->axes, [](ViewAxis const &axis) { return axis.kind == ViewAxis::Kind::Full; });
        TensorHandle const *parent = view != nullptr ? graph.find_tensor(view->parent_id) : nullptr;
        bool const fixed = view != nullptr && !out.full && parent != nullptr && !parent->is_tensor_view && view->permutation.empty() &&
                           view->axes.size() == hit->second.backing->dims.size() &&
                           std::ranges::all_of(view->axes, [](ViewAxis const &axis) {
                               return axis.kind == ViewAxis::Kind::Full ||
                                      (axis.kind == ViewAxis::Kind::Range && axis.lo.is_const() && axis.hi.is_const());
                           });
        if (fixed) {
            out.box = view->axes;
        }
    }
    out.dims = handle->dims;
    return out;
}

/// The node's label, or for a node built without one, the contraction it performs, in the words
/// capture labels one with.
std::string describe(Node const &node, EinsumDescriptor const &desc) {
    if (!node.label.empty()) {
        return node.label;
    }
    auto const lists = einsum_index_lists(desc);
    return fmt::format("einsum: C[{}] = A[{}] * B[{}]", fmt::join(lists.c, ","), fmt::join(lists.a, ","), fmt::join(lists.b, ","));
}

/// How many times @p letter occurs in @p letters.
std::size_t occurrences(std::vector<std::string> const &letters, std::string const &letter) {
    return static_cast<std::size_t>(std::ranges::count(letters, letter));
}

/// The positions of @p letter in @p letters.
std::vector<std::size_t> positions_of(std::vector<std::string> const &letters, std::string const &letter) {
    std::vector<std::size_t> out;
    for (std::size_t p = 0; p < letters.size(); ++p) {
        if (letters[p] == letter) {
            out.push_back(p);
        }
    }
    return out;
}

/// What the body needs to know about an operand that is not the backed one: the tensor to view,
/// the view of it the node read (every axis full for the tensor itself), and which of that
/// tensor's axes carry the streamed letter.
///
/// An operand that is itself a view is viewed through to its parent with its own axes rather than
/// viewed again, so the loop holds one view per operand whatever produced the original.
struct OtherOperand {
    /// The tensor's live object (@ref TensorHandle::live_ptr), which is what the loop captures
    /// over: the caller may have dropped its own tensor once it was captured.
    void                      *object{nullptr};
    bool                       is_view{false};
    std::vector<ViewAxis>      base;
    std::vector<std::size_t>   streamed;
    std::optional<std::size_t> view_node; ///< The View node that made the operand, when one did.
};

/// The operand @p tid as a view over the tensor underneath it, with the axes carrying the
/// streamed letter (@p positions, in the operand's numbering) found in that tensor's numbering;
/// nothing, with the reason in @p why, when the operand cannot take a block of the letter.
std::optional<OtherOperand> underlying(Graph const &graph, TensorId tid, std::vector<std::size_t> const &positions, std::string &why) {
    TensorHandle const *handle = graph.find_tensor(tid);
    if (handle == nullptr || handle->tensor_ptr == nullptr || !handle->is_runtime) {
        why = "an operand is not a rank-erased tensor";
        return std::nullopt;
    }
    OtherOperand out;
    if (!handle->is_tensor_view) {
        out.object   = handle->live_ptr();
        out.base     = std::vector<ViewAxis>(handle->rank, ViewAxis::full());
        out.streamed = positions;
        return out;
    }
    out.view_node              = producing_view(graph, tid);
    auto const         *view   = out.view_node ? graph.nodes()[*out.view_node].op_data.get_if<ViewDescriptor>() : nullptr;
    TensorHandle const *parent = view != nullptr ? graph.find_tensor(view->parent_id) : nullptr;
    if (view == nullptr || parent == nullptr || parent->tensor_ptr == nullptr || !parent->is_runtime || !view->permutation.empty()) {
        why = "an operand is a view this pass cannot see through";
        return std::nullopt;
    }
    // The view's axis k is the k-th of the parent's axes that the view does not drop.
    std::vector<std::size_t> kept;
    for (std::size_t p = 0; p < view->axes.size(); ++p) {
        if (view->axes[p].kind != ViewAxis::Kind::Drop) {
            kept.push_back(p);
        }
    }
    for (std::size_t const k : positions) {
        if (k >= kept.size() || view->axes[kept[k]].kind != ViewAxis::Kind::Full) {
            why = "an operand is a view that already slices the streamed letter";
            return std::nullopt;
        }
        out.streamed.push_back(kept[k]);
    }
    out.object  = parent->live_ptr();
    out.is_view = parent->is_tensor_view;
    out.base    = view->axes;
    return out;
}

/// Everything a streamed contraction's loops are built from, copied out of the graph before the
/// node is removed.
struct Rewrite {
    BackedOperand            backed;
    std::vector<std::string> a;
    std::vector<std::string> b;
    std::vector<std::string> c;
    bool                     conj_a{false};
    bool                     conj_b{false};
    PrefactorScalar          c_prefactor;
    PrefactorScalar          ab_prefactor;
    OtherOperand             other;
    OtherOperand             destination;
    std::vector<std::size_t> dims;
    std::size_t              block{1};
    bool                     summed{false};
    std::string              label;
    std::string              prefix;
    /// The other operand when it is backed too and read in matching blocks of the same last axis,
    /// in place of @ref other. Its slot is the one @ref backed does not fill.
    std::optional<BackedOperand> partner;
    std::vector<std::size_t>     partner_dims;
    /// Both operands are one tensor: one slab is read and serves both slots.
    bool shared{false};
};

/// The walks over the streamed axis, every one a RANGE: the slab keeps the axis at the block's
/// extent, a block of one included. AxisTiling's walks make a block of one a point, which drops
/// the axis, and a body built on that has no end bound for its views to stop at.
///
/// A summed letter's first block is a loop of its own: it is the one that applies the
/// destination's prefactor, and every later block adds.
std::vector<AxisWalk> streamed_walks(std::size_t extent, std::size_t block, bool summed) {
    std::vector<AxisWalk> out;
    std::size_t const     full = extent / block;
    if (full > 0) {
        if (summed && full > 1) {
            out.push_back(AxisWalk{.count = 1, .step = block, .offset = 0, .length = block, .range = true});
            out.push_back(AxisWalk{.count = full - 1, .step = block, .offset = block, .length = block, .range = true});
        } else {
            out.push_back(AxisWalk{.count = full, .step = block, .offset = 0, .length = block, .range = true});
        }
    }
    if (extent % block != 0) {
        out.push_back(AxisWalk{.count = 1, .step = block, .offset = full * block, .length = extent % block, .range = true});
    }
    return out;
}

/// The slab of @p backed's storage one loop's iterations walk: a run of its last axis.
std::shared_ptr<BackingWindow const> slab_window(BackedOperand const &backed, AxisWalk const &walk) {
    return std::make_shared<BackingWindow const>(
        BackingWindow{.backing = backed.backing,
                      .name    = backed.name,
                      .axes    = {},
                      .slab = BackingWindow::Slab{.count = walk.count, .step = walk.step, .offset = walk.offset, .length = walk.length}});
}

template <typename T>
RuntimeTensorView<T> &view_over(OtherOperand const &operand, std::string const &lo, std::string const &hi) {
    std::vector<ViewAxis> recipe = operand.base;
    for (std::size_t const p : operand.streamed) {
        recipe[p] = ViewAxis::range(BoundExpr(lo), BoundExpr(hi));
    }
    return operand.is_view ? view_runtime(*static_cast<RuntimeTensorView<T> *>(operand.object), std::move(recipe))
                           : view_runtime(*static_cast<RuntimeTensor<T> *>(operand.object), std::move(recipe));
}

/// Declare the slab one loop reads of @p backed, of @p dims with the last axis at the walk's
/// length, and record its read. The read follows the loop with cursors of its own rather than
/// through the parameters, which order a parameter-bound VIEW after its write and nothing else.
template <typename T>
RuntimeTensor<T> &read_slab(Graph &body, BackedOperand const &backed, std::vector<std::size_t> slab_dims, AxisWalk const &walk,
                            std::size_t loop, std::string const &prefix) {
    slab_dims.back() = walk.length;
    auto &slab =
        body.declare_runtime_tensor<T>(fmt::format("{}#slab{}:{}", backed.name, loop, backed.slot), slab_dims, /*intermediate=*/true);

    auto       &ctx     = CaptureContext::current();
    auto const  slab_id = ctx.get_or_register(slab);
    std::size_t bytes   = sizeof(T);
    for (std::size_t const extent : slab_dims) {
        bytes *= extent;
    }
    auto io = compute_graph::detail::backing_io(*backed.backing, slab_id, bytes);
    io.mode = DiskIOMode::Window;
    if (backed.box.empty()) {
        io.window = slab_window(backed, walk);
    } else {
        // A view's box, a block of its last axis at a time: the loop's bounds shifted to where the
        // box starts in the stored tensor, as parameters of their own, which order the read after
        // the loop writes them.
        AxisWalk shifted = walk;
        shifted.offset += last_offset(backed);
        auto const            bounds = declare_walk_bounds(body, 1, {shifted}, prefix, fmt::format("{}:box{}", loop, backed.slot));
        std::vector<ViewAxis> axes   = backed.box;
        axes.back()                  = ViewAxis::range(BoundExpr(bounds.start[0][0]), BoundExpr(bounds.end[0][0]));
        io.bound_params              = {bounds.start[0][0], bounds.end[0][0]};
        io.window =
            std::make_shared<BackingWindow const>(BackingWindow{.backing = backed.backing, .name = backed.name, .axes = std::move(axes)});
    }
    auto read = build_executor(OpKind::DiskRead, body.tensor(slab_id).dtype, slab_dims.size(), OpData{io}, body, {},
                               std::span<TensorId const>{&slab_id, 1});
    ctx.record(OpKind::DiskRead, fmt::format("read_slab({})", backed.name), {}, {slab_id}, std::move(read), std::move(io));
    return slab;
}

/// One loop's body: read the block's slab, of both operands when they are paired, then run the
/// contraction on it.
template <typename T>
void emit_body(Graph &body, Rewrite const &rw, AxisWalk const &walk, std::size_t loop) {
    CaptureGuard const guard(body);
    auto const         bounds = declare_walk_bounds(body, 1, {walk}, rw.prefix, fmt::format("{}", loop));
    std::string const &lo     = bounds.start[0][0];
    std::string const &hi     = bounds.end[0][0];

    auto                       &slab        = read_slab<T>(body, rw.backed, rw.dims, walk, loop, rw.prefix);
    auto const                 &slab_view   = view_runtime(slab, std::vector<ViewAxis>(slab.rank(), ViewAxis::full()));
    auto                       &destination = view_over<T>(rw.destination, lo, hi);
    RuntimeTensorView<T> const *other       = nullptr;
    if (rw.shared) {
        other = &slab_view;
    } else if (rw.partner.has_value()) {
        auto &partner_slab = read_slab<T>(body, *rw.partner, rw.partner_dims, walk, loop, rw.prefix);
        other              = &view_runtime(partner_slab, std::vector<ViewAxis>(partner_slab.rank(), ViewAxis::full()));
    } else {
        other = &view_over<T>(rw.other, lo, hi);
    }
    auto const &a = rw.backed.slot == 1 ? slab_view : *other;
    auto const &b = rw.backed.slot == 1 ? *other : slab_view;

    // Every block of a free letter writes its own slice, so each applies the prefactor; a summed
    // letter's blocks add into one destination, which only the first may scale.
    T const c_prefactor = (!rw.summed || loop == 0) ? as<T>(rw.c_prefactor) : T{1};
    compute_graph::detail::einsum_parsed(einsum_spec(rw.a, rw.b, rw.c, rw.conj_a, rw.conj_b, {}), c_prefactor, &destination,
                                         as<T>(rw.ab_prefactor), a, b);
}

/// Everything a streamed producer's loops are built from, copied out of the graph before the
/// node is removed.
struct WriteRewrite {
    BackedOperand            backed;
    std::vector<std::string> a;
    std::vector<std::string> b;
    std::vector<std::string> c;
    bool                     conj_a{false};
    bool                     conj_b{false};
    PrefactorScalar          ab_prefactor;
    OtherOperand             in_a;
    OtherOperand             in_b;
    std::vector<std::size_t> dims;
    std::size_t              block{1};
    std::string              label;
    std::string              prefix;
};

/// One loop's body: compute the block's slab of the destination, then write it to the storage.
template <typename T>
void emit_write_body(Graph &body, WriteRewrite const &rw, AxisWalk const &walk, std::size_t loop) {
    std::vector<std::size_t> slab_dims = rw.dims;
    slab_dims.back()                   = walk.length;
    auto &slab = body.declare_runtime_tensor<T>(fmt::format("{}#slab{}", rw.backed.name, loop), slab_dims, /*intermediate=*/true);

    CaptureGuard const guard(body);
    auto const         bounds = declare_walk_bounds(body, 1, {walk}, rw.prefix, fmt::format("{}", loop));
    std::string const &lo     = bounds.start[0][0];
    std::string const &hi     = bounds.end[0][0];

    auto       &slab_view = view_runtime(slab, std::vector<ViewAxis>(slab.rank(), ViewAxis::full()));
    auto const &a         = view_over<T>(rw.in_a, lo, hi);
    auto const &b         = view_over<T>(rw.in_b, lo, hi);
    compute_graph::detail::einsum_parsed(einsum_spec(rw.a, rw.b, rw.c, rw.conj_a, rw.conj_b, {}), T{0}, &slab_view, as<T>(rw.ab_prefactor),
                                         a, b);

    // The write follows the loop with cursors of its own, as a read does in emit_body.
    auto       &ctx     = CaptureContext::current();
    auto const  slab_id = ctx.get_or_register(slab);
    std::size_t bytes   = sizeof(T);
    for (std::size_t const extent : slab_dims) {
        bytes *= extent;
    }
    auto io    = compute_graph::detail::backing_io(*rw.backed.backing, slab_id, bytes);
    io.mode    = DiskIOMode::Window;
    io.window  = slab_window(rw.backed, walk);
    auto write = build_executor(OpKind::DiskWrite, body.tensor(slab_id).dtype, slab_dims.size(), OpData{io}, body,
                                std::span<TensorId const>{&slab_id, 1}, {});
    ctx.record(OpKind::DiskWrite, fmt::format("write_slab({})", rw.backed.name), {slab_id}, {}, std::move(write), std::move(io));
}

/// Mark for removal the View node @p view_node that made @p view, unless a node other than
/// @p node or the view itself uses it.
///
/// Through the EFFECTIVE io, because a loop or a branch lists none of the tensors its body uses
/// and a view read only there would otherwise look unused.
void drop_view_if_unused(Graph &graph, std::vector<bool> &remove, std::size_t node, std::optional<std::size_t> view_node, TensorId view) {
    if (!view_node) {
        return;
    }
    auto const &nodes  = graph.nodes();
    bool const  shared = std::ranges::any_of(std::views::iota(std::size_t{0}, nodes.size()), [&](std::size_t j) {
        if (j == node || j == *view_node) {
            return false;
        }
        auto const [reads, writes] = graph.effective_io(nodes[j]);
        return std::ranges::find(reads, view) != reads.end() || std::ranges::find(writes, view) != writes.end();
    });
    if (!shared) {
        remove[*view_node] = true;
    }
}

/// The extents of a block of @p block along the last of @p dims, every other axis whole.
std::vector<std::size_t> last_axis_block(std::vector<std::size_t> dims, std::size_t block) {
    dims.back() = block;
    return dims;
}

/// Whether two backed operands of one contraction can be read in matching blocks of their last
/// axes: the same letter ends both, appears once in each and at most once in the output, the two
/// axes have one extent, and no permutation operator reorders anything.
bool pairable(EinsumDescriptor const &desc, BackedOperand const &a, BackedOperand const &b) {
    if ((!a.full && a.box.empty()) || (!b.full && b.box.empty())) {
        return false;
    }
    auto const lists = einsum_index_lists(desc);
    if (!lists.operators.empty() || lists.a.empty() || lists.b.empty() || lists.a.back() != lists.b.back()) {
        return false;
    }
    std::string const &letter = lists.a.back();
    if (occurrences(lists.a, letter) != 1 || occurrences(lists.b, letter) != 1 || occurrences(lists.c, letter) > 1) {
        return false;
    }
    auto const &da = a.dims;
    auto const &db = b.dims;
    return !da.empty() && !db.empty() && da.back() == db.back() && da.back() > 0 && a.backing->dtype == b.backing->dtype;
}

/// The bytes an operand of a backed tensor spans: the whole tensor, or the view's box.
std::size_t operand_bytes(BackedOperand const &operand) {
    std::size_t elements = 1;
    std::size_t stored   = 1;
    for (std::size_t const extent : operand.backing->dims) {
        stored *= extent;
    }
    for (std::size_t const extent : operand.dims) {
        elements *= extent;
    }
    return stored == 0 ? 0 : detail::stored_bytes(*operand.backing) / stored * elements;
}

/// The extents of one block of an operand in the stored tensor's axes, and which of them are whole.
std::pair<std::vector<std::size_t>, std::vector<bool>> stored_block(BackedOperand const &operand, std::size_t block) {
    std::vector<std::size_t> extents = operand.dims;
    extents.back()                   = block;
    std::vector<bool> whole(extents.size());
    for (std::size_t p = 0; p < extents.size(); ++p) {
        whole[p] = p < operand.backing->dims.size() && extents[p] == operand.backing->dims[p];
    }
    return {extents, whole};
}

/// Which axes a block of @p block along the last of @p dims covers whole.
std::vector<bool> last_axis_whole(std::vector<std::size_t> const &dims, std::size_t block) {
    std::vector<bool> out(dims.size(), true);
    out.back() = block == dims.back();
    return out;
}

} // namespace

std::size_t SlabStreaming::budget() const {
    if (_budget_override >= 0) {
        return static_cast<std::size_t>(_budget_override);
    }
    return detail::budget_share();
}

bool SlabStreaming::transform(Graph &graph) {
    _stats.root = &graph;
    _held_in.clear();
    plan_box_groups(graph);
    bool const moved = walk(graph, Backed{}, 1.0);
    // A write-backed tensor its writers now produce only into its storage, in this graph or in a
    // body below it, leaves its readers here without an in-graph writer. They read it filled from
    // the storage, which the storage's key orders after every write. The program-order check looks
    // at the top-level graph only, whose ids these are.
    for (auto const &[tid, handle] : graph.tensors_map()) {
        if (!handle.backing || !handle.backing->write || handle.backing->update || handle.tensor_ptr == nullptr ||
            compute_graph::detail::written_in_memory(graph, handle.tensor_ptr) ||
            !compute_graph::detail::written_to_storage(graph, *handle.backing)) {
            continue;
        }
        for (auto const &reader : graph.nodes()) {
            for (TensorId const input : reader.inputs) {
                TensorHandle const *owner = graph.find_tensor(graph.buffer_of(input));
                if (owner != nullptr && owner->tensor_ptr == handle.tensor_ptr &&
                    std::ranges::find(_stats.compensated, std::pair{reader.id, input}) == _stats.compensated.end()) {
                    _stats.compensated.emplace_back(reader.id, input);
                }
            }
        }
    }
    for (void const *object : _grouped) {
        if (compute_graph::detail::written_in_memory(graph, object)) {
            TensorHandle const *handle = graph.find_tensor_by_ptr(object);
            EINSUMS_THROW_EXCEPTION(std::logic_error,
                                    "SlabStreaming decided the writers of '{}' together, but one of them still writes it in memory, and "
                                    "storing it after that writer would overwrite the boxes the others streamed",
                                    handle != nullptr ? handle->name : std::string{"?"});
        }
    }
    choose_orders();
    record_decisions();
    return moved;
}

void SlabStreaming::plan_box_groups(Graph &root) {
    _grouped.clear();
    std::size_t const cap = budget();
    if (cap == 0) {
        return;
    }
    using Interval = std::pair<std::int64_t, std::int64_t>;
    for (auto const &[tid, handle] : root.tensors_map()) {
        if (!handle.backing || !handle.backing->write || handle.tensor_ptr == nullptr ||
            (handle.backing->update && update_read_after_write(root, handle.tensor_ptr))) {
            continue;
        }
        TensorBacking const &backing = *handle.backing;
        std::size_t const    element = compute_graph::detail::dispatch_scalar_type(backing.dtype, []<typename T>(T) { return sizeof(T); });
        std::size_t          whole   = element;
        for (std::size_t const extent : backing.dims) {
            whole *= extent;
        }
        auto const writers = compute_graph::detail::memory_writers(root, handle.tensor_ptr);
        // One writer needs no partner's consent, and a tensor that fits is held whole anyway.
        if (writers.size() < 2 || whole <= cap) {
            continue;
        }
        // Each writer: a contraction writing a box straight over the tensor that stream_box would
        // move, and the interval each axis of that box stays in. Statements that write one view in
        // turn, as the terms of a robust fit add into one block, fill one box: stream_box gathers
        // them, so their box is counted once.
        std::vector<std::vector<Interval>>                 boxes;
        std::vector<std::pair<Graph const *, std::size_t>> made_by;
        bool                                               together = true;
        for (auto const &[graph, index] : writers) {
            Node const &node = graph->nodes()[index];
            auto const *desc = node.op_data.get_if<EinsumDescriptor>();
            if (node.kind != OpKind::Einsum || desc == nullptr || node.outputs.size() != 1 || node.inputs.size() < 2) {
                together = false;
                break;
            }
            auto const          view_node = producing_view(*graph, node.outputs[0]);
            auto const         *view      = view_node ? graph->nodes()[*view_node].op_data.get_if<ViewDescriptor>() : nullptr;
            TensorHandle const *parent    = view != nullptr ? graph->find_tensor(view->parent_id) : nullptr;
            if (view == nullptr || parent == nullptr || parent->is_tensor_view || parent->tensor_ptr != handle.tensor_ptr ||
                !view->permutation.empty() || view->axes.size() != backing.dims.size() ||
                !stream_box(*graph, *view_node, handle.name, handle.backing, node.label, index, /*grouped=*/true, /*dry_run=*/true)) {
                together = false;
                break;
            }
            if (std::ranges::find(made_by, std::pair<Graph const *, std::size_t>{graph, *view_node}) != made_by.end()) {
                continue;
            }
            made_by.emplace_back(graph, *view_node);
            std::vector<Interval> box;
            for (std::size_t p = 0; p < view->axes.size(); ++p) {
                auto const        &axis   = view->axes[p];
                std::int64_t const extent = static_cast<std::int64_t>(backing.dims[p]);
                if (axis.kind == ViewAxis::Kind::Range && axis.lo.is_const() && axis.hi.is_const()) {
                    box.emplace_back(axis.lo.const_value(), axis.hi.const_value());
                } else if (axis.kind == ViewAxis::Kind::Drop && axis.lo.is_const()) {
                    box.emplace_back(axis.lo.const_value(), axis.lo.const_value() + 1);
                } else if (axis.kind != ViewAxis::Kind::Full && axis.within) {
                    box.push_back(*axis.within);
                } else {
                    box.emplace_back(0, extent);
                }
            }
            boxes.push_back(std::move(box));
        }
        // Two boxes cannot meet when some axis keeps them apart.
        for (std::size_t a = 0; together && a < boxes.size(); ++a) {
            for (std::size_t b = a + 1; together && b < boxes.size(); ++b) {
                together = std::ranges::any_of(std::views::iota(std::size_t{0}, boxes[a].size()), [&](std::size_t p) {
                    return boxes[a][p].second <= boxes[b][p].first || boxes[b][p].second <= boxes[a][p].first;
                });
            }
        }
        if (together) {
            _grouped.insert(handle.tensor_ptr);
            _stats.group_lines.emplace_back(
                fmt::format("SlabStreaming: '{}' is written by {} statements in {} boxes that cannot meet, so each box streams into "
                            "the storage once its writers are done",
                            handle.name, writers.size(), boxes.size()),
                Decision{.tensors = {handle.name},
                         .facts   = {Fact{.name = "writers", .value = static_cast<double>(writers.size())},
                                     Fact{.name = "boxes", .value = static_cast<double>(boxes.size())}}});
        }
    }
}

// NOLINTNEXTLINE(misc-no-recursion): sub-graphs nest.
bool SlabStreaming::walk(Graph &graph, Backed backed, double replays) {
    // What the enclosing graph saw, then this graph's own backed tensors: a body's handle for a
    // parent's backed tensor carries no backing, so the object is what identifies it.
    for (auto const &[tid, handle] : graph.tensors_map()) {
        if (handle.backing && handle.tensor_ptr != nullptr) {
            backed.insert_or_assign(handle.tensor_ptr, BackedEntry{.name = handle.name, .backing = handle.backing});
        }
    }

    _replays   = replays;
    bool moved = !backed.empty() && stream_graph(graph, backed);

    // Each body learns whether a write-backed tensor is written in memory anywhere OUTSIDE it:
    // above it, or in a sibling body it cannot see. Decided for each body just before it is walked:
    // a sibling walked earlier is seen as it ends up, so one that now writes the tensor only to its
    // storage no longer counts, and the disk keys order this body's reads after those writes; one
    // walked later is seen as captured, which keeps the answer conservative.
    struct Body {
        Graph      *graph;
        double      replays;
        std::size_t position;
    };
    std::vector<Body> bodies;
    auto             &nodes = graph.nodes();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        // How often a body runs per replay of the root: a loop's runs up to its bound once for each
        // time the graph holding it does, and a setup or a branch at most once.
        auto const  *loop         = nodes[i].op_data.get_if<LoopDescriptor>();
        double const body_replays = loop != nullptr ? replays * static_cast<double>(loop->max_iterations) : replays;
        graph.for_each_child(i, [&](Graph &sub) { bodies.push_back(Body{.graph = &sub, .replays = body_replays, .position = i}); });
    }
    for (auto const &[body, body_replays, position] : bodies) {
        Backed inherited = backed;
        if (auto const held = _held_in.find(body); held != _held_in.end()) {
            for (void const *object : held->second) {
                if (auto const entry = inherited.find(object); entry != inherited.end()) {
                    entry->second.held = true;
                }
            }
        }
        for (auto &[object, entry] : inherited) {
            if (entry.backing->write) {
                entry.written_outside = entry.written_outside || compute_graph::detail::written_in_memory(graph, object, body);
            }
            // A body at or after the first write of an update-backed tensor, or one that writes it
            // itself, reads it after a write: from memory, never from the storage, which still holds
            // the value the replay started from. A loop body that writes it reads the write of its
            // previous iteration, which this covers too.
            if (entry.backing->update) {
                entry.update_after = entry.update_after || position >= first_writer(graph, object);
            }
        }
        moved = walk(*body, std::move(inherited), body_replays) || moved;
    }
    return moved;
}

void SlabStreaming::note_box(std::shared_ptr<TensorBacking const> const &backing, std::string const &name, std::vector<std::size_t> extents,
                             std::vector<bool> whole_axis, double count) {
    _stats.box_uses.push_back(
        BoxUse{.backing = backing, .name = name, .extents = std::move(extents), .whole_axis = std::move(whole_axis), .count = count});
}

void SlabStreaming::choose_orders() {
    std::vector<std::shared_ptr<TensorBacking const>> backings;
    for (auto const &use : _stats.box_uses) {
        if (std::ranges::find(backings, use.backing) == backings.end()) {
            backings.push_back(use.backing);
        }
    }
    for (auto const &backing : backings) {
        std::size_t const rank = backing->dims.size();
        std::string const name = std::ranges::find_if(_stats.box_uses, [&](BoxUse const &use) { return use.backing == backing; })->name;
        std::vector<std::size_t> current = declared_order(rank);
        if (backing->stored_order) {
            if (auto now = backing->stored_order(); now.size() == rank) {
                current = std::move(now);
            }
        }
        _stats.orders[name] = current;
        // The runs every box of the tensor this program moves costs per replay, stored in an order.
        auto const cost = [&](std::vector<std::size_t> const &order) {
            double total = 0.0;
            for (auto const &use : _stats.box_uses) {
                if (use.backing == backing) {
                    total += use.count * static_cast<double>(runs_in(order, use.extents, use.whole_axis));
                }
            }
            return total;
        };
        // Every order, from the declared one, which a tie keeps; at most 8! of them.
        std::vector<std::size_t> best      = declared_order(rank);
        double                   best_cost = cost(best);
        for (std::vector<std::size_t> order = best; std::ranges::next_permutation(order).found;) {
            if (double const c = cost(order); c < best_cost) {
                best      = order;
                best_cost = c;
            }
        }
        double const now_cost = cost(current);
        if (best_cost >= now_cost) {
            continue;
        }
        if (backing->reorder && backing->reorder(best)) {
            _stats.orders[name] = best;
            _stats.order_lines.push_back(
                Decision{.code = std::string{OrderChosen.code},
                         .text = fmt::format("SlabStreaming: stores '{}' with its axes in the order [{}], in which the boxes this program "
                                             "moves of it are {:.0f} run(s) per replay rather than {:.0f}",
                                             name, fmt::join(best, ","), best_cost, now_cost),
                         .tensors = {name},
                         .facts   = {Fact{.name = "runs", .value = best_cost}, Fact{.name = "runs_declared", .value = now_cost}}});
        } else if (now_cost >= 2.0 * best_cost) {
            // The order is not this program's to choose: say what it costs, and how to change it
            // where the tensor is written.
            _stats.order_lines.push_back(Decision{
                .code    = std::string{OrderAdvised.code},
                .text    = fmt::format("SlabStreaming: '{}' is stored with its axes in the order [{}], in which the boxes this "
                                       "program moves of it are {:.0f} run(s) per replay; stored in the order [{}] they would be "
                                       "{:.0f}. Pass order=[{}] to the backing it is written through to store it so",
                                       name, fmt::join(current, ","), now_cost, fmt::join(best, ","), best_cost, fmt::join(best, ",")),
                .tensors = {name},
                .facts   = {Fact{.name = "runs", .value = now_cost}, Fact{.name = "runs_best", .value = best_cost}}});
        }
    }
}

std::vector<std::size_t> SlabStreaming::stored_order(std::string const &name) const {
    auto const hit = _stats.orders.find(name);
    return hit == _stats.orders.end() ? std::vector<std::size_t>{} : hit->second;
}

bool SlabStreaming::stream_graph(Graph &graph, Backed const &backed) {
    std::size_t const cap = budget();
    if (cap == 0) {
        note_skip(NoBudget);
        return false;
    }

    bool moved = false;
    // One rewrite at a time: each renumbers the nodes, and a rewritten contraction's loop reads a
    // slab, not a backed tensor, so it is never a candidate again. Every round examines the graph
    // from the start, so what a round declined before its rewrite is withdrawn: the round that
    // rewrites nothing says it again of the graph the pass leaves.
    for (bool again = true; again;) {
        again                   = false;
        std::size_t const mark  = num_decisions();
        auto             &nodes = graph.nodes();
        for (std::size_t i = 0; i < nodes.size() && !again; ++i) {
            Node const &node = nodes[i];
            if (node.kind != OpKind::Einsum || node.outputs.size() != 1 || node.inputs.size() < 2) {
                continue;
            }
            auto const *desc = node.op_data.get_if<EinsumDescriptor>();
            if (desc == nullptr) {
                continue;
            }
            // A contraction that produces a write-backed tensor is a write candidate, whatever it reads.
            // Written a box at a time, it is a new node the next round reads from; written in memory,
            // what it reads may still be read from storage.
            if (auto const out = backed_operand(graph, backed, node.outputs[0], 0); out && out->backing->write) {
                if (stream_write(graph, backed, i, cap)) {
                    moved = true;
                    again = true;
                    continue;
                }
            }
            auto const in_a = backed_operand(graph, backed, node.inputs[0], 1);
            auto const in_b = backed_operand(graph, backed, node.inputs[1], 2);
            if (!in_a && !in_b) {
                continue;
            }
            auto const where = fmt::format("node '{}'", node.label);
            // Whether a backed operand is read from its storage here at all, noting why not when not
            // unless @p quiet. One that is not is held in memory here, as any operand is.
            auto const readable = [&](BackedOperand const &use, bool quiet = false) {
                if (use.held) {
                    if (!quiet) {
                        note_skip(HeldBeside, where, Decision{.tensors = {use.name}});
                    }
                    return false;
                }
                // An update-backed tensor's storage holds the value the replay started from until the
                // replay ends, so it is read from there exactly by the readers before its first write.
                if (use.backing->update) {
                    if (use.update_after || i >= first_writer(graph, use.object)) {
                        if (!quiet) {
                            note_skip(ReadAfterUpdate, where, Decision{.tensors = {use.name}});
                        }
                        return false;
                    }
                } else if (use.backing->write && (use.written_outside || compute_graph::detail::written_in_memory(graph, use.object))) {
                    // A write-backed tensor's storage holds it only once it has been produced there.
                    // Produced in memory anywhere, it is read from memory, and stored after its last writer.
                    if (!quiet) {
                        note_skip(ProducedInMemory, where, Decision{.tensors = {use.name}});
                    }
                    return false;
                }
                if (std::size_t const bytes = detail::stored_bytes(*use.backing); bytes <= cap) {
                    if (!quiet) {
                        note_skip(FitsBudget, fmt::format("{}: '{}' is {} bytes against {}", where, use.name, bytes, cap),
                                  Decision{.tensors = {use.name}});
                    }
                    return false;
                }
                return true;
            };
            // A box a loop's view names is read on its own, whatever the other operand is, so both
            // operands may be read so: two views of one tensor among them, as (ae|bf) = Bvv Bvv
            // inside a loop over Q is. One is rewritten now, and the next round sees it as a buffer
            // and takes the other. Only the pass's own loop over a last axis reads one backed
            // operand at a time.
            // Both operands backed, but one held in memory anyway (it fits, or it was written there):
            // that one is an ordinary operand, and the other is read from storage on its own below.
            bool const           a_read = in_a && readable(*in_a, true);
            bool const           b_read = in_b && readable(*in_b, true);
            BackedOperand const *larger = nullptr;
            bool                 paired = false;
            if (in_a && in_b && a_read && b_read) {
                // Both read whole or through fixed boxes, the same letter last in each: both are read
                // in matching blocks of it, so neither is held, unless what the two span fits the
                // budget and is better read once. One operand on both sides, the same tensor through
                // the same box, is read once a block and the slab serves both slots.
                if (pairable(*desc, *in_a, *in_b)) {
                    bool const        one   = in_a->object == in_b->object && in_a->full == in_b->full && same_box(in_a->box, in_b->box);
                    std::size_t const spans = operand_bytes(*in_a) + (one ? 0 : operand_bytes(*in_b));
                    paired                  = spans > cap;
                }
            }
            if (in_a && in_b && a_read && b_read && !paired) {
                bool streamed = false;
                for (BackedOperand const *box : {&*in_a, &*in_b}) {
                    if (!box->full && box->view_node && readable(*box) &&
                        stream_box(graph, *box->view_node, box->name, box->backing, describe(node, *desc), std::nullopt)) {
                        streamed = true;
                        break;
                    }
                }
                if (streamed) {
                    moved = true;
                    again = true;
                    continue;
                }

                // Otherwise the larger is read a slab at a time and the smaller held, which holds less
                // than both. One tensor on both sides is held for one side anyway, and a slab of it
                // read beside that would read it twice.
                if (!paired && (!in_a->full || !in_b->full || in_a->object == in_b->object)) {
                    note_skip(BothBacked, where, Decision{.tensors = {in_a->name, in_b->name}});
                    continue;
                }
                if (!paired) {
                    larger = detail::stored_bytes(*in_b->backing) > detail::stored_bytes(*in_a->backing) ? &*in_b : &*in_a;
                }
            }
            BackedOperand const &use = paired ? *in_a : larger != nullptr ? *larger : in_a && (!in_b || a_read || !b_read) ? *in_a : *in_b;
            auto const          &backing = *use.backing;
            if (!readable(use)) {
                continue;
            }
            // A view that slices the tensor names the box this contraction needs, and a loop around
            // it (AxisTiling's, typically) has already chosen that box. It is read as it stands,
            // every time the view would have been made, rather than a loop of this pass's own. A
            // fixed box over the budget is one no loop chose, as a block of an integral read by a
            // contraction whose result is small, which nothing slices: it is read in blocks of its
            // last axis, as the whole tensor would be.
            bool const box_over = !use.full && !use.box.empty() && operand_bytes(use) > cap;
            if (!use.full && !paired && !box_over) {
                if (!use.view_node) {
                    note_skip(UnseenView, where, Decision{.tensors = {use.name}});
                } else if (stream_box(graph, *use.view_node, use.name, use.backing, describe(node, *desc), std::nullopt)) {
                    moved = true;
                    again = true;
                }
                continue;
            }

            auto const lists = einsum_index_lists(*desc);
            if (!lists.operators.empty()) {
                note_skip(PermutationOperators, where, Decision{.tensors = {use.name}});
                continue;
            }
            auto const &mine = use.slot == 1 ? lists.a : lists.b;
            if (mine.empty() || use.dims.empty() || use.dims.back() == 0) {
                note_skip(NoLastAxis, where, Decision{.tensors = {use.name}});
                continue;
            }
            std::string const letter = mine.back();
            auto const       &theirs = use.slot == 1 ? lists.b : lists.a;
            if (occurrences(mine, letter) != 1 || occurrences(theirs, letter) > 1 || occurrences(lists.c, letter) > 1) {
                note_skip(RepeatedLetter, where, Decision{.tensors = {use.name}});
                continue;
            }

            TensorId const      other_id    = use.slot == 1 ? node.inputs[1] : node.inputs[0];
            TensorHandle const *destination = graph.find_tensor(node.outputs[0]);
            TensorHandle const *other       = graph.find_tensor(other_id);
            if (destination == nullptr || other == nullptr || destination->dtype != backing.dtype || other->dtype != backing.dtype) {
                note_skip(ElementType, where, Decision{.tensors = {use.name}});
                continue;
            }
            // An empty operand leaves nothing to compute, and the captured contraction applies the
            // destination's prefactor on its own.
            auto const empty = [](TensorHandle const &handle) {
                return std::ranges::find(handle.dims, std::size_t{0}) != handle.dims.end();
            };
            if (empty(*destination) || empty(*other)) {
                note_skip(EmptyOperand, where, Decision{.tensors = {use.name}});
                continue;
            }
            std::string why;
            // A paired operand is read a slab at a time like the backed one, so it is never viewed.
            auto const other_view =
                paired ? std::optional<OtherOperand>{OtherOperand{}} : underlying(graph, other_id, positions_of(theirs, letter), why);
            auto const destination_view =
                other_view ? underlying(graph, node.outputs[0], positions_of(lists.c, letter), why) : std::nullopt;
            if (!other_view || !destination_view) {
                // Read in blocks it cannot be, but a box of the tensor can still be read as the box,
                // which holds the box rather than the whole tensor: a pair dot of two blocks of F, or
                // a contraction whose other operand is itself a block of the letter, loaded all of F.
                bool boxed = false;
                for (BackedOperand const *box : {&use, paired ? &*in_b : nullptr}) {
                    if (box != nullptr && !box->full && box->view_node && readable(*box, /*quiet=*/true) &&
                        stream_box(graph, *box->view_node, box->name, box->backing, describe(node, *desc), std::nullopt)) {
                        boxed = true; // the graph changed under the indices: the walk comes back for the other
                        break;
                    }
                }
                if (boxed) {
                    moved = true;
                    again = true;
                    continue;
                }
                note_skip(Reason{OperandNotViewable.code, why + ", so the backed operand is loaded whole"}, where,
                          Decision{.tensors = {use.name}});
                continue;
            }

            Rewrite rw;
            rw.backed             = use;
            rw.a                  = lists.a;
            rw.b                  = lists.b;
            rw.c                  = lists.c;
            rw.conj_a             = desc->conj_a;
            rw.conj_b             = desc->conj_b;
            rw.c_prefactor        = desc->c_prefactor;
            rw.ab_prefactor       = desc->ab_prefactor;
            rw.other              = *other_view;
            rw.destination        = *destination_view;
            rw.dims               = use.dims;
            rw.summed             = rw.destination.streamed.empty();
            std::size_t per_index = operand_bytes(use) / use.dims.back();
            if (paired) {
                rw.partner      = *in_b;
                rw.shared       = in_a->object == in_b->object && in_a->full == in_b->full && same_box(in_a->box, in_b->box);
                rw.partner_dims = in_b->dims;
                if (!rw.shared) {
                    per_index += operand_bytes(*in_b) / in_b->dims.back();
                }
            }
            rw.block  = std::clamp<std::size_t>(cap / std::max<std::size_t>(per_index, 1), 1, use.dims.back());
            rw.label  = node.label;
            rw.prefix = fmt::format("slab:{}", _stats.num_streamed);

            // The node goes, and with it every view it read or wrote that nothing else uses: the
            // loop views the tensors underneath directly, and a view left behind of the backed
            // tensor would name it and have it loaded whole after all.
            std::vector<bool> remove(nodes.size(), false);
            remove[i] = true;
            drop_view_if_unused(graph, remove, i, use.view_node, use.operand);
            if (paired) {
                drop_view_if_unused(graph, remove, i, in_b->view_node, in_b->operand);
            }
            drop_view_if_unused(graph, remove, i, rw.other.view_node, other_id);
            drop_view_if_unused(graph, remove, i, rw.destination.view_node, node.outputs[0]);
            auto const below = static_cast<std::size_t>(std::count(remove.begin(), remove.begin() + static_cast<std::ptrdiff_t>(i), true));

            // A rough count for the report: two flops per term of the full contraction.
            double flops = 2.0;
            {
                std::map<std::string, std::size_t> extent_of;
                auto const note_extents = [&](std::vector<std::string> const &letters, std::vector<std::size_t> const &dims) {
                    for (std::size_t p = 0; p < letters.size() && p < dims.size(); ++p) {
                        extent_of[letters[p]] = dims[p];
                    }
                };
                note_extents(mine, use.dims);
                note_extents(theirs, other->dims);
                note_extents(lists.c, destination->dims);
                for (auto const &[name, extent] : extent_of) {
                    flops *= static_cast<double>(extent);
                }
            }

            // The smaller of two backed operands, which the loops read from memory.
            void const *const held = larger == nullptr ? nullptr : larger == &*in_a ? in_b->object : in_a->object;
            graph.replace_nodes(remove, {});
            std::size_t const position = i - below;
            auto const        walks    = streamed_walks(use.dims.back(), rw.block, rw.summed);
            compute_graph::detail::dispatch_scalar_type(backing.dtype, [&]<typename T>(T) {
                for (std::size_t l = 0; l < walks.size(); ++l) {
                    std::size_t const iterations = walk_iterations({walks[l]});
                    Graph &body = graph.add_loop_at(fmt::format("SlabStreaming#{}", l), iterations,
                                                    PredExpr::iteration(CmpOp::Lt, BoundExpr(static_cast<std::int64_t>(iterations) - 1)),
                                                    position + l);
                    emit_body<T>(body, rw, walks[l], l);
                    if (held != nullptr) {
                        _held_in[&body].push_back(held);
                    }
                }
            });

            double const      reads        = _replays * std::ceil(static_cast<double>(use.dims.back()) / static_cast<double>(rw.block));
            std::string const partner_name = paired ? in_b->name : std::string{};
            _stats.records.push_back(Record{.tensor  = use.name,
                                            .label   = rw.label,
                                            .extent  = use.dims.back(),
                                            .block   = rw.block,
                                            .bytes   = operand_bytes(use),
                                            .flops   = flops,
                                            .summed  = rw.summed,
                                            .partner = partner_name,
                                            .shared  = rw.shared});
            {
                auto const [extents, whole_axis] = stored_block(use, rw.block);
                note_box(use.backing, use.name, extents, whole_axis, reads);
            }
            _stats.streamed.push_back(use.name);
            _stats.blocks.push_back(static_cast<std::int64_t>(rw.block));
            if (paired && !rw.shared) {
                auto const [extents, whole_axis] = stored_block(*in_b, rw.block);
                note_box(in_b->backing, in_b->name, extents, whole_axis, reads);
                _stats.streamed.push_back(in_b->name);
                _stats.blocks.push_back(static_cast<std::int64_t>(rw.block));
            }
            ++_stats.num_streamed;
            report(1, fmt::format("streamed '{}' into '{}' in blocks of {} along its last axis ({} {})", use.name, rw.label, rw.block,
                                  rw.summed ? "summed," : "kept by the output,",
                                  walks.size() == 1 ? "one loop" : fmt::format("{} loops", walks.size())));
            moved = true;
            again = true;
        }
        if (again) {
            retract_declines(mark);
        }
    }
    return moved;
}

bool SlabStreaming::stream_write(Graph &graph, Backed const &backed, std::size_t index, std::size_t cap) {
    auto       &nodes = graph.nodes();
    Node const &node  = nodes[index];
    auto const *desc  = node.op_data.get_if<EinsumDescriptor>();
    auto const  out   = backed_operand(graph, backed, node.outputs[0], 0);
    if (desc == nullptr || !out) {
        return false;
    }
    auto const        where   = fmt::format("node '{}'", node.label);
    auto const       &backing = *out->backing;
    std::string const decline = "so it is computed in memory and stored after its last writer";

    std::size_t const element = compute_graph::detail::dispatch_scalar_type(backing.dtype, []<typename T>(T) { return sizeof(T); });
    std::size_t       whole   = element;
    for (std::size_t const extent : backing.dims) {
        whole *= extent;
    }
    // The storage of an update-backed tensor holds the value the replay started from until the
    // replay ends. Written whole, or read after a write, which wants the value written here, it is
    // produced in memory, stored whole after its last writer and published at the end of the
    // replay. A box written into it streams as into any write backing: the storage starts the
    // replay's new value as the old one, so what no box writes keeps its value.
    if (backing.update && out->full) {
        note_skip(WriteUpdateBacked, where, Decision{.tensors = {out->name}});
        return false;
    }
    if (backing.update && update_read_after_write(*_stats.root, out->object)) {
        note_skip(UpdateReadAfterWrite, where, Decision{.tensors = {out->name}});
        return false;
    }
    if (whole <= cap) {
        note_skip(WriteFitsBudget, fmt::format("{}: '{}' is {} bytes against {}", where, out->name, whole, cap),
                  Decision{.tensors = {out->name}});
        return false;
    }
    bool const grouped = _grouped.contains(out->object);
    if (out->written_outside && !grouped) {
        note_skip(WrittenElsewhere, where, Decision{.tensors = {out->name}});
        return false;
    }
    // A view that slices the tensor names the box this contraction produces, and a loop around it
    // has chosen that box: every statement here that writes the view writes into a buffer of its
    // size, which is stored once after the last of them, and read first when the first one adds.
    if (!out->full) {
        if (!out->view_node) {
            note_skip(WriteUnseenView, where, Decision{.tensors = {out->name}});
            return false;
        }
        return stream_box(graph, *out->view_node, out->name, out->backing, describe(node, *desc), index, grouped);
    }
    // The storage then holds the tensor only if this contraction is all that produces it: it
    // overwrites every element, and nothing else writes the tensor in memory.
    if (!is_zero(desc->c_prefactor)) {
        note_skip(WriteAddsInto, where, Decision{.tensors = {out->name}});
        return false;
    }
    if (compute_graph::detail::written_in_memory(graph, out->object, nullptr, &node)) {
        note_skip(WrittenElsewhere, where, Decision{.tensors = {out->name}});
        return false;
    }
    // The pass's own loop over the last axis reads its operands whole or a slab of that axis at a
    // time, and has no place for a second tensor read from storage. A box a loop's view names is
    // written above whatever the contraction reads, since the box it reads is read on its own.
    if (backed_operand(graph, backed, node.inputs[0], 1) || backed_operand(graph, backed, node.inputs[1], 2)) {
        note_skip(WriteReadsBacked, where, Decision{.tensors = {out->name}});
        return false;
    }
    auto const lists = einsum_index_lists(*desc);
    if (!lists.operators.empty()) {
        note_skip(WritePermutationOperators, where, Decision{.tensors = {out->name}});
        return false;
    }
    if (lists.c.empty() || backing.dims.empty() || backing.dims.back() == 0) {
        note_skip(WriteNoLastAxis, where, Decision{.tensors = {out->name}});
        return false;
    }
    std::string const letter = lists.c.back();
    if (occurrences(lists.c, letter) != 1 || occurrences(lists.a, letter) > 1 || occurrences(lists.b, letter) > 1) {
        note_skip(WriteRepeatedLetter, where, Decision{.tensors = {out->name}});
        return false;
    }
    TensorHandle const *a = graph.find_tensor(node.inputs[0]);
    TensorHandle const *b = graph.find_tensor(node.inputs[1]);
    if (a == nullptr || b == nullptr || a->dtype != backing.dtype || b->dtype != backing.dtype) {
        note_skip(WriteElementType, where, Decision{.tensors = {out->name}});
        return false;
    }
    auto const empty = [](TensorHandle const &handle) { return std::ranges::find(handle.dims, std::size_t{0}) != handle.dims.end(); };
    if (empty(*a) || empty(*b)) {
        note_skip(WriteEmptyOperand, where, Decision{.tensors = {out->name}});
        return false;
    }
    std::string why;
    auto const  in_a = underlying(graph, node.inputs[0], positions_of(lists.a, letter), why);
    auto const  in_b = in_a ? underlying(graph, node.inputs[1], positions_of(lists.b, letter), why) : std::nullopt;
    if (!in_a || !in_b) {
        note_skip(Reason{WriteOperandNotViewable.code, fmt::format("{}, {}", why, decline)}, where, Decision{.tensors = {out->name}});
        return false;
    }

    WriteRewrite rw;
    rw.backed                   = *out;
    rw.a                        = lists.a;
    rw.b                        = lists.b;
    rw.c                        = lists.c;
    rw.conj_a                   = desc->conj_a;
    rw.conj_b                   = desc->conj_b;
    rw.ab_prefactor             = desc->ab_prefactor;
    rw.in_a                     = *in_a;
    rw.in_b                     = *in_b;
    rw.dims                     = backing.dims;
    std::size_t const per_index = whole / backing.dims.back();
    rw.block                    = std::clamp<std::size_t>(cap / std::max<std::size_t>(per_index, 1), 1, backing.dims.back());
    rw.label                    = node.label;
    rw.prefix                   = fmt::format("slab:{}", _stats.num_streamed);

    double flops = 2.0;
    {
        std::map<std::string, std::size_t> extent_of;
        auto const note_extents = [&](std::vector<std::string> const &letters, std::vector<std::size_t> const &dims) {
            for (std::size_t p = 0; p < letters.size() && p < dims.size(); ++p) {
                extent_of[letters[p]] = dims[p];
            }
        };
        note_extents(lists.a, a->dims);
        note_extents(lists.b, b->dims);
        note_extents(lists.c, backing.dims);
        for (auto const &[name, extent] : extent_of) {
            flops *= static_cast<double>(extent);
        }
    }

    // The node goes, with every view it used that nothing else does: the loops view the inputs'
    // tensors directly, and the destination exists only in storage.
    std::vector<bool> remove(nodes.size(), false);
    remove[index] = true;
    drop_view_if_unused(graph, remove, index, out->view_node, node.outputs[0]);
    drop_view_if_unused(graph, remove, index, rw.in_a.view_node, node.inputs[0]);
    drop_view_if_unused(graph, remove, index, rw.in_b.view_node, node.inputs[1]);
    auto const below = static_cast<std::size_t>(std::count(remove.begin(), remove.begin() + static_cast<std::ptrdiff_t>(index), true));

    graph.replace_nodes(remove, {});
    std::size_t const position = index - below;
    auto const        walks    = streamed_walks(backing.dims.back(), rw.block, /*summed=*/false);
    compute_graph::detail::dispatch_scalar_type(backing.dtype, [&]<typename T>(T) {
        for (std::size_t l = 0; l < walks.size(); ++l) {
            std::size_t const iterations = walk_iterations({walks[l]});
            Graph            &body =
                graph.add_loop_at(fmt::format("SlabStreaming#{}", l), iterations,
                                  PredExpr::iteration(CmpOp::Lt, BoundExpr(static_cast<std::int64_t>(iterations) - 1)), position + l);
            emit_write_body<T>(body, rw, walks[l], l);
        }
    });

    _stats.records.push_back(Record{.tensor = out->name,
                                    .label  = rw.label,
                                    .extent = backing.dims.back(),
                                    .block  = rw.block,
                                    .bytes  = whole,
                                    .flops  = flops,
                                    .writes = true});
    note_box(out->backing, out->name, last_axis_block(backing.dims, rw.block), last_axis_whole(backing.dims, rw.block),
             _replays * std::ceil(static_cast<double>(backing.dims.back()) / static_cast<double>(rw.block)));
    _stats.streamed.push_back(out->name);
    _stats.blocks.push_back(static_cast<std::int64_t>(rw.block));
    ++_stats.num_streamed;
    ++_stats.num_written;
    report(1, fmt::format("streamed '{}' out of '{}' in blocks of {} along its last axis ({})", out->name, rw.label, rw.block,
                          walks.size() == 1 ? "one loop" : fmt::format("{} loops", walks.size())));
    return true;
}

bool SlabStreaming::stream_box(Graph &graph, std::size_t view_node, std::string const &name,
                               std::shared_ptr<TensorBacking const> const &backing, std::string const &label,
                               std::optional<std::size_t> writer, bool grouped, bool dry_run) {
    auto const note_skip = [&](Reason const &reason, std::string const &detail, Decision decision) {
        if (!dry_run) {
            this->note_skip(reason, detail, std::move(decision));
        }
    };
    auto const        where   = fmt::format("node '{}'", label);
    std::string const decline = writer ? "so it is computed in memory and stored after its last writer" : "so it is loaded whole";
    auto const       &nodes   = graph.nodes();
    auto const       *view    = nodes[view_node].op_data.get_if<ViewDescriptor>();
    if (view == nullptr || nodes[view_node].outputs.size() != 1 || view->axes.size() != backing->dims.size()) {
        note_skip(Reason{BoxUnseenView.code, fmt::format("the backed tensor is used through a view this pass cannot see, {}", decline)},
                  where, Decision{.tensors = {name}});
        return false;
    }
    if (!view->permutation.empty()) {
        note_skip(Reason{BoxPermutingView.code, fmt::format("the backed tensor is used through a view that permutes it, {}", decline)},
                  where, Decision{.tensors = {name}});
        return false;
    }
    TensorHandle const *parent = graph.find_tensor(view->parent_id);
    if (parent == nullptr || parent->is_tensor_view) {
        note_skip(Reason{BoxViewOfView.code, fmt::format("the backed tensor is used through a view of a view, {}", decline)}, where,
                  Decision{.tensors = {name}});
        return false;
    }
    TensorId const      sliced = nodes[view_node].outputs[0];
    TensorHandle const *slice  = graph.find_tensor(sliced);
    if (slice == nullptr || slice->dtype != backing->dtype || !graph.has_slot(sliced)) {
        note_skip(Reason{BoxUnredirectableView.code,
                         fmt::format("the backed tensor is used through a view this pass cannot redirect, {}", decline)},
                  where, Decision{.tensors = {name}});
        return false;
    }
    // The box replaces the view for this graph's own nodes. A body below that names the view is
    // beyond what a redirect here reaches. A read box is only read. A written box is written by
    // every statement here that writes the view, each into the same buffer in program order, and
    // by nothing else: a write of the tensor around the view, or a read of the box by a statement
    // that does not write it, would see memory the storage never reaches.
    std::vector<std::size_t> writers;
    TensorId const           parent_buffer = graph.buffer_of(view->parent_id);
    for (std::size_t j = 0; j < nodes.size(); ++j) {
        if (j == view_node) {
            continue;
        }
        auto const [reads, writes] = graph.effective_io(nodes[j]);
        bool const reads_view      = std::ranges::find(reads, sliced) != reads.end();
        bool const writes_view     = std::ranges::find(writes, sliced) != writes.end();
        if (reads_view && std::ranges::find(nodes[j].inputs, sliced) == nodes[j].inputs.end()) {
            note_skip(Reason{BoxNestedGraph.code, fmt::format("the view of the backed tensor is used inside a nested graph, {}", decline)},
                      where, Decision{.tensors = {name}});
            return false;
        }
        if (!writer) {
            if (writes_view) {
                note_skip(Reason{BoxWrittenElsewhere.code,
                                 fmt::format("the view of the backed tensor is written by another operation, {}", decline)},
                          where, Decision{.tensors = {name}});
                return false;
            }
            continue;
        }
        if (writes_view) {
            writers.push_back(j);
            continue;
        }
        // Decided together, every other writer of the tensor writes a box of its own that this one
        // cannot meet, and is streamed as well.
        bool const writes_around =
            !grouped && std::ranges::any_of(writes, [&](TensorId out) { return graph.buffer_of(out) == parent_buffer; });
        if (reads_view || writes_around) {
            note_skip(
                Reason{BoxReadElsewhere.code, fmt::format("the box of the backed tensor is read by an operation that does not write it, "
                                                          "or the tensor is written around the view, {}",
                                                          decline)},
                where, Decision{.tensors = {name}});
            return false;
        }
    }
    // The first writer has to overwrite the box. One that adds into it adds to the tensor's value
    // before any statement here wrote it, which memory holds and the storage never did: a write
    // backing is only ever written.
    if (writer && !writers.empty() && std::ranges::find(nodes[writers.front()].inputs, sliced) != nodes[writers.front()].inputs.end()) {
        note_skip(
            Reason{
                BoxFirstWriterAdds.code,
                fmt::format("the first statement that writes the box adds into it, so it starts from a value the storage does not hold, {}",
                            decline)},
            where, Decision{.tensors = {name}});
        return false;
    }

    if (dry_run) {
        return true;
    }

    // The box over the stored tensor's axes: a dropped axis is one index, which the buffer leaves out
    // without changing the order its elements are held in.
    std::vector<std::size_t> extents;
    std::size_t              kept = 0;
    for (auto const &axis : view->axes) {
        extents.push_back(axis.kind == ViewAxis::Kind::Drop ? 1 : slice->dims[kept++]);
    }
    std::vector<bool> whole_axis;
    for (std::size_t p = 0; p < extents.size(); ++p) {
        whole_axis.push_back(extents[p] == backing->dims[p]);
    }
    std::vector<std::string> bound_params;
    for (auto const &axis : view->axes) {
        if (axis.kind != ViewAxis::Kind::Full && axis.lo.is_param()) {
            bound_params.push_back(axis.lo.param_name());
        }
        if (axis.kind == ViewAxis::Kind::Range && axis.hi.is_param()) {
            bound_params.push_back(axis.hi.param_name());
        }
    }

    TensorId    box_id = 0;
    std::size_t bytes  = 0;
    compute_graph::detail::dispatch_scalar_type(backing->dtype, [&]<typename T>(T) {
        auto &box = graph.declare_runtime_tensor<T>(fmt::format("{}#box{}", name, _stats.num_boxes), slice->dims, /*intermediate=*/true);
        box_id    = graph.find_tensor_id_by_ptr(&box);
        graph.get_or_create_slot(box, box_id);
        bytes = box.size() * sizeof(T);
    });
    TensorHandle const &box = graph.tensor(box_id);

    // A transfer of the box: a store after its last writer, or a fill before its readers.
    auto const make_io = [&](bool store) {
        Node io_node;
        io_node.kind  = store ? OpKind::DiskWrite : OpKind::DiskRead;
        io_node.label = fmt::format("{}_box({})", store ? "write" : "read", name);
        if (store) {
            io_node.inputs = {box_id};
        } else {
            io_node.outputs = {box_id};
        }
        auto io         = compute_graph::detail::backing_io(*backing, box_id, bytes);
        io.bound_params = bound_params;
        io.mode         = DiskIOMode::Window;
        io.window       = std::make_shared<BackingWindow const>(BackingWindow{.backing = backing, .name = name, .axes = view->axes});
        io_node.op_data = std::move(io);
        // The box is resolved when the transfer runs, from the parameters the view would have read, and
        // the buffer is reached through its accessor, since the memory planner may place it anywhere.
        io_node.execute = build_executor(io_node.kind, box.dtype, box.rank, io_node.op_data, graph, io_node.inputs, io_node.outputs);
        return io_node;
    };

    // Every executor built over the view now uses the box, and every node that names the view names
    // the box, so a read is ordered before its readers and a write after its writer.
    graph.redirect_slot(sliced, box_id);
    auto const names_view = [sliced](TensorId id) { return id == sliced; };
    for (std::size_t j = 0; j < nodes.size(); ++j) {
        if (j == view_node || (std::ranges::none_of(nodes[j].inputs, names_view) && std::ranges::none_of(nodes[j].outputs, names_view))) {
            continue; // the view node goes below
        }
        graph.edit(j, [&](NodeEdit &e) {
            std::ranges::replace(e->inputs, sliced, box_id);
            std::ranges::replace(e->outputs, sliced, box_id);
            refresh_gemm_hint(graph, e.node()); // the hint names the operand it was derived from
            e.keep_executor();                  // resolves the view's slot, redirected above
        });
    }
    std::vector<bool> remove(nodes.size(), false);
    remove[view_node] = true;
    std::vector<std::pair<std::size_t, std::vector<Node>>> inserts;
    if (writer) {
        inserts.emplace_back(writers.back() + 1, std::vector<Node>{make_io(true)});
    } else {
        inserts.emplace_back(view_node, std::vector<Node>{make_io(false)});
    }
    graph.replace_nodes(remove, std::move(inserts));

    _stats.records.push_back(Record{.tensor     = name,
                                    .label      = label,
                                    .bytes      = bytes,
                                    .writes     = writer.has_value(),
                                    .box        = true,
                                    .extents    = extents,
                                    .whole_axis = whole_axis});
    // Once each time this graph runs, which for a loop's body is once per iteration.
    note_box(backing, name, extents, whole_axis, _replays);
    ++_stats.num_boxes;
    report(1, fmt::format("{} '{}' for '{}' a box at a time, {} bytes", writer ? "wrote" : "read", name, label, bytes));
    return true;
}

void SlabStreaming::record_decisions() {
    // The report's lines, as decisions: explain() renders them, so the two say the same thing.
    for (auto &[text, about] : _stats.group_lines) {
        applied(WritersTogether, std::move(text), std::move(about));
    }
    _stats.group_lines.clear();
    for (auto &line : _stats.order_lines) {
        Reason const reason = line.code == OrderChosen.code ? OrderChosen : OrderAdvised;
        std::string  text   = line.text;
        applied(reason, std::move(text), std::move(line));
    }
    _stats.order_lines.clear();
    for (auto const &record : _stats.records) {
        double const per_byte = record.bytes > 0 ? record.flops / static_cast<double>(record.bytes) : 0.0;
        Decision     about{.node_label = record.label,
                           .tensors    = {record.tensor},
                           .facts      = {Fact{.name = "bytes", .value = static_cast<double>(record.bytes), .unit = "B"},
                                          Fact{.name = "flops_per_byte", .value = per_byte}}};
        if (record.box) {
            auto const order =
                _stats.orders.contains(record.tensor) ? _stats.orders.at(record.tensor) : declared_order(record.extents.size());
            std::size_t const runs = runs_in(order, record.extents, record.whole_axis);
            about.facts.push_back(Fact{.name = "runs", .value = static_cast<double>(runs)});
            applied(StreamedBox,
                    fmt::format("SlabStreaming: '{}' {} '{}' a box at a time, the box its view names: {} bytes in {} run(s) "
                                "each time the view is made, in place of the whole tensor",
                                record.label, record.writes ? "writes" : "reads", record.tensor, record.bytes, runs),
                    std::move(about));
            continue;
        }
        // A whole number of flops per byte reads as zero below one, which a contraction streamed for
        // its memory rather than its arithmetic often is.
        std::string const intensity = per_byte < 10.0 ? fmt::format("{:.1f}", per_byte) : fmt::format("{:.0f}", per_byte);
        about.facts.push_back(Fact{.name = "block", .value = static_cast<double>(record.block)});
        about.facts.push_back(Fact{.name = "extent", .value = static_cast<double>(record.extent)});
        if (record.writes) {
            applied(StreamedWrite,
                    fmt::format("SlabStreaming: '{}' writes '{}' in blocks of {} of {} along its last axis; {} bytes written per "
                                "execution, about {} flop per byte written",
                                record.label, record.tensor, record.block, record.extent, record.bytes, intensity),
                    std::move(about));
            continue;
        }
        applied(StreamedRead,
                fmt::format("SlabStreaming: '{}' reads '{}' in blocks of {} of {} along its last axis ({}); {} bytes read per "
                            "execution, about {} flop per byte read",
                            record.label, record.tensor, record.block, record.extent,
                            record.summed ? "a summed letter, so the blocks add"
                                          : "a letter the output keeps, so each block writes "
                                            "its own slice",
                            record.bytes, intensity) +
                    (record.partner.empty()            ? std::string{}
                     : record.shared                   ? "; one read of each block serves both operands"
                     : record.partner == record.tensor ? std::string{"; another box of it is read in the same blocks beside it"}
                                                       : fmt::format("; '{}' is read in the same blocks beside it", record.partner)),
                std::move(about));
    }
}

EINSUMS_NAMESPACE_END(compute_graph::passes)
