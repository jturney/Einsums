//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/DescriptorHooks.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/Detail/ScalarDispatch.hpp>
#include <Einsums/ComputeGraph/Detail/TiledPricing.hpp>
#include <Einsums/ComputeGraph/Detail/TiledRuntimeEinsum.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Passes/PassUtil.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/ComputeGraph/StringDispatch.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorPermute/Permute.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ExprHelpers.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::passes)

namespace {

/// The tile grid of one tiled operand, read through its type-erased handle.
struct TiledView {
    size_t                               rank{0};
    std::vector<std::vector<int>> const *sizes{nullptr};
    /// Presence test, stored-coord listing and per-tile TensorId minting all need
    /// the concrete type, so they are captured as type-erased callables built
    /// under a dtype dispatch.
    std::function<bool(std::vector<int> const &)>     has_tile;
    std::function<std::vector<std::vector<int>>()>    coords;
    std::function<TensorId(std::vector<int> const &)> tile_id;
    /// Frobenius norm of a stored, materialized tile. Empty when there is nothing
    /// to measure -- absent, or not yet materialized, since planning must not
    /// allocate. An unmeasurable tile is never screened.
    std::function<std::optional<double>(std::vector<int> const &)> tile_norm;
    /// Whether the tensor's tiles live in storage (@ref TensorHandle::tiled_backing): each minted
    /// tile is then left deferred with its own dense backing, and the tensor is never densified
    /// or fused, so a tile is read only when a node needs it.
    bool backed{false};
};

/// Odometer depth the gather/scatter executors walk on the stack. Densification
/// declines above it rather than allocating scratch per replay; a tiled tensor of
/// rank 12 is far outside anything the library is used for.
constexpr size_t kMaxWindowRank = 12;

/**
 * @brief Where one tile sits inside a densified operand's buffer, resolved at
 *        PASS time.
 *
 * Both sides are dense column-major and share their fastest axis, so the copy is
 * a run of `run` contiguous elements repeated `runs` times, with an odometer over
 * the remaining axes stepping the buffer side. The tile side needs no odometer at
 * all: it is contiguous, so run @p r starts at `r * run`.
 *
 * The point of precomputing it is what the executor then does NOT do. Building a
 * ``std::vector<SliceSpec>`` and an ``at_view`` per tile per replay put the
 * allocator on the hot path - malloc and free were about a tenth of the replay's
 * samples - to rediscover offsets planning already knew.
 */
struct TileWindow {
    TensorId            id{0};   ///< the tile, resolved through the graph at execute time
    size_t              base{0}; ///< element offset of the window's origin in the buffer
    size_t              run{1};  ///< contiguous elements per run
    size_t              runs{1}; ///< how many runs
    std::vector<size_t> extent;  ///< tile extents of axes 1.., outermost last
    std::vector<size_t> step;    ///< what one step along each of those moves in the buffer
    /// A window that reads a slice of a larger tile (a view's sub-block of its parent's tile): where
    /// the slice starts in the tile, and what one step along each of axes 1.. moves there. Empty
    /// for a whole tile, which is contiguous, so its run r starts at `r * run`.
    size_t              tile_base{0};
    std::vector<size_t> tile_step;
};

/// Call `body(buffer_offset, tile_offset)` once per contiguous run.
template <typename Body>
void for_each_run(TileWindow const &w, Body &&body) {
    std::array<size_t, kMaxWindowRank> index{};
    size_t                             buffer_offset = w.base;
    size_t                             tile_offset   = w.tile_base;
    size_t const                       axes          = w.extent.size();
    bool const                         sliced        = !w.tile_step.empty();
    for (size_t r = 0; r < w.runs; ++r) {
        body(buffer_offset, sliced ? tile_offset : r * w.run);
        for (size_t k = 0; k < axes; ++k) {
            buffer_offset += w.step[k];
            if (sliced) {
                tile_offset += w.tile_step[k];
            }
            if (++index[k] < w.extent[k]) {
                break;
            }
            buffer_offset -= w.step[k] * w.extent[k]; // wrapped; carry outward
            if (sliced) {
                tile_offset -= w.tile_step[k] * w.extent[k];
            }
            index[k] = 0;
        }
    }
}

/// Row-major strides over a grid, so one linear index enumerates every combination.
std::vector<size_t> grid_strides(std::vector<int> const &grid) {
    size_t const        n = grid.size();
    std::vector<size_t> stride(n, 1);
    for (size_t i = n; i-- > 1;) {
        stride[i - 1] = stride[i] * static_cast<size_t>(grid[i]);
    }
    return stride;
}

/**
 * @brief The axis orders of a blocked contraction's three matrices.
 *
 * A gathers into rows by contracted keys, B into columns by contracted keys, C into rows by
 * columns. Rows and columns keep the order their letters have in C, so a C tile stored rows first
 * needs no permute on the way out; contracted letters keep the order they have in A, so A and B
 * agree on them. Each order lists positions in the operand's own index list.
 */
struct MatrixOrders {
    std::vector<int> a, b, c;
    size_t           a_lead{0}, b_lead{0}, c_lead{0}; ///< how many leading axes make the matrix's first dimension

    /// Whether A's, B's and C's tiles are stored out of their matrix's axis order.
    [[nodiscard]] std::array<bool, 3> permuted() const {
        auto const out_of_order = [](std::vector<int> const &order) {
            for (size_t w = 0; w < order.size(); ++w) {
                if (order[w] != static_cast<int>(w)) {
                    return true;
                }
            }
            return false;
        };
        return {out_of_order(a), out_of_order(b), out_of_order(c)};
    }
};

/// The matrix orders of @p spec, or nothing when its blocks are not plain GEMMs: an index in A, B
/// and C at once makes each block a batched GEMM, and one summed within one operand is a trace.
std::optional<MatrixOrders> matrix_orders(ParsedEinsumSpec const &spec) {
    auto const &cidx    = spec.c_indices;
    auto const &aidx    = spec.a_indices;
    auto const &bidx    = spec.b_indices;
    auto const  find_in = [](std::vector<std::string> const &v, std::string const &nm) {
        auto const it = std::ranges::find(v, nm);
        return it == v.end() ? -1 : static_cast<int>(it - v.begin());
    };
    MatrixOrders     out;
    std::vector<int> c_cols;
    for (size_t i = 0; i < cidx.size(); ++i) {
        int const ia = find_in(aidx, cidx[i]), ib = find_in(bidx, cidx[i]);
        if ((ia >= 0) == (ib >= 0)) {
            return std::nullopt; // in both (batch), or in neither (an output index no input carries)
        }
        if (ia >= 0) {
            out.a.push_back(ia);
            out.c.push_back(static_cast<int>(i));
        } else {
            out.b.push_back(ib);
            c_cols.push_back(static_cast<int>(i));
        }
    }
    out.a_lead = out.a.size();
    out.b_lead = out.b.size();
    out.c_lead = out.c.size();
    out.c.insert(out.c.end(), c_cols.begin(), c_cols.end());
    for (size_t i = 0; i < aidx.size(); ++i) {
        if (find_in(cidx, aidx[i]) < 0) {
            int const ib = find_in(bidx, aidx[i]);
            if (ib < 0) {
                return std::nullopt;
            }
            out.a.push_back(static_cast<int>(i));
            out.b.push_back(ib);
        }
    }
    if (out.b.size() != bidx.size()) {
        return std::nullopt; // B sums an index of its own
    }
    return out;
}

/// Where in the sub-graph tree one tiled tensor object is used.
struct TreeUse {
    std::unordered_set<Graph const *> graphs; ///< graphs with a node that reads or writes it
    bool                              written{false};
};

/// Record every tiled tensor the nodes of @p graph and its descendants touch, keyed by the
/// tensor object, since a body's handle for a parent's tensor is a different id with the same
/// object. A control-flow node's own lists say nothing about its body, which the walk reaches
/// directly.
///
/// Lifecycle nodes count as writes. Materialization puts a declared tensor's Materialize and
/// zeroing Initialize in the graph that declares it, which for a loop's scratch is the parent,
/// and the only thing that orders them before the body is the loop node naming the tensor,
/// through the body nodes that touch it. Expanding the body renames every one of those touches
/// to a tile id, so the loop stopped naming the tensor: Reorder floated the zeroing past the
/// loop, and a DataflowExecutor ran it concurrently with the body. Skipping these nodes here
/// is what let the body expand anyway.
void collect_tiled_uses(Graph const &graph, std::unordered_map<void const *, TreeUse> &uses) {
    for (auto const &nd : graph.nodes()) {
        if (is_control_flow(nd.kind)) {
            continue;
        }
        auto note = [&](TensorId tid, bool write) {
            auto const *h = graph.find_tensor(graph.buffer_of(tid));
            if (h == nullptr || !h->is_tiled || h->tensor_ptr == nullptr) {
                return;
            }
            auto &use = uses[h->tensor_ptr];
            use.graphs.insert(&graph);
            use.written = use.written || write;
        };
        for (auto tid : nd.inputs) {
            note(tid, false);
        }
        for (auto tid : nd.outputs) {
            note(tid, true);
        }
    }
    graph.for_each_subgraph([&uses](Graph const &sub) { collect_tiled_uses(sub, uses); });
}

} // namespace

TiledExpansion::TiledExpansion(size_t max_nodes, double zero_tile_tolerance, Densify densify, FuseTiles fuse)
    : TiledExpansion(max_nodes, zero_tile_tolerance, densify, fuse, CostModel::detect_default()) {
}

TiledExpansion::TiledExpansion(size_t max_nodes, double zero_tile_tolerance, Densify densify, FuseTiles fuse, CostModel cost_model)
    : _max_nodes(max_nodes), _zero_tolerance(zero_tile_tolerance), _densify(densify), _fuse(fuse), _cost_model(std::move(cost_model)) {
}

std::vector<std::string> TiledExpansion::explain() const {
    if (_stats.num_expanded == 0 && _stats.num_declined == 0) {
        return {};
    }
    std::vector<std::string> out;
    if (_stats.num_expanded != 0) {
        out.push_back(fmt::format("TiledExpansion: expanded {} tiled op(s) into {} per-tile node(s) ({} screened out as structurally "
                                  "zero, {} densified, {} fused, {} gather(s) reused)",
                                  _stats.num_expanded, _stats.num_tile_nodes, _stats.num_screened, _stats.num_densified, _stats.num_fused,
                                  _stats.num_gathers_reused));
    }
    if (_stats.num_declined != 0) {
        out.push_back(fmt::format(
            "TiledExpansion: declined {} tiled op(s) (over node budget, tile sparsity undecidable, or shared with another graph)",
            _stats.num_declined));
    }
    for (auto const &r : _block_reports) {
        if (r.blocks == 0) {
            out.push_back(fmt::format("TiledExpansion: '{}': {} tile pair(s), no blocks: {}", r.node, r.pairs,
                                      r.no_blocks.empty() ? "no tile pairs" : r.no_blocks));
            continue;
        }
        out.push_back(fmt::format("TiledExpansion: '{}': {} tile pair(s) form {} block(s), {} complete; one GEMM per block "
                                  "estimated {:.1f} us against {:.1f} us per tile pair and {:.1f} us densified; {} emitted as blocks",
                                  r.node, r.pairs, r.blocks, r.complete, r.blocks_us, r.tiles_us, r.dense_us, r.grouped));
    }
    return out;
}

bool TiledExpansion::transform(Graph &graph) {
    // Planning is per graph, and a control-flow node names none of what its body touches, so
    // a tiled tensor that one graph writes and another touches cannot be planned from either
    // side: a reader predicts its tiles without seeing the writer, a per-tile writer leaves
    // nothing to order it against the control-flow node, and screening measures tiles another
    // graph has not written yet. Those tensors are found once, over the whole tree, and stay
    // opaque everywhere.
    std::unordered_map<void const *, TreeUse> uses;
    collect_tiled_uses(graph, uses);
    _cross_graph.clear();
    for (auto const &[ptr, use] : uses) {
        if (use.written && use.graphs.size() > 1) {
            _cross_graph.insert(ptr);
        }
    }

    // Parent before children. The children are collected after the parent is rewritten,
    // since that can reallocate the node vector the walk would otherwise be iterating; a body
    // is held by shared_ptr, so the pointers survive it.
    bool                         modified = false;
    std::function<void(Graph &)> visit    = [&](Graph &g) {
        if (run_on_graph(g)) {
            modified = true;
        }
        std::vector<Graph *> children;
        g.for_each_subgraph([&children](Graph &sub) { children.push_back(&sub); });
        for (Graph *sub : children) {
            visit(*sub);
        }
    };
    visit(graph);
    return modified;
}

bool TiledExpansion::run_on_graph(Graph &graph) {
    // Planning below walks the nodes in order and carries each tiled tensor's tile
    // set forward across them, so the vector has to be in an order the executor
    // will actually use.
    graph.topological_sort();

    auto &nodes = graph.nodes();

    // Each tiled view copy of a parent's slices into scratch, by the copy's id: what a densified
    // contraction reading that copy can gather from the parent's tiles directly, so the copy needs
    // no readers and its nodes die.
    struct ViewCopySource {
        size_t                                        node;
        TensorId                                      parent;
        std::vector<std::vector<std::pair<int, int>>> ranges;
    };
    std::unordered_map<TensorId, ViewCopySource> view_copies;
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto const *copy = nodes[i].op_data.get_if<TiledViewCopyDescriptor>();
        if (copy != nullptr && !copy->into_parent && nodes[i].inputs.size() == 1 && nodes[i].outputs.size() == 1) {
            view_copies[nodes[i].outputs[0]] = {.node = i, .parent = nodes[i].inputs[0], .ranges = copy->ranges};
        }
    }
    size_t const n = nodes.size();
    if (n == 0) {
        return false;
    }

    // Tensors some node in this graph writes. Their tile CONTENTS are whatever was
    // there before execution, so they must never be screened on value.
    std::unordered_set<TensorId> produced;
    for (auto const &node : nodes) {
        for (auto tid : node.outputs) {
            produced.insert(tid);
        }
    }

    // This graph's ids for the tiled tensors another graph of the tree shares. Nothing
    // touching one expands, and none is screened, since its writer may run in another graph.
    std::unordered_set<TensorId> shared;
    if (!_cross_graph.empty()) {
        for (auto const &[tid, h] : graph.tensors_map()) {
            auto const *buf = graph.find_tensor(graph.buffer_of(tid));
            if (buf != nullptr && buf->is_tiled && _cross_graph.contains(buf->tensor_ptr)) {
                shared.insert(tid);
            }
        }
    }

    // One TensorId per (tiled tensor, tile coord). Registering a tile twice would
    // give one buffer two ids and defeat every aliasing analysis downstream.
    std::map<std::pair<TensorId, std::vector<int>>, TensorId> tile_ids;

    // Which tiles each tiled tensor holds. Seeded from the stored tiles and
    // advanced across the walk by each op's runtime tile-creation rule (a tensor
    // produced by an earlier node does not have its tiles yet at pass time, so
    // its sparsity cannot be read off the object). After the first sweep below
    // this holds each tensor's FINAL set -- everything one full execution leaves
    // stored -- which is the state every REPLAY starts from, because tiles are
    // only ever added and the expanded graph is the tensors' only mutator.
    //
    // Sound despite being computed before the stranding fixpoint runs: the sets
    // mirror the RUNTIME's tile creation, which is the same whether a node is
    // expanded or left opaque; and if a node ends up rejected it stays in the
    // graph still naming its tensors, so they are stranded and every plan that
    // depended on them is rejected too. Nothing is created from a prediction
    // either, since minting happens only during emission.
    std::unordered_map<TensorId, std::set<std::vector<int>>> predicted;
    auto tiles_of = [&predicted](TensorId tid, TiledView const &v) -> std::set<std::vector<int>> & {
        auto it = predicted.find(tid);
        if (it == predicted.end()) {
            auto const cs = v.coords();
            it            = predicted.emplace(tid, std::set<std::vector<int>>(cs.begin(), cs.end())).first;
        }
        return it->second;
    };

    // Operand tiles that screen out as zero, computed once per tensor. Screening a
    // tensor the graph writes would read values the graph has not computed yet, so
    // those are skipped outright rather than measured.
    std::unordered_map<TensorId, std::set<std::vector<int>>> screened;
    auto screened_tiles = [&](TensorId tid, TiledView const &v) -> std::set<std::vector<int>> const & {
        auto it = screened.find(tid);
        if (it != screened.end()) {
            return it->second;
        }
        std::set<std::vector<int>> s;
        if (_zero_tolerance >= 0.0 && !produced.contains(tid) && !shared.contains(tid)) {
            for (auto const &co : v.coords()) {
                if (auto const nrm = v.tile_norm(co); nrm && *nrm <= _zero_tolerance) {
                    s.insert(co);
                }
            }
        }
        return screened.emplace(tid, std::move(s)).first->second;
    };

    // Bind a type-erased view of one tiled operand: grid, presence test, stored
    // coords, and a memoized per-tile TensorId minter that infer-and-creates the
    // tile exactly as the runtime does.
    auto bind_tiled = [this, &graph, &tile_ids](TensorHandle const &h, TensorId owner, TiledView &out) {
        bool       ok     = true;
        auto const stored = tiled_backing_of(graph, owner);
        out.backed        = stored != nullptr;
        // A tiled tensor the graph declared (declare_zero_tiled_tensor) is deferred and zeroed when it is
        // materialized. Its tiles are left deferred and zeroed in the same way, so each is allocated
        // before its first writer and, for scratch, freed after its last reader, as the whole tensor
        // was before expansion; zeroed, a tile's first write in each replay sees an absent tile.
        bool const deferred =
            stored == nullptr && h.alloc_state == AllocState::Deferred && h.init_kind == InitKind::Zero && !h.caller_bound;
        detail::dispatch_scalar_type(h.dtype, [&]<typename T>(T /*tag*/) {
            auto *t = static_cast<TiledRuntimeTensor<T> *>(h.tensor_ptr);
            if (t == nullptr) {
                ok = false;
                return;
            }
            out.rank     = t->rank();
            out.sizes    = &t->tile_sizes();
            out.has_tile = [t](std::vector<int> const &co) { return t->has_tile(co); };
            out.coords   = [t]() {
                std::vector<std::vector<int>> cs;
                cs.reserve(t->tiles().size());
                for (auto const &kv : t->tiles()) {
                    cs.push_back(kv.first);
                }
                return cs;
            };
            out.tile_norm = [t](std::vector<int> const &co) -> std::optional<double> {
                if (!t->has_tile(co)) {
                    return std::nullopt;
                }
                auto const &tile = std::as_const(*t).tile(co);
                if (!tile.is_materialized()) {
                    return std::nullopt;
                }
                return static_cast<double>(linear_algebra::norm(linear_algebra::Norm::FROBENIUS, tile));
            };
            out.tile_id = [t, owner, intermediate = h.is_intermediate, stored, deferred, &tile_ids, &graph](std::vector<int> const &co) {
                auto key = std::make_pair(owner, co);
                auto it  = tile_ids.find(key);
                if (it != tile_ids.end()) {
                    return it->second;
                }
                auto &tile = t->tile(co); // infer-and-create, matching the runtime
                // A backed tile stays deferred: its backing fills it before the first node that
                // reads it, as for any backed tensor, and the memory passes free it after the last.
                if (!stored && !deferred) {
                    tile.materialize();
                }
                // A tile of graph-owned scratch is scratch too, so a write no node reads can die.
                auto handle            = make_handle(tile, 0);
                handle.is_intermediate = intermediate;
                if (deferred) {
                    handle.alloc_state = AllocState::Deferred;
                    handle.init_kind   = InitKind::Zero;
                }
                TensorId const id = graph.register_tensor(std::move(handle));
                tile_ids.emplace(std::move(key), id);
                if (stored) {
                    graph.annotate_backing(id, stored->tile(co));
                }
                return id;
            };
        });
        return ok;
    };

    // One dense in-place scale of a single tile. Used both for a tiled scale and
    // for the output tiles a tiled einsum scales but never accumulates into.
    // Each emitter builds its node through Graph::make_node (or make_permute_node), the lowering
    // capture and the loader use, so the tile nodes this pass emits are described by their
    // descriptors and save, rebuild and rewrite like captured ones. A zero factor needs no special
    // executor: the scale kernel assigns zero rather than multiplying, so no stale NaN survives.
    auto emit_tile_scale = [&graph](TensorId tid, PrefactorScalar pf, packed_gemm::ScalarType dt, std::string label) {
        ScaleDescriptor sd;
        sd.factor = pf;
        return graph.make_node(OpKind::Scale, dt, OpData{std::move(sd)}, {tid}, {tid}, std::move(label));
    };

    // One dense `c_tile = beta*c_tile + alpha*P(a_tile)`.
    auto emit_tile_permute = [&graph](TensorId at, TensorId ct, ParsedPermuteSpec const &pspec, PrefactorScalar alpha, PrefactorScalar beta,
                                      packed_gemm::ScalarType /*dt*/,
                                      std::string label) { return graph.make_permute_node(at, ct, pspec, alpha, beta, std::move(label)); };

    // One dense reduction over per-tile pairs: r[0] = sum_i dot(a_i, b_i),
    // true_dot when conjugated. A single node whose inputs are the PER-TILE
    // ids, which keeps the whole-tensor tiled ids out of the stranding
    // fixpoint.
    auto emit_tiled_dot = [&graph](std::vector<TensorId> as_, std::vector<TensorId> bs, TensorId r, bool conj, packed_gemm::ScalarType dt,
                                   std::string label) {
        Node nd;
        nd.id = graph.reserve_node_id();
        // Custom, not Dot: a Dot node is one pair (the executor builder,
        // AxisTiling and AntisymmetrizerFolding all read it as two inputs and
        // one output), and this is an N-pair reduction over per-tile ids.
        nd.kind  = OpKind::Custom;
        nd.label = std::move(label);
        nd.inputs.reserve(as_.size() * 2);
        nd.inputs.insert(nd.inputs.end(), as_.begin(), as_.end());
        nd.inputs.insert(nd.inputs.end(), bs.begin(), bs.end());
        nd.outputs        = {r};
        auto const anchor = graph.anchor();
        use_custom_executor(nd, [anchor, as_ = std::move(as_), bs = std::move(bs), r, conj, dt]() {
            detail::dispatch_scalar_type(dt, [&]<typename T>(T /*tag*/) {
                using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;
                T acc{0};
                for (size_t i = 0; i < as_.size(); ++i) {
                    auto const *ap = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(as_[i]));
                    auto const *bp = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(bs[i]));
                    acc += conj ? linear_algebra::true_dot(*ap, *bp) : linear_algebra::dot(*ap, *bp);
                }
                auto *rp      = static_cast<Dense *>(anchor->graph().live_tensor_ptr(r));
                rp->data()[0] = acc;
            });
        });
        return nd;
    };

    // A tiled full reduction over its pairs of tiles: e = c_pf e + ab_pf sum_i contract(a_i, b_i), each
    // pair a dense full contraction through the string engine, in the order the pairs are listed. As
    // with the tiled dot, one node whose inputs are the PER-TILE ids keeps the whole-tensor ids out of
    // the stranding fixpoint. The destination is listed last exactly when c_pf reads it. Every operand
    // is reached through its handle's rank-erased impl, so the dense output may be any tensor type.
    auto emit_tiled_reduction = [&graph](std::vector<TensorId> as_, std::vector<TensorId> bs, TensorId r, ParsedEinsumSpec spec,
                                         PrefactorScalar c_pf, PrefactorScalar ab_pf, packed_gemm::ScalarType dt, std::string label) {
        Node nd;
        nd.id    = graph.reserve_node_id();
        nd.kind  = OpKind::Custom;
        nd.label = std::move(label);
        nd.inputs.reserve(as_.size() * 2 + 1);
        nd.inputs.insert(nd.inputs.end(), as_.begin(), as_.end());
        nd.inputs.insert(nd.inputs.end(), bs.begin(), bs.end());
        if (!is_zero(c_pf)) {
            nd.inputs.push_back(r);
        }
        nd.outputs        = {r};
        auto const anchor = graph.anchor();
        use_custom_executor(nd, [anchor, as_ = std::move(as_), bs = std::move(bs), r, spec = std::move(spec), c_pf, ab_pf, dt]() {
            detail::dispatch_scalar_type(dt, [&]<typename T>(T /*tag*/) {
                using Impl   = einsums::detail::TensorImpl<T>;
                Graph &g     = anchor->graph();
                auto  *e     = static_cast<Impl *>(g.tensor(r).impl());
                T     &value = e->data()[0];
                value        = is_zero(c_pf) ? T{0} : as<T>(c_pf) * value;
                for (size_t i = 0; i < as_.size(); ++i) {
                    auto const *a = static_cast<Impl const *>(g.tensor(as_[i]).impl());
                    auto const *b = static_cast<Impl const *>(g.tensor(bs[i]).impl());
                    if (a->size() == 0 || b->size() == 0) {
                        continue;
                    }
                    dispatch::erased_string_einsum<T>(spec, T{1}, *e, as<T>(ab_pf), *a, *b, false, false);
                }
            });
        });
        return nd;
    };

    // `e = pf * e` on a dense one-element tensor, `e = 0` when pf is 0, exactly as the tiled one-operand
    // einsum scales a dense full-reduction output before adding into it. Reached through the handle's
    // rank-erased impl, since the output may be rank 0, which no Scale node takes. It reads e only
    // when pf is nonzero.
    auto emit_scalar_scale = [&graph](TensorId r, PrefactorScalar pf, packed_gemm::ScalarType dt, std::string label) {
        Node nd;
        nd.id      = graph.reserve_node_id();
        nd.kind    = OpKind::Custom;
        nd.label   = std::move(label);
        nd.inputs  = is_zero(pf) ? std::vector<TensorId>{} : std::vector<TensorId>{r};
        nd.outputs = {r};
        use_custom_executor(nd, [anchor = graph.anchor(), r, pf, dt]() {
            detail::dispatch_scalar_type(dt, [&]<typename T>(T /*tag*/) {
                T &value = static_cast<einsums::detail::TensorImpl<T> *>(anchor->graph().tensor(r).impl())->data()[0];
                value    = is_zero(pf) ? T{0} : as<T>(pf) * value;
            });
        });
        return nd;
    };

    // One dense `c_tile = alpha*(a_tile/b_tile) + beta*c_tile`.
    auto emit_tile_divide = [&graph](TensorId at, TensorId bt, TensorId ct, PrefactorScalar alpha, PrefactorScalar beta,
                                     packed_gemm::ScalarType dt, std::string label) {
        ElementwiseBinaryDescriptor desc;
        desc.alpha = alpha;
        desc.beta  = beta;
        // Same RMW convention as the dense op: beta != 0 reads the destination.
        auto inputs = is_zero(beta) ? std::vector<TensorId>{at, bt} : std::vector<TensorId>{at, bt, ct};
        return graph.make_node(OpKind::DirectDivision, dt, OpData{std::move(desc)}, std::move(inputs), {ct}, std::move(label));
    };

    // ── Fused elementwise lowering ───────────────────────────────────────────
    // One node that runs the same elementwise operation over a whole list of
    // tiles, emitted instead of one node per tile when the tiles are too small to
    // be worth dispatching separately. The work is identical either way; only the
    // number of times the executor is entered differs.

    // Bytes one tile holds, read off the grid alone -- no tile object is touched,
    // so this is valid for predicted tiles that do not exist yet.
    auto tile_bytes = [](TiledView const &v, std::vector<int> const &co, size_t elem_size) {
        size_t bytes = elem_size;
        for (size_t ax = 0; ax < v.rank; ++ax) {
            bytes *= static_cast<size_t>((*v.sizes)[ax][static_cast<size_t>(co[ax])]);
        }
        return bytes;
    };

    // Should a group of elementwise tile ops become ONE node? Unlike densifying a
    // contraction this is not a choice between two amounts of work -- fusing does
    // the same arithmetic and the same memory traffic, so it is never slower. What
    // per-tile nodes buy is visibility to CSE and InplaceOptimization, which no
    // cost model can price. So the question asked is the one that can be answered:
    // are the dispatches those nodes cost amortized by the traffic they do?
    //
    // @p streams is how many times each tile's bytes cross the bus: 1 to fill with
    // zeros, 2 for an in-place scale, 3 for an axpy or a divide.
    auto should_fuse = [&](TiledView const &v, std::vector<std::vector<int>> const &coords, size_t elem_size, size_t streams, bool backed) {
        // A backed tensor's tiles stay one node each, so each is read when its node needs it.
        if (coords.size() < 2 || _fuse == FuseTiles::Never || backed) {
            return false;
        }
        if (_fuse == FuseTiles::Always) {
            return true;
        }
        size_t bytes = 0;
        for (auto const &co : coords) {
            bytes += tile_bytes(v, co, elem_size);
        }
        double const traffic_us = _cost_model.estimate_memory_time_us(bytes * streams, Target::CPU);
        return traffic_us < static_cast<double>(coords.size()) * _cost_model.node_overhead_us(Target::CPU);
    };

    auto emit_fused_scale = [&graph](std::vector<TensorId> tids, PrefactorScalar pf, packed_gemm::ScalarType dt, std::string label) {
        Node sc;
        sc.id             = graph.reserve_node_id();
        sc.kind           = OpKind::TileElementwise;
        sc.label          = std::move(label);
        sc.inputs         = tids;
        sc.outputs        = tids;
        auto const anchor = graph.anchor();
        use_custom_executor(sc, [anchor, tids = std::move(tids), pf, dt]() {
            detail::dispatch_scalar_type(dt, [&]<typename T>(T /*tag*/) {
                bool const zero = is_zero(pf);
                for (TensorId const tid : tids) {
                    auto *t = static_cast<GeneralRuntimeTensor<T, std::allocator<T>> *>(anchor->graph().live_tensor_ptr(tid));
                    if (zero) {
                        t->zero();
                    } else {
                        *t *= as<T>(pf);
                    }
                }
            });
        });
        return sc;
    };

    auto emit_fused_axpy = [&graph](std::vector<TensorId> xs, std::vector<TensorId> ys, PrefactorScalar alpha, packed_gemm::ScalarType dt,
                                    std::string label) {
        Node nd;
        nd.id     = graph.reserve_node_id();
        nd.kind   = OpKind::TileElementwise;
        nd.label  = std::move(label);
        nd.inputs = xs;
        nd.inputs.insert(nd.inputs.end(), ys.begin(), ys.end());
        nd.outputs        = ys;
        auto const anchor = graph.anchor();
        use_custom_executor(nd, [anchor, xs = std::move(xs), ys = std::move(ys), alpha, dt]() {
            detail::dispatch_scalar_type(dt, [&]<typename T>(T /*tag*/) {
                using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;
                for (size_t i = 0; i < xs.size(); ++i) {
                    auto const *xptr = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(xs[i]));
                    auto       *yptr = static_cast<Dense *>(anchor->graph().live_tensor_ptr(ys[i]));
                    linear_algebra::axpy(as<T>(alpha), *xptr, yptr);
                }
            });
        });
        return nd;
    };

    auto emit_fused_divide = [&graph](std::vector<TensorId> as_, std::vector<TensorId> bs, std::vector<TensorId> cs, PrefactorScalar alpha,
                                      PrefactorScalar beta, packed_gemm::ScalarType dt, std::string label) {
        Node nd;
        nd.id     = graph.reserve_node_id();
        nd.kind   = OpKind::TileElementwise;
        nd.label  = std::move(label);
        nd.inputs = as_;
        nd.inputs.insert(nd.inputs.end(), bs.begin(), bs.end());
        // Same RMW convention as the dense op: beta != 0 reads the destination.
        if (!is_zero(beta)) {
            nd.inputs.insert(nd.inputs.end(), cs.begin(), cs.end());
        }
        nd.outputs        = cs;
        auto const anchor = graph.anchor();
        use_custom_executor(nd, [anchor, as_ = std::move(as_), bs = std::move(bs), cs = std::move(cs), alpha, beta, dt]() {
            detail::dispatch_scalar_type(dt, [&]<typename T>(T /*tag*/) {
                using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;
                for (size_t i = 0; i < as_.size(); ++i) {
                    auto const *aptr = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(as_[i]));
                    auto const *bptr = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(bs[i]));
                    auto       *cptr = static_cast<Dense *>(anchor->graph().live_tensor_ptr(cs[i]));
                    linear_algebra::direct_division(as<T>(alpha), *aptr, *bptr, as<T>(beta), cptr);
                }
            });
        });
        return nd;
    };

    std::vector<std::pair<size_t, std::vector<Node>>> inserts;
    std::vector<bool>                                 remove(n, false);
    bool                                              modified = false;

    // What a candidate WOULD expand into. Planning is separated from emission
    // because minting a per-tile TensorId creates the tile as a side effect, and
    // the stranding fixpoint below can still reject a candidate after it has been
    // planned. Deciding first and creating second keeps a rejected candidate from
    // leaving new tiles behind, which would change how the runtime applies c_pf.
    struct Plan {
        enum class Kind : std::uint8_t { Einsum, Scale, Axpy, Divide, Permute, Dot, Reduction, Producer, ViewCopy, UnaryEinsum };

        size_t                  index{0};
        Kind                    kind{Kind::Scale};
        std::vector<TensorId>   touched; ///< whole-tensor tiled ids this node uses
        packed_gemm::ScalarType dtype{};
        size_t                  elem_size{0}; ///< bytes per element, for the fusion gate
        /// Source views. Einsum and Divide use all three; Scale uses `dst`; Axpy
        /// uses `src_a` for X and `dst` for Y.
        TiledView src_a, src_b, dst;
        // Einsum
        ParsedEinsumSpec              spec;
        PrefactorScalar               ab_pf{double{1}};
        std::vector<std::vector<int>> a_coords, b_coords, c_coords;
        std::vector<PrefactorScalar>  c_pfs;
        std::vector<std::vector<int>> leftover; ///< output tiles that are only scaled
        PrefactorScalar               leftover_pf{double{0}};
        /// Estimated microseconds for each lowering, from the shared CostModel.
        /// The per-tile figure sums one estimate per emitted contraction, so it
        /// carries that many launch and allocation overheads - which is exactly
        /// what makes small tiles lose. The dense figure is one contraction plus
        /// the gather/scatter traffic.
        double est_tiled_us{0.0};
        double est_dense_us{0.0};
        /// The blocks the tile pairs form (see detail::tile_blocks), and why there are none when
        /// the contraction has no GEMM shape to group by.
        std::vector<detail::TilePairBlock> blocks;
        std::string                        no_blocks;
        MatrixOrders                       orders; ///< the blocks' matrix axis orders, when there are blocks
        // Scale / Axpy / Divide / Permute
        PrefactorScalar               alpha{double{1}};
        PrefactorScalar               beta{double{0}}; ///< Divide / Permute
        std::vector<std::vector<int>> coords;
        // ViewCopy: the view's per-irrep ranges along each axis, and the direction; the tiles to copy
        // ride in `coords`, `src_a` is the source and `dst` the destination.
        std::vector<std::vector<std::pair<int, int>>> view_ranges;
        bool                                          into_parent{false};
        // Permute: the parsed spec for the per-tile dense permutes. Source and
        // target coordinates ride in a_coords / c_coords (bijective pairing).
        ParsedPermuteSpec pspec;
        // Dot: shared coordinates ride in a_coords; the dense scalar result and
        // whether the reduction conjugates its first operand. Reduction: the pairs
        // ride in a_coords / b_coords, the spec and ab_pf in the Einsum fields, and
        // the output prefactor in beta; it writes result_id too.
        TensorId result_id{0};
        bool     conj{false};
        // Producer: one descriptor per tile in `coords`, and the dense tensors every tile node reads.
        std::vector<OpData>   tile_descriptors;
        std::vector<TensorId> dense_inputs;
        // UnaryEinsum: the per-tile descriptor (its C prefactor already 1), the A tiles in a_coords in
        // the order the runtime visits them, and per A tile the C tile in c_coords, or nothing when C
        // is the dense one-element `result_id`. The C prefactor rides in `beta` and the C tiles it
        // scales in `leftover`; `coords` holds C tiles created without a node, for a tile with no
        // elements.
        UnaryEinsumDescriptor unary;
    };
    std::vector<Plan> plans;

    // The nodes the node budget does not apply to. A backed tiled tensor's tiles are filled one
    // at a time for tile nodes, so every node using it has to expand, however many tiles it
    // has: one left whole cannot run. And not only the nodes that touch it: a node expands only
    // if every node sharing its tiled tensors does, so a declined node anywhere among the tiled
    // tensors linked to a backed one, through the nodes that read and write them, would leave
    // the backed tensor's own nodes whole. Each group of linked tiled tensors is found by union
    // and find over the nodes, and a node is exempt when its tiled tensors fall in a group
    // holding a backed one.
    std::unordered_map<TensorId, TensorId> group_of;
    auto const                             find_group = [&group_of](TensorId tid) {
        TensorId root = tid;
        while (group_of.contains(root) && group_of.at(root) != root) {
            root = group_of.at(root);
        }
        return root;
    };
    auto const tiled_ids_of = [&graph](Node const &node) {
        std::vector<TensorId> ids;
        for (auto const *list : {&node.inputs, &node.outputs}) {
            for (TensorId const tid : *list) {
                TensorId const buffer = graph.buffer_of(tid);
                if (auto const *handle = graph.find_tensor(buffer); handle != nullptr && handle->is_tiled) {
                    ids.push_back(buffer);
                }
            }
        }
        return ids;
    };
    for (size_t ni = 0; ni < n; ++ni) {
        auto const ids = tiled_ids_of(nodes[ni]);
        for (TensorId const tid : ids) {
            group_of.try_emplace(tid, tid);
        }
        for (size_t k = 1; k < ids.size(); ++k) {
            group_of[find_group(ids[k])] = find_group(ids[0]);
        }
    }
    std::unordered_set<TensorId> backed_groups;
    for (auto const &[tid, parent] : group_of) {
        if (tiled_backing_of(graph, tid) != nullptr) {
            backed_groups.insert(find_group(tid));
        }
    }
    auto const exempt_from_budget = [&](Node const &node) {
        return std::ranges::any_of(tiled_ids_of(node), [&](TensorId tid) { return backed_groups.contains(find_group(tid)); });
    };

    // Two sweeps over the same walk. Sweep 0 only advances the tile sets, so by
    // its end `predicted` holds each tensor's final set. Sweep 1 re-walks and
    // builds the plans against those final sets (its own inserts are no-ops).
    // Planning against the final set instead of the position's set is what makes
    // the expansion correct on replay 2+, where every tensor enters holding what
    // the previous execution left: leftover scales must cover tiles a later node
    // creates, a first write must carry c_pf because the tile exists by then, and
    // a scratch-zeroing scale whose tiles are all created later is load-bearing
    // rather than a no-op. It stays correct on the first execution because a
    // final-set tile not yet created is minted zero at emission, and scaling or
    // contracting a zero tile matches the runtime's absent-tile semantics.
    for (int sweep = 0; sweep < 2; ++sweep) {
        bool const planning = sweep == 1;

        for (size_t ni = 0; ni < n; ++ni) {
            Node const &src = nodes[ni];

            // A node carrying a feature this pass does not understand is not
            // expanded. Skipped in both sweeps: the stranding fixpoint below
            // treats it like any other node that does not expand, so no plan
            // touching its tiled tensors survives either way. Noted once, in
            // the sweep that reports.
            if (!understands(graph, src)) {
                if (planning) {
                    decline_unknown_features(graph, src);
                }
                continue;
            }

            auto decline = [&](std::string_view why) {
                if (!planning) {
                    return; // sweep 0 tracks tile sets only; sweep 1 repeats the walk and reports
                }
                ++_stats.num_declined;
                report(2, fmt::format("declining '{}': {}", src.label, why));
                EINSUMS_LOG_DEBUG("TiledExpansion: declining node {} - {}", src.id, why);
            };
            bool const exempt      = !backed_groups.empty() && exempt_from_budget(src);
            auto const over_budget = [&](size_t count) { return !exempt && count > _max_nodes; };

            // ── A producer registered outside the library ────────────────────────
            // Its codec says which tiles it writes and how to write one alone, so it becomes one
            // node per tile. Without this its tiled output is stranded, and every consumer with it.
            if (DescriptorHooks const *hooks = descriptor_hooks(src); hooks != nullptr && hooks->tiles && hooks->tile) {
                if (src.outputs.size() != 1) {
                    decline("a registered producer writing more than one tensor is not expanded");
                    continue;
                }
                TensorId const c_id = src.outputs[0];
                auto const    &c_h  = graph.tensor(c_id);
                if (!c_h.is_tiled) {
                    continue; // a dense output has nothing to expand
                }
                if (std::ranges::any_of(src.inputs, [&graph](TensorId tid) { return graph.tensor(tid).is_tiled; })) {
                    decline("a registered producer that reads a tiled tensor is not expanded");
                    continue;
                }
                if (!pure_overwrite(src)) {
                    decline("a registered producer is expanded only when its destination hook says it overwrites what it writes");
                    continue;
                }
                TiledView cv;
                if (!bind_tiled(c_h, c_id, cv)) {
                    decline("the output has no backing tiled object");
                    continue;
                }
                auto const written = hooks->tiles(src.op_data, src, TileQuery{.tile_sizes = cv.sizes, .params = graph.params_ptr().get()});
                if (!written) {
                    decline("its tiles hook cannot say which tiles it writes");
                    continue;
                }
                bool in_grid = true;
                for (auto const &co : *written) {
                    in_grid = in_grid && co.size() == cv.rank;
                    for (std::size_t ax = 0; in_grid && ax < co.size(); ++ax) {
                        in_grid = co[ax] >= 0 && static_cast<std::size_t>(co[ax]) < (*cv.sizes)[ax].size();
                    }
                }
                if (!in_grid) {
                    decline("its tiles hook names a tile outside the output's grid");
                    continue;
                }
                if (over_budget(written->size())) {
                    decline(fmt::format("projected {} tiles exceeds the {}-node budget", written->size(), _max_nodes));
                    continue;
                }
                // The producer creates the tiles it writes, as the whole-tensor executor does.
                auto &pc = tiles_of(c_id, cv);
                pc.insert(written->begin(), written->end());
                if (!planning) {
                    continue;
                }

                Plan p;
                p.index     = ni;
                p.kind      = Plan::Kind::Producer;
                p.touched   = {c_id};
                p.dtype     = c_h.dtype;
                p.elem_size = c_h.element_size;
                p.dst       = cv;
                p.coords    = *written;
                p.tile_descriptors.reserve(written->size());
                bool described = true;
                for (auto const &co : *written) {
                    auto descriptor = hooks->tile(src.op_data, co);
                    if (!descriptor) {
                        described = false;
                        break;
                    }
                    p.tile_descriptors.push_back(std::move(*descriptor));
                }
                if (!described) {
                    decline("its tile hook cannot describe one of the tiles it writes");
                    continue;
                }
                // Overwriting the whole tensor leaves every tile it does not write zero, including one
                // an earlier execution or another node left stored.
                std::set<std::vector<int>> const written_set(written->begin(), written->end());
                for (auto const &co : pc) {
                    if (!written_set.contains(co)) {
                        p.leftover.push_back(co);
                    }
                }
                p.leftover_pf  = PrefactorScalar{0.0};
                p.dense_inputs = src.inputs;
                plans.push_back(std::move(p));
                continue;
            }

            // ── Elementwise: tiled scale and tiled axpy ──────────────────────────
            if (auto const *edesc = src.op_data.get_if<TiledElementwiseDescriptor>()) {
                PrefactorScalar const alpha = edesc->params.alpha;

                if (edesc->op == TiledElementwiseOp::Scale) {
                    if (src.inputs.size() != 1 || src.outputs.size() != 1 || src.inputs[0] != src.outputs[0]) {
                        continue;
                    }
                    TensorId const a_id = src.outputs[0];
                    auto const    &a_h  = graph.tensor(a_id);
                    if (!a_h.is_tiled) {
                        continue;
                    }
                    TiledView av;
                    if (!bind_tiled(a_h, a_id, av)) {
                        decline("the operand has no backing tiled object");
                        continue;
                    }
                    // tiled_scale scales whichever tiles exist AT EXECUTION: the final
                    // set, since even tiles a LATER node creates exist here from the
                    // second execution on (and are zero the first time, when scaling
                    // them is a no-op). A loop body's scratch-zeroing scale is the
                    // load-bearing case: positionally it sees no tiles at all.
                    auto const &pa     = tiles_of(a_id, av);
                    auto const  coords = std::vector<std::vector<int>>(pa.begin(), pa.end());
                    if (coords.empty()) {
                        continue; // no tiles on any execution: the op is a no-op, leave it alone
                    }
                    if (over_budget(coords.size())) {
                        decline(fmt::format("projected {} tiles exceeds the {}-node budget", coords.size(), _max_nodes));
                        continue;
                    }
                    if (!planning) {
                        continue;
                    }
                    Plan p;
                    p.index     = ni;
                    p.kind      = Plan::Kind::Scale;
                    p.touched   = {a_id};
                    p.dtype     = a_h.dtype;
                    p.elem_size = a_h.element_size;
                    p.dst       = av;
                    p.alpha     = alpha;
                    p.coords    = coords;
                    plans.push_back(std::move(p));
                    continue;
                }

                if (edesc->op == TiledElementwiseOp::Divide) {
                    // C = alpha*(A/B) + beta*C, one dense divide per tile STORED IN A.
                    // An absent A tile is a rigorous zero, so C keeps beta*C there --
                    // which is the leftover-scale rule again, reused verbatim below.
                    if (src.outputs.size() != 1 || src.inputs.size() < 2) {
                        continue;
                    }
                    TensorId const a_id = src.inputs[0];
                    TensorId const b_id = src.inputs[1];
                    TensorId const c_id = src.outputs[0];
                    auto const    &a_h  = graph.tensor(a_id);
                    auto const    &b_h  = graph.tensor(b_id);
                    auto const    &c_h  = graph.tensor(c_id);
                    if (!a_h.is_tiled || !b_h.is_tiled || !c_h.is_tiled) {
                        continue;
                    }
                    if (a_h.dtype != c_h.dtype || b_h.dtype != c_h.dtype) {
                        continue;
                    }
                    TiledView av, bv, cv;
                    if (!bind_tiled(a_h, a_id, av) || !bind_tiled(b_h, b_id, bv) || !bind_tiled(c_h, c_id, cv)) {
                        decline("an operand has no backing tiled object");
                        continue;
                    }
                    if (*av.sizes != *bv.sizes || *av.sizes != *cv.sizes) {
                        // The runtime throws; declining leaves the opaque node to throw.
                        decline("A, B and C do not share a tile grid");
                        continue;
                    }
                    auto const &pa = tiles_of(a_id, av);
                    auto const &pb = tiles_of(b_id, bv);
                    auto const  pc = tiles_of(c_id, cv); // final set, by value
                    if (!std::ranges::all_of(pa, [&pb](auto const &co) { return pb.contains(co); })) {
                        // A numerator block with no denominator block. The runtime
                        // throws rather than producing infinities; let it.
                        decline("a numerator tile has no denominator tile");
                        continue;
                    }
                    auto const coords = std::vector<std::vector<int>>(pa.begin(), pa.end());
                    if (coords.empty() && pc.empty()) {
                        continue;
                    }
                    if (over_budget(coords.size() + pc.size())) {
                        decline(fmt::format("projected {} tiles exceeds the {}-node budget", coords.size() + pc.size(), _max_nodes));
                        continue;
                    }
                    Plan p;
                    p.index     = ni;
                    p.kind      = Plan::Kind::Divide;
                    p.touched   = {a_id, b_id, c_id};
                    p.dtype     = c_h.dtype;
                    p.elem_size = c_h.element_size;
                    p.src_a     = av;
                    p.src_b     = bv;
                    p.dst       = cv;
                    p.alpha     = alpha;
                    p.beta      = edesc->params.beta;
                    p.coords    = coords;
                    // C tiles the numerator never reaches are still scaled by beta.
                    for (auto const &co : pc) {
                        if (!pa.contains(co)) {
                            p.leftover.push_back(co);
                        }
                    }
                    p.leftover_pf = edesc->params.beta;
                    if (planning) {
                        plans.push_back(std::move(p));
                    }
                    tiles_of(c_id, cv).insert(coords.begin(), coords.end());
                    continue;
                }

                // Axpy: Y += alpha*X, one dense axpy per tile STORED IN X. A tile absent
                // from X contributes nothing; a tile present in X but not in Y is created
                // zeroed, so the accumulation is still correct.
                if (src.inputs.size() != 2 || src.outputs.size() != 1) {
                    continue;
                }
                TensorId const x_id = src.inputs[0];
                TensorId const y_id = src.outputs[0];
                auto const    &x_h  = graph.tensor(x_id);
                auto const    &y_h  = graph.tensor(y_id);
                if (!x_h.is_tiled || !y_h.is_tiled || x_h.dtype != y_h.dtype) {
                    continue;
                }
                TiledView xv, yv;
                if (!bind_tiled(x_h, x_id, xv) || !bind_tiled(y_h, y_id, yv)) {
                    decline("an operand has no backing tiled object");
                    continue;
                }
                if (*xv.sizes != *yv.sizes) {
                    // The runtime throws on a grid mismatch. Declining preserves that:
                    // the opaque node stays and still throws at execute time.
                    decline("X and Y do not share a tile grid");
                    continue;
                }
                auto const &px     = tiles_of(x_id, xv);
                auto const  coords = std::vector<std::vector<int>>(px.begin(), px.end());
                if (coords.empty()) {
                    continue;
                }
                if (over_budget(coords.size())) {
                    decline(fmt::format("projected {} tiles exceeds the {}-node budget", coords.size(), _max_nodes));
                    continue;
                }
                Plan p;
                p.index     = ni;
                p.kind      = Plan::Kind::Axpy;
                p.touched   = {x_id, y_id};
                p.dtype     = y_h.dtype;
                p.elem_size = y_h.element_size;
                p.src_a     = xv;
                p.dst       = yv;
                p.alpha     = alpha;
                p.coords    = coords;
                if (planning) {
                    plans.push_back(std::move(p));
                }
                // Y gains every tile X has: tiled_axpy creates the matching Y tile when
                // it is absent.
                tiles_of(y_id, yv).insert(coords.begin(), coords.end());
                continue;
            }

            // ── Tiled view copy: a view's slices into a copy, or a copy into them ──
            // The view sits on its parent's grid, so each stored source tile is copied to the same
            // coordinate of the destination: one per-tile node each, reading the whole parent tile
            // and copying the slice in its executor, so no view of a tile ever becomes a graph tensor.
            if (auto const *vdesc = src.op_data.get_if<TiledViewCopyDescriptor>()) {
                if (src.outputs.size() != 1 || src.inputs.empty()) {
                    continue;
                }
                TensorId const src_id = src.inputs[0];
                TensorId const dst_id = src.outputs[0];
                auto const    &s_h    = graph.tensor(src_id);
                auto const    &d_h    = graph.tensor(dst_id);
                if (!s_h.is_tiled || !d_h.is_tiled || s_h.dtype != d_h.dtype) {
                    continue;
                }
                TiledView sv, dv;
                if (!bind_tiled(s_h, src_id, sv) || !bind_tiled(d_h, dst_id, dv)) {
                    decline("an operand has no backing tiled object");
                    continue;
                }
                // The copy's grid is the view's: each axis's range lengths, irrep for irrep.
                TiledView const &parent  = vdesc->into_parent ? dv : sv;
                TiledView const &copy    = vdesc->into_parent ? sv : dv;
                bool             grid_ok = parent.rank == copy.rank && vdesc->ranges.size() == parent.rank && parent.rank <= kMaxWindowRank;
                for (size_t ax = 0; grid_ok && ax < parent.rank; ++ax) {
                    auto const &pr = (*parent.sizes)[ax];
                    auto const &cr = (*copy.sizes)[ax];
                    grid_ok        = pr.size() == cr.size() && vdesc->ranges[ax].size() == pr.size();
                    for (size_t h = 0; grid_ok && h < pr.size(); ++h) {
                        auto const [first, last] = vdesc->ranges[ax][h];
                        grid_ok                  = first >= 0 && first <= last && last <= pr[h] && cr[h] == last - first;
                    }
                }
                if (!grid_ok) {
                    decline("the copy's tile grid is not the view's ranges of its parent's");
                    continue;
                }
                auto const                   &stored = tiles_of(src_id, sv);
                std::vector<std::vector<int>> coords(stored.begin(), stored.end());
                if (coords.empty()) {
                    continue;
                }
                if (over_budget(coords.size())) {
                    decline(fmt::format("projected {} tiles exceeds the {}-node budget", coords.size(), _max_nodes));
                    continue;
                }
                Plan p;
                p.index       = ni;
                p.kind        = Plan::Kind::ViewCopy;
                p.touched     = {src_id, dst_id};
                p.dtype       = d_h.dtype;
                p.elem_size   = d_h.element_size;
                p.src_a       = sv;
                p.dst         = dv;
                p.view_ranges = vdesc->ranges;
                p.into_parent = vdesc->into_parent;
                p.coords      = std::move(coords);
                tiles_of(dst_id, dv).insert(p.coords.begin(), p.coords.end());
                if (planning) {
                    plans.push_back(std::move(p));
                }
                continue;
            }

            // ── Tiled permute: C = beta*C + alpha*P(A) ───────────────────────────
            // The permutation acts on the tile grid and within each tile alike:
            // each stored A tile contributes to exactly one C tile (coordinates
            // permuted the same way the axes are), so the lowering is one dense
            // per-tile permute per stored A tile, each carrying (alpha, beta), plus
            // the leftover-scale rule for stored C tiles the permutation never
            // reaches - mirroring detail::tiled_permute's runtime semantics.
            if (auto const *pdesc = src.op_data.get_if<TiledPermuteDescriptor>()) {
                if (src.outputs.size() != 1 || src.inputs.empty()) {
                    continue;
                }
                TensorId const a_id = src.inputs[0];
                TensorId const c_id = src.outputs[0];
                auto const    &a_h  = graph.tensor(a_id);
                auto const    &c_h  = graph.tensor(c_id);
                if (!a_h.is_tiled || !c_h.is_tiled || a_h.dtype != c_h.dtype) {
                    continue;
                }
                TiledView av, cv;
                if (!bind_tiled(a_h, a_id, av) || !bind_tiled(c_h, c_id, cv)) {
                    decline("an operand has no backing tiled object");
                    continue;
                }
                size_t const rank = pdesc->c_indices.size();
                if (rank != pdesc->a_indices.size() || rank != av.rank || rank != cv.rank) {
                    decline("spec rank does not match the operand ranks");
                    continue;
                }
                std::vector<size_t> perm(rank);
                bool                perm_ok = true;
                for (size_t i = 0; i < rank && perm_ok; ++i) {
                    auto it = std::ranges::find(pdesc->a_indices, pdesc->c_indices[i]);
                    perm_ok = it != pdesc->a_indices.end();
                    if (perm_ok) {
                        perm[i] = static_cast<size_t>(it - pdesc->a_indices.begin());
                    }
                }
                if (!perm_ok) {
                    decline("output index missing from the input indices");
                    continue;
                }
                bool grids_ok = true;
                for (size_t i = 0; i < rank; ++i) {
                    if ((*cv.sizes)[i] != (*av.sizes)[perm[i]]) {
                        grids_ok = false;
                        break;
                    }
                }
                if (!grids_ok) {
                    // The runtime throws on a grid mismatch; declining preserves that.
                    decline("C's tile grid is not A's grid permuted like the axes");
                    continue;
                }

                auto const                   &pa = tiles_of(a_id, av);
                auto const                    pc = tiles_of(c_id, cv); // final set, by value
                std::vector<std::vector<int>> sources(pa.begin(), pa.end());
                std::vector<std::vector<int>> targets;
                std::set<std::vector<int>>    targeted;
                targets.reserve(sources.size());
                for (auto const &co : sources) {
                    std::vector<int> tk(rank);
                    for (size_t i = 0; i < rank; ++i) {
                        tk[i] = co[perm[i]];
                    }
                    targeted.insert(tk);
                    targets.push_back(std::move(tk));
                }

                Plan p;
                p.index           = ni;
                p.kind            = Plan::Kind::Permute;
                p.touched         = {a_id, c_id};
                p.dtype           = c_h.dtype;
                p.elem_size       = c_h.element_size;
                p.src_a           = av;
                p.dst             = cv;
                p.alpha           = pdesc->alpha;
                p.beta            = pdesc->beta;
                p.pspec.c_indices = pdesc->c_indices;
                p.pspec.a_indices = pdesc->a_indices;
                p.pspec.raw       = p.pspec.render();
                p.a_coords        = std::move(sources);
                p.c_coords        = std::move(targets);
                // Stored C tiles the permutation never reaches still take beta.
                for (auto const &co : pc) {
                    if (!targeted.contains(co)) {
                        p.leftover.push_back(co);
                    }
                }
                p.leftover_pf = pdesc->beta;
                if (p.a_coords.empty() && p.leftover.empty()) {
                    continue; // nothing stored anywhere: a no-op, leave it alone
                }
                if (over_budget(p.a_coords.size() + p.leftover.size())) {
                    decline(
                        fmt::format("projected {} tiles exceeds the {}-node budget", p.a_coords.size() + p.leftover.size(), _max_nodes));
                    continue;
                }

                // Price both lowerings for the emit-site gate. A permute is pure
                // memory traffic, so per-tile is a per-dispatch overhead on a tiny
                // move -- the cost that made a blocked rank-4 permute explode into
                // hundreds of near-free nodes -- while densified pays gather + one
                // whole-tensor permute + scatter.
                {
                    double const overhead = _cost_model.node_overhead_us(Target::CPU);
                    size_t const elem     = c_h.element_size;
                    double       tiled    = 0.0;
                    for (size_t i = 0; i < p.a_coords.size(); ++i) {
                        size_t const bytes = tile_bytes(av, p.a_coords[i], elem) //
                                             + (is_zero(p.beta) ? 1 : 2) * tile_bytes(cv, p.c_coords[i], elem);
                        tiled += _cost_model.estimate_memory_time_us(bytes, Target::CPU) + overhead;
                    }
                    for (auto const &co : p.leftover) {
                        tiled += _cost_model.estimate_memory_time_us(2 * tile_bytes(cv, co, elem), Target::CPU) + overhead;
                    }
                    p.est_tiled_us = tiled;

                    size_t dense_elems = 1;
                    for (auto const &axis : *cv.sizes) {
                        size_t ext = 0;
                        for (int const s : axis) {
                            ext += static_cast<size_t>(s);
                        }
                        dense_elems *= ext;
                    }
                    size_t const dense_bytes = dense_elems * elem;
                    // Gather reads the A tiles and writes the buffer; the permute
                    // reads and writes whole buffers; the scatter reads the result
                    // and writes (for beta != 0 also reads) the C tiles.
                    p.est_dense_us = _cost_model.estimate_memory_time_us(2 * dense_bytes, Target::CPU)                           //
                                     + _cost_model.estimate_memory_time_us(2 * dense_bytes, Target::CPU)                         //
                                     + _cost_model.estimate_memory_time_us((is_zero(p.beta) ? 2 : 3) * dense_bytes, Target::CPU) //
                                     + 4 * overhead;
                }

                tiles_of(c_id, cv).insert(p.c_coords.begin(), p.c_coords.end());
                if (planning) {
                    plans.push_back(std::move(p));
                }
                continue;
            }

            // ── Tiled dot / dotc: dense scalar = sum over shared tiles ───────────
            if (auto const *ddesc = src.op_data.get_if<TiledDotDescriptor>()) {
                if (src.inputs.size() != 2 || src.outputs.size() != 1) {
                    continue;
                }
                TensorId const a_id = src.inputs[0];
                TensorId const b_id = src.inputs[1];
                TensorId const r_id = src.outputs[0];
                auto const    &a_h  = graph.tensor(a_id);
                auto const    &b_h  = graph.tensor(b_id);
                auto const    &r_h  = graph.tensor(r_id);
                if (!a_h.is_tiled || !b_h.is_tiled || r_h.is_tiled || a_h.dtype != b_h.dtype) {
                    continue;
                }
                TiledView av, bv;
                if (!bind_tiled(a_h, a_id, av) || !bind_tiled(b_h, b_id, bv)) {
                    decline("an operand has no backing tiled object");
                    continue;
                }
                if (*av.sizes != *bv.sizes) {
                    // The runtime throws on a grid mismatch; declining preserves that.
                    decline("operands do not share a tile grid");
                    continue;
                }
                auto const &pa = tiles_of(a_id, av);
                auto const &pb = tiles_of(b_id, bv);
                Plan        p;
                p.index     = ni;
                p.kind      = Plan::Kind::Dot;
                p.touched   = {a_id, b_id};
                p.dtype     = a_h.dtype;
                p.elem_size = a_h.element_size;
                p.src_a     = av;
                p.src_b     = bv;
                p.result_id = r_id;
                p.conj      = ddesc->conjugated;
                for (auto const &co : pa) {
                    if (pb.contains(co)) {
                        p.a_coords.push_back(co);
                    }
                }
                // No shared tiles is a valid reduction over nothing: the emitted
                // node writes exactly the 0 the runtime would.
                if (planning) {
                    plans.push_back(std::move(p));
                }
                continue;
            }

            // ── Tiled one-operand einsum: C = c_pf*C + a_pf*einsum(A) ─────────────
            // Mirrors detail::tiled_runtime_unary_einsum step for step, so the lowered graph matches
            // the opaque node exactly: every C tile that exists when the node runs is scaled by c_pf
            // first, then each stored A tile on every repeated letter's diagonal of tiles adds into
            // the C tile at its coordinates on C's letters (or into the dense one-element C) through
            // one dense one-operand einsum with C prefactor 1, in ascending order of A coordinates.
            // Nothing is screened: the runtime creates the C tile a zero A tile reaches.
            if (auto const *udesc = src.op_data.get_if<TiledUnaryEinsumDescriptor>()) {
                if (operand_inputs(src).size() != 1 || src.outputs.size() != 1) {
                    continue;
                }
                TensorId const a_id = src.inputs[0];
                TensorId const c_id = src.outputs[0];
                auto const    &a_h  = graph.tensor(a_id);
                auto const    &c_h  = graph.tensor(c_id);
                if (!a_h.is_tiled || a_h.dtype != c_h.dtype) {
                    continue;
                }
                auto const &aidx = udesc->a_indices;
                auto const &cidx = udesc->c_indices;
                TiledView   av, cv;
                if (!bind_tiled(a_h, a_id, av) || (c_h.is_tiled && !bind_tiled(c_h, c_id, cv))) {
                    decline("an operand has no backing tiled object");
                    continue;
                }
                // Every check below is one the runtime makes and throws on; declining leaves the
                // opaque node to throw it.
                if (av.rank != aidx.size()) {
                    decline("the operand's rank does not match its indices");
                    continue;
                }
                if (c_h.is_tiled) {
                    if (cv.rank != cidx.size()) {
                        decline("the output's rank does not match its indices");
                        continue;
                    }
                    if (graph.buffer_of(a_id) == graph.buffer_of(c_id)) {
                        decline("the output and the operand are the same tiled tensor");
                        continue;
                    }
                    if (!detail::misaligned_reduction_letter(aidx, *av.sizes, cidx, *cv.sizes).empty()) {
                        decline("tile partitions for a shared index disagree across operands");
                        continue;
                    }
                } else {
                    size_t elements = 1;
                    for (size_t const d : c_h.dims) {
                        elements *= d;
                    }
                    if (!cidx.empty() || elements != 1) {
                        decline("a dense output that is not the one element of a full reduction");
                        continue;
                    }
                    if (!c_h.has_impl()) {
                        decline("the reduction's dense output has no rank-erased storage to write");
                        continue;
                    }
                    if (!detail::misaligned_reduction_letter(aidx, *av.sizes, {}, {}).empty()) {
                        decline("tile partitions for a repeated index disagree");
                        continue;
                    }
                }

                // Where each output letter sits in A: its first axis there, as the runtime places it.
                std::vector<size_t> c_from_a(cidx.size());
                for (size_t k = 0; k < cidx.size(); ++k) {
                    c_from_a[k] = static_cast<size_t>(std::ranges::find(aidx, cidx[k]) - aidx.begin());
                }
                auto const on_diagonal = [&aidx](std::vector<int> const &co) {
                    for (size_t p = 0; p < aidx.size(); ++p) {
                        for (size_t q = p + 1; q < aidx.size(); ++q) {
                            if (aidx[p] == aidx[q] && co[p] != co[q]) {
                                return false;
                            }
                        }
                    }
                    return true;
                };

                Plan p;
                p.index     = ni;
                p.kind      = Plan::Kind::UnaryEinsum;
                p.touched   = c_h.is_tiled ? std::vector<TensorId>{a_id, c_id} : std::vector<TensorId>{a_id};
                p.dtype     = c_h.dtype;
                p.elem_size = c_h.element_size;
                p.src_a     = av;
                p.dst       = cv;
                p.result_id = c_h.is_tiled ? TensorId{0} : c_id;
                p.beta      = udesc->c_prefactor;
                p.unary     = UnaryEinsumDescriptor{.c_prefactor = PrefactorScalar{double{1}},
                                                    .a_prefactor = udesc->a_prefactor,
                                                    .c_indices   = cidx,
                                                    .a_indices   = aidx,
                                                    .conj_a      = udesc->conj_a};
                // The C tiles the runtime scales up front: those that exist when the node runs, which
                // against the final sets is every tile C ever holds (see the sweep comment above).
                std::set<std::vector<int>> reached;
                // tiles_of's set is ordered, so this is the runtime's ascending order of coordinates.
                for (auto const &a_co : tiles_of(a_id, av)) {
                    if (!on_diagonal(a_co)) {
                        continue;
                    }
                    std::vector<int> c_co(cidx.size());
                    for (size_t k = 0; k < cidx.size(); ++k) {
                        c_co[k] = a_co[c_from_a[k]];
                    }
                    // A tile with no elements adds nothing, and the runtime skips it, though a tiled C
                    // still gains the tile it reaches.
                    bool const empty = tile_bytes(av, a_co, 1) == 0 || (c_h.is_tiled && tile_bytes(cv, c_co, 1) == 0);
                    if (c_h.is_tiled) {
                        reached.insert(c_co);
                    }
                    if (empty) {
                        if (c_h.is_tiled) {
                            p.coords.push_back(std::move(c_co));
                        }
                        continue;
                    }
                    p.a_coords.push_back(a_co);
                    p.c_coords.push_back(std::move(c_co));
                }
                if (c_h.is_tiled && !is_one(p.beta)) {
                    auto const &pc = tiles_of(c_id, cv);
                    p.leftover.assign(pc.begin(), pc.end());
                    for (auto const &co : reached) {
                        if (!pc.contains(co)) {
                            p.leftover.push_back(co);
                        }
                    }
                }
                size_t const scales = c_h.is_tiled ? p.leftover.size() : (is_one(p.beta) ? 0 : 1);
                if (p.a_coords.empty() && scales == 0 && p.coords.empty()) {
                    continue; // nothing to write on any execution: leave the no-op alone
                }
                if (over_budget(p.a_coords.size() + scales)) {
                    decline(fmt::format("projected {} tile nodes exceeds the {}-node budget", p.a_coords.size() + scales, _max_nodes));
                    continue;
                }
                if (c_h.is_tiled) {
                    tiles_of(c_id, cv).insert(reached.begin(), reached.end());
                }
                if (planning) {
                    plans.push_back(std::move(p));
                }
                continue;
            }

            // ── Contraction ──────────────────────────────────────────────────────
            auto const *tdesc = src.op_data.get_if<TiledEinsumDescriptor>();
            if (tdesc == nullptr) {
                continue;
            }
            if (operand_inputs(src).size() != 2 || src.outputs.size() != 1) {
                continue;
            }
            TensorId const a_id = src.inputs[0];
            TensorId const b_id = src.inputs[1];
            TensorId const c_id = src.outputs[0];

            auto const &a_h = graph.tensor(a_id);
            auto const &b_h = graph.tensor(b_id);
            auto const &c_h = graph.tensor(c_id);

            // ── Full reduction: tiled A and B into a dense one-element C ─────────
            // The one mix capture records. It lowers to one reduction over the pairs of tiles the
            // runtime would visit, found by the same rule from the final tile sets.
            if (a_h.is_tiled && b_h.is_tiled && !c_h.is_tiled && tdesc->indices.spec.c_indices.empty()) {
                if (a_h.dtype != c_h.dtype || b_h.dtype != c_h.dtype) {
                    continue;
                }
                if (!c_h.has_impl()) {
                    decline("the reduction's dense output has no rank-erased storage to write");
                    continue;
                }
                TiledView av, bv;
                if (!bind_tiled(a_h, a_id, av) || !bind_tiled(b_h, b_id, bv)) {
                    decline("an operand has no backing tiled object");
                    continue;
                }
                auto const &spec = tdesc->indices.spec;
                if (!detail::misaligned_reduction_letter(spec.a_indices, *av.sizes, spec.b_indices, *bv.sizes).empty()) {
                    decline("tile partitions for a shared index disagree across operands"); // the runtime throws
                    continue;
                }
                Plan p;
                p.index     = ni;
                p.kind      = Plan::Kind::Reduction;
                p.touched   = {a_id, b_id};
                p.dtype     = a_h.dtype;
                p.elem_size = a_h.element_size;
                p.src_a     = av;
                p.src_b     = bv;
                p.result_id = c_id;
                p.spec      = spec;
                p.ab_pf     = tdesc->params.ab_pf;
                p.beta      = tdesc->params.c_pf;
                for (auto &[a_co, b_co] : detail::reduction_pairs(spec.a_indices, spec.b_indices, tiles_of(a_id, av), tiles_of(b_id, bv))) {
                    p.a_coords.push_back(std::move(a_co));
                    p.b_coords.push_back(std::move(b_co));
                }
                if (planning) {
                    plans.push_back(std::move(p));
                }
                continue;
            }

            if (!a_h.is_tiled || !b_h.is_tiled || !c_h.is_tiled) {
                continue; // no other mix is recorded; nothing to do here
            }
            if (a_h.dtype != c_h.dtype || b_h.dtype != c_h.dtype) {
                continue;
            }

            auto const &cidx = tdesc->indices.spec.c_indices;
            auto const &aidx = tdesc->indices.spec.a_indices;
            auto const &bidx = tdesc->indices.spec.b_indices;
            if (cidx.empty()) {
                decline("a full reduction into a tiled output, which the runtime refuses");
                continue;
            }

            // Unique index letters, in the same stable order the runtime uses (C, then
            // new from A, then new from B) so the enumeration matches exactly.
            std::vector<std::string> unique;
            auto                     add_unique = [&unique](std::vector<std::string> const &v) {
                for (auto const &s : v) {
                    if (std::ranges::find(unique, s) == unique.end()) {
                        unique.push_back(s);
                    }
                }
            };
            add_unique(cidx);
            add_unique(aidx);
            add_unique(bidx);
            size_t const nu = unique.size();
            auto pos = [&unique](std::string const &s) { return static_cast<size_t>(std::ranges::find(unique, s) - unique.begin()); };

            // Per-index grid extent and partition, validated for alignment across every
            // operand carrying that index. The runtime throws here; we decline.
            std::vector<int>              grid(nu, -1);
            std::vector<std::vector<int>> part(nu);
            bool                          aligned = true;
            auto                          absorb  = [&](std::vector<std::string> const &idx, std::vector<std::vector<int>> const &sizes) {
                if (idx.size() != sizes.size()) {
                    aligned = false;
                    return;
                }
                for (size_t ax = 0; ax < idx.size() && aligned; ++ax) {
                    size_t const u = pos(idx[ax]);
                    auto const  &p = sizes[ax];
                    if (grid[u] < 0) {
                        grid[u] = static_cast<int>(p.size());
                        part[u] = p;
                    } else if (grid[u] != static_cast<int>(p.size()) || part[u] != p) {
                        aligned = false;
                    }
                }
            };

            // Reach the concrete tiled objects to read grids, test tile presence, and
            // mint per-tile TensorIds. Everything type-dependent happens in here.
            TiledView av, bv, cv;
            if (!bind_tiled(a_h, a_id, av) || !bind_tiled(b_h, b_id, bv) || !bind_tiled(c_h, c_id, cv)) {
                decline("an operand has no backing tiled object");
                continue;
            }

            absorb(aidx, *av.sizes);
            absorb(bidx, *bv.sizes);
            absorb(cidx, *cv.sizes);
            if (!aligned || std::ranges::any_of(grid, [](int g) { return g <= 0; })) {
                decline("tile partitions for a shared index disagree across operands");
                continue;
            }

            // Enumeration order: CONTRACTED indices slowest, output indices fastest, so
            // every tile GEMM at the same accumulation step is emitted as one contiguous
            // run. GEMMBatching only batches a group whose span contains no outside node
            // touching the same buffers, and letting the contracted index vary fastest
            // drops each output tile's later accumulations in between the first writes,
            // which disqualifies every group. Ordering it this way is what makes the
            // tile GEMMs batchable at all.
            //
            // Per output tile the contracted steps stay in ascending order, so each tile
            // accumulates in exactly the order the runtime uses and the result is
            // bit-identical; only independent tiles move relative to each other.
            //
            // `unique` holds the C letters first (add_unique(cidx) ran first), so the
            // positions from cidx.size() up are exactly the contracted ones.
            std::vector<size_t> perm;
            perm.reserve(nu);
            for (size_t u = cidx.size(); u < nu; ++u) {
                perm.push_back(u);
            }
            for (size_t u = 0; u < cidx.size(); ++u) {
                perm.push_back(u);
            }
            std::vector<int> pgrid(nu);
            for (size_t t = 0; t < nu; ++t) {
                pgrid[t] = grid[perm[t]];
            }

            auto const   stride = grid_strides(pgrid);
            size_t const total  = stride.empty() ? 0 : stride[0] * static_cast<size_t>(pgrid[0]);
            if (total == 0) {
                continue;
            }
            if (over_budget(total)) {
                decline(fmt::format("projected {} tile combinations exceeds the {}-node budget", total, _max_nodes));
                continue;
            }

            std::vector<size_t> a_tab(aidx.size()), b_tab(bidx.size()), c_tab(cidx.size());
            for (size_t ax = 0; ax < aidx.size(); ++ax) {
                a_tab[ax] = pos(aidx[ax]);
            }
            for (size_t ax = 0; ax < bidx.size(); ++ax) {
                b_tab[ax] = pos(bidx[ax]);
            }
            for (size_t ax = 0; ax < cidx.size(); ++ax) {
                c_tab[ax] = pos(cidx[ax]);
            }

            auto const c_pf  = tdesc->params.c_pf;
            auto const ab_pf = tdesc->params.ab_pf;

            // Operand sparsity and which output tiles exist when this node runs --
            // all FINAL sets in this sweep. For inputs that is required, not merely
            // safe: a tile some later node creates already holds data here on every
            // execution after the first, so its combinations must be emitted (they
            // contract zeros the first time). For the output it decides c_pf below.
            auto const &pa = tiles_of(a_id, av);
            auto const &pb = tiles_of(b_id, bv);
            auto const  pc = tiles_of(c_id, cv); // by value: the loop below adds to the live set
            auto const &sa = screened_tiles(a_id, av);
            auto const &sb = screened_tiles(b_id, bv);

            ParsedEinsumSpec per_tile;
            per_tile.c_indices = cidx;
            per_tile.a_indices = aidx;
            per_tile.b_indices = bidx;
            per_tile.raw       = per_tile.render();

            // Index roles, so each tile contraction can be priced as a GEMM: an index
            // in C came from A or from B (M or N); one absent from C is contracted (K).
            std::vector<bool> in_c(nu, false), in_a(nu, false);
            for (auto const &nm : cidx) {
                in_c[pos(nm)] = true;
            }
            for (auto const &nm : aidx) {
                in_a[pos(nm)] = true;
            }
            size_t const                        elem_size = c_h.element_size;
            detail::TiledContractionShape const shape{.part = &part, .in_c = in_c, .in_a = in_a, .element_size = elem_size};

            Plan                             plan;
            std::map<std::vector<int>, bool> written; // output coord -> already written once
            std::vector<std::vector<int>>    pair_ucoords;
            for (size_t s = 0; s < total; ++s) {
                size_t           rem = s;
                std::vector<int> ucoord(nu);
                for (size_t t = 0; t < nu; ++t) {
                    ucoord[perm[t]] = static_cast<int>(rem / stride[t]);
                    rem %= stride[t];
                }
                std::vector<int> acoord(aidx.size()), bcoord(bidx.size()), ccoord(cidx.size());
                for (size_t ax = 0; ax < aidx.size(); ++ax) {
                    acoord[ax] = ucoord[a_tab[ax]];
                }
                for (size_t ax = 0; ax < bidx.size(); ++ax) {
                    bcoord[ax] = ucoord[b_tab[ax]];
                }
                if (!pa.contains(acoord) || !pb.contains(bcoord)) {
                    continue; // structural zero
                }
                if (sa.contains(acoord) || sb.contains(bcoord)) {
                    // Numerically zero operand: contributes nothing. Treated exactly
                    // like an absent tile, so if this leaves the output tile with no
                    // contribution at all it is simply never created, and the next
                    // contraction sees it as absent.
                    if (planning) {
                        ++_stats.num_screened;
                    }
                    continue;
                }
                for (size_t ax = 0; ax < cidx.size(); ++ax) {
                    ccoord[ax] = ucoord[c_tab[ax]];
                }

                bool const first = !written[ccoord];
                // The first write to a tile carries the real c_pf (the runtime's
                // up-front scale of an existing tile). Against the final set every
                // written tile "pre-exists": minted zero for the first execution,
                // where c_pf*0 degenerates to the overwrite, and holding the previous
                // execution's value on every replay, where c_pf is load-bearing --
                // an overwrite there would drop the accumulation semantics.
                PrefactorScalar const node_c_pf = first ? (pc.contains(ccoord) ? c_pf : PrefactorScalar{double{0}}) //
                                                        : PrefactorScalar{double{1}};

                // This tile contraction priced as the GEMM its index roles make it.
                plan.est_tiled_us += detail::tile_pair_cost_us(_cost_model, shape, ucoord);

                plan.a_coords.push_back(acoord);
                plan.b_coords.push_back(bcoord);
                plan.c_coords.push_back(ccoord);
                plan.c_pfs.push_back(node_c_pf);
                pair_ucoords.push_back(std::move(ucoord));
                written[ccoord] = true;
            }

            // The blocks those pairs form: which tiles would make one GEMM if gathered together.
            {
                auto const repeats = [](std::vector<std::string> const &idx) {
                    std::set<std::string> const once(idx.begin(), idx.end());
                    return once.size() != idx.size();
                };
                auto const batched = std::ranges::any_of(cidx, [&](std::string const &nm) {
                    return std::ranges::find(aidx, nm) != aidx.end() && std::ranges::find(bidx, nm) != bidx.end();
                });
                auto const orders  = matrix_orders(per_tile);
                if (repeats(aidx) || repeats(bidx) || repeats(cidx)) {
                    plan.no_blocks = "an operand repeats an index";
                } else if (batched) {
                    plan.no_blocks = "an index in A, B and C at once makes each block a batched GEMM, which is not grouped";
                } else if (!orders) {
                    plan.no_blocks = "an index is summed within one operand";
                } else {
                    std::vector<bool> in_b(nu, false);
                    for (auto const &nm : bidx) {
                        in_b[pos(nm)] = true;
                    }
                    plan.orders = *orders;
                    plan.blocks = detail::tile_blocks(_cost_model, shape, in_b, pair_ucoords, orders->permuted());
                }
            }

            // The densified alternative: one contraction over the FULL extents, plus the
            // cost of marshalling every operand in and the result back out.
            // In the graph its two gathers and its scatter are nodes of their own, and A's and B's
            // buffers allocations of their own, as a block's are.
            plan.est_dense_us = detail::densified_cost_us(_cost_model, shape) + 3.0 * _cost_model.cpu.kernel_launch_overhead_us +
                                2.0 * _cost_model.cpu.alloc_overhead_us;

            // Pre-existing output tiles that received NO contribution are still scaled by
            // c_pf in the runtime. Emitting only the contributing nodes would leave them
            // untouched - a silent numerical difference - so scale them explicitly.
            for (auto const &coord : pc) {
                if (!written.contains(coord)) {
                    plan.leftover.push_back(coord);
                }
            }

            if (plan.a_coords.empty() && plan.leftover.empty()) {
                // Every tile pair was a structural zero and nothing pre-existed: the
                // original node is a no-op, but leave it rather than silently changing
                // what the graph contains.
                continue;
            }

            plan.index       = ni;
            plan.kind        = Plan::Kind::Einsum;
            plan.touched     = {a_id, b_id, c_id};
            plan.dtype       = c_h.dtype;
            plan.elem_size   = elem_size;
            plan.src_a       = av;
            plan.src_b       = bv;
            plan.dst         = cv;
            plan.spec        = per_tile;
            plan.ab_pf       = ab_pf;
            plan.leftover_pf = c_pf;
            // C now holds everything it held before plus every tile this contraction
            // writes, which is what a later consumer of C must see.
            auto &pc_live = tiles_of(c_id, cv);
            pc_live.insert(plan.c_coords.begin(), plan.c_coords.end());
            if (planning) {
                plans.push_back(std::move(plan));
            }
        }
    }

    // ── Stranding fixpoint ───────────────────────────────────────────────────
    // Expanding a node replaces its whole-tensor reads and writes with per-tile
    // ones, so the whole-tensor TensorId loses every reference the expansion
    // owned. Any node left behind that still names that id would have its
    // dependency edge silently dropped: with no writer, a reader can be scheduled
    // before the tiles are filled. A candidate may therefore expand only if every
    // node touching its tiled tensors expands too, and rejecting one candidate can
    // strand another, so this iterates to a fixpoint.
    std::vector<bool> alive(plans.size(), true);
    for (size_t p = 0; p < plans.size(); ++p) {
        if (std::ranges::any_of(plans[p].touched, [&](TensorId tid) { return shared.contains(tid); })) {
            alive[p]        = false;
            Node const &nd  = nodes[plans[p].index];
            auto const  why = "a tiled operand is shared with another graph of the tree, whose nodes this graph's plan cannot see";
            ++_stats.num_declined;
            report(2, fmt::format("declining '{}': {}", nd.label, why));
            EINSUMS_LOG_DEBUG("TiledExpansion: declining node {} - {}", nd.id, why);
        }
    }
    for (bool changed = true; changed;) {
        changed = false;

        std::unordered_set<size_t> expanding;
        for (size_t p = 0; p < plans.size(); ++p) {
            if (alive[p]) {
                expanding.insert(plans[p].index);
            }
        }

        std::unordered_set<TensorId> stranded;
        for (size_t i = 0; i < n; ++i) {
            if (expanding.contains(i)) {
                continue;
            }
            auto note = [&](TensorId tid) {
                if (auto const *h = graph.find_tensor(tid); h != nullptr && h->is_tiled) {
                    stranded.insert(tid);
                }
            };
            for (auto tid : nodes[i].inputs) {
                note(tid);
            }
            for (auto tid : nodes[i].outputs) {
                note(tid);
            }
        }

        for (size_t p = 0; p < plans.size(); ++p) {
            if (!alive[p]) {
                continue;
            }
            bool const hit = std::ranges::any_of(plans[p].touched, [&](TensorId tid) { return stranded.contains(tid); });
            if (hit) {
                alive[p]        = false;
                changed         = true;
                Node const &nd  = nodes[plans[p].index];
                auto const  why = "a tiled operand is also used by a node that cannot expand, so expanding would drop that dependency";
                ++_stats.num_declined;
                report(2, fmt::format("declining '{}': {}", nd.label, why));
                EINSUMS_LOG_DEBUG("TiledExpansion: declining node {} - {}", nd.id, why);
            }
        }
    }

    // ── Densified lowering ───────────────────────────────────────────────────
    // Gather each tiled operand into a dense buffer, contract once, scatter the
    // result back. Chosen when the tiles are too small to be worth a dispatch
    // each; see the gate at the emit site.
    //
    // The buffers are deferred graph intermediates (see declare_buffer below), so the dense
    // contraction is a normal Einsum node that later passes can reason about, and each buffer
    // is held only between its first writer and its last reader.
    //
    // A dense gather already emitted and still valid at this point in the emission.
    // One tiled operand is typically contracted many times in a row -- the CCSD
    // residual gathers t1 into a dense buffer 33 times and t2 eleven times -- and
    // re-copying it for each is pure waste while nothing has written it.
    //
    // The key is the exact list of tile ids gathered, which is what makes this safe
    // in both directions: a tensor that has since GAINED a tile produces a
    // different list and misses, and an entry is dropped outright as soon as any
    // emitted node writes a tile it covers. Entries can only be invalidated by
    // nodes this pass emits, because a candidate whose tiled operands are touched
    // by a node that does not expand is rejected by the stranding fixpoint above.
    struct GatheredBuffer {
        std::vector<size_t>          dims;
        std::vector<TensorId>        sources;
        std::unordered_set<TensorId> source_set;
        TensorId                     buffer{0};
    };
    std::vector<GatheredBuffer> gathered;

    // Dense extent of an operand axis is the sum of its tile sizes; a tile's
    // offset along that axis is the prefix sum below its grid coordinate.
    auto dense_dims = [](TiledView const &v) {
        std::vector<size_t> d(v.rank, 0);
        for (size_t ax = 0; ax < v.rank; ++ax) {
            for (int const sz : (*v.sizes)[ax]) {
                d[ax] += static_cast<size_t>(sz);
            }
        }
        return d;
    };

    // Where one tile lands in the dense buffer, as runs the executor can copy
    // without consulting anything. Both sides are column-major, so the buffer's
    // axis 0 and the tile's are equally contiguous and a run is the tile's
    // extent along it.
    auto window_of = [](TiledView const &v, std::vector<int> const &co, std::vector<size_t> const &dims) {
        std::vector<size_t> stride(v.rank, 1);
        for (size_t ax = 1; ax < v.rank; ++ax) {
            stride[ax] = stride[ax - 1] * dims[ax - 1];
        }
        auto extent_at = [&](size_t ax) { return static_cast<size_t>((*v.sizes)[ax][static_cast<size_t>(co[ax])]); };

        TileWindow w;
        w.id = v.tile_id(co);
        for (size_t ax = 0; ax < v.rank; ++ax) {
            size_t offset = 0;
            for (int k = 0; k < co[ax]; ++k) {
                offset += static_cast<size_t>((*v.sizes)[ax][static_cast<size_t>(k)]);
            }
            w.base += offset * stride[ax];
        }
        w.run = extent_at(0);
        for (size_t ax = 1; ax < v.rank; ++ax) {
            w.extent.push_back(extent_at(ax));
            w.step.push_back(stride[ax]);
            w.runs *= extent_at(ax);
        }
        return w;
    };

    // Gather one tiled operand into a fresh dense buffer: zero, then copy every
    // stored tile (an absent tile is a structural zero, which is exactly what the
    // zeroed buffer already holds). Reuses a buffer already holding this exact
    // tile set if one is still valid, in which case no node is emitted at all.
    // Shared by the densified einsum and densified permute lowerings.
    // The parent a view copy can be gathered from in place of the copy, for a consumer at node
    // @p consumer: only when nothing between the copy and the consumer writes the parent, since the
    // gather reads it at the consumer's position and the copy was taken at its own.
    auto view_copy_source = [&](TensorId copy_id, size_t consumer, TiledView &parent) -> ViewCopySource const * {
        auto const it = view_copies.find(copy_id);
        if (it == view_copies.end() || it->second.node >= consumer) {
            return nullptr;
        }
        TensorId const parent_buf = graph.buffer_of(it->second.parent);
        for (size_t j = it->second.node + 1; j < consumer; ++j) {
            for (TensorId const out : graph.effective_io(nodes[j]).second) {
                if (graph.buffer_of(out) == parent_buf) {
                    return nullptr;
                }
            }
        }
        if (!bind_tiled(graph.tensor(it->second.parent), it->second.parent, parent)) {
            return nullptr;
        }
        return &it->second;
    };

    // The window of a view's slice of the parent tile at @p co, placed where the view's tile sits in
    // a dense buffer over the view's extents (@p v's grid). The parent tile is column-major, so the
    // slice's runs are contiguous along axis 0 and stepped by the tile's strides along the rest.
    auto sliced_window_of = [](TiledView const &v, TiledView const &parent, std::vector<std::vector<std::pair<int, int>>> const &ranges,
                               std::vector<int> const &co, std::vector<size_t> const &dims) {
        std::vector<size_t> stride(v.rank, 1), tile_stride(v.rank, 1);
        for (size_t ax = 1; ax < v.rank; ++ax) {
            stride[ax]      = stride[ax - 1] * dims[ax - 1];
            tile_stride[ax] = tile_stride[ax - 1] * static_cast<size_t>((*parent.sizes)[ax - 1][static_cast<size_t>(co[ax - 1])]);
        }
        auto extent_at = [&](size_t ax) { return static_cast<size_t>((*v.sizes)[ax][static_cast<size_t>(co[ax])]); };

        TileWindow w;
        w.id = parent.tile_id(co);
        for (size_t ax = 0; ax < v.rank; ++ax) {
            size_t offset = 0;
            for (int k = 0; k < co[ax]; ++k) {
                offset += static_cast<size_t>((*v.sizes)[ax][static_cast<size_t>(k)]);
            }
            w.base += offset * stride[ax];
            w.tile_base += static_cast<size_t>(ranges[ax][static_cast<size_t>(co[ax])].first) * tile_stride[ax];
        }
        w.run = extent_at(0);
        for (size_t ax = 1; ax < v.rank; ++ax) {
            w.extent.push_back(extent_at(ax));
            w.step.push_back(stride[ax]);
            w.tile_step.push_back(tile_stride[ax]);
            w.runs *= extent_at(ax);
        }
        return w;
    };

    // A buffer for a gather, a contraction or a permute is a deferred graph intermediate
    // (expr::declare_scratch), so Materialization allocates it before its first writer and
    // FreeInsertion frees it after its last reader. Executors find it through the graph at execute
    // time, never through the object, so a slot a later pass redirects is followed.
    auto declare_buffer = [&graph]<typename T>(T /*tag*/, std::string name, std::vector<size_t> const &dims) -> TensorId {
        TensorId const id = expr::declare_scratch(graph, std::move(name), packed_gemm::get_scalar_type<T>(), dims);
        if (id == 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "TiledExpansion: graph '{}' could not register a buffer", graph.name());
        }
        return id;
    };

    auto make_dense_gather = [&]<typename T>(T /*tag*/, TiledView const &v, std::vector<size_t> const &dims, char const *what,
                                             std::vector<Node> &out, std::vector<std::vector<int>> const &planned, TensorId source_id = 0,
                                             size_t consumer = 0) -> TensorId {
        using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;

        std::vector<TileWindow> windows;
        std::vector<TensorId>   ins;
        TiledView               parent;
        if (auto const *src = source_id != 0 ? view_copy_source(source_id, consumer, parent) : nullptr) {
            for (auto const &co : parent.coords()) {
                windows.push_back(sliced_window_of(v, parent, src->ranges, co, dims));
                ins.push_back(windows.back().id);
            }
        } else {
            // The tiles the operand holds now, and every tile the per-tile lowering would read.
            // Those include tiles a node later in the graph creates, which the tensor does not hold
            // yet while this node is emitted; a gather over only the first set ran every replay
            // after the first without them.
            std::set<std::vector<int>> coords;
            for (auto const &co : v.coords()) {
                coords.insert(co);
            }
            coords.insert(planned.begin(), planned.end());
            for (auto const &co : coords) {
                windows.push_back(window_of(v, co, dims));
                ins.push_back(windows.back().id);
            }
        }
        for (auto const &have : gathered) {
            if (have.dims == dims && have.sources == ins) {
                ++_stats.num_gathers_reused;
                return have.buffer;
            }
        }

        TensorId const buf_id = declare_buffer(T{}, fmt::format("densify_{}", what), dims);

        Node g;
        g.id              = graph.reserve_node_id();
        g.kind            = OpKind::TileGather;
        g.label           = fmt::format("tile_gather({})", what);
        g.inputs          = ins;
        g.outputs         = {buf_id};
        auto const anchor = graph.anchor();
        use_custom_executor(g, [anchor, buf_id, windows = std::move(windows)]() {
            auto *buf = static_cast<Dense *>(anchor->graph().live_tensor_ptr(buf_id));
            buf->zero();
            T *dest = buf->data();
            for (auto const &w : windows) {
                T const *tile = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(w.id))->data();
                for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                    T       *d = dest + buffer_offset;
                    T const *s = tile + tile_offset;
                    for (size_t i = 0; i < w.run; ++i) {
                        d[i] = s[i];
                    }
                });
            }
        });
        out.push_back(std::move(g));
        gathered.push_back(
            {.dims = dims, .sources = ins, .source_set = std::unordered_set<TensorId>(ins.begin(), ins.end()), .buffer = buf_id});
        return buf_id;
    };

    // Scatter a dense result buffer back into the given output tiles, each as
    // C_tile = pf * C_tile + dense_slice (pf == 0 is a pure overwrite). Shared by
    // the densified einsum and densified permute lowerings.
    auto make_dense_scatter = [&]<typename T>(T /*tag*/, TensorId idc, TiledView const &dst, std::vector<size_t> const &dc,
                                              std::vector<std::vector<int>> const &c_tiles, std::vector<PrefactorScalar> const &c_tile_pf,
                                              std::vector<Node> &out) {
        using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;

        std::vector<TileWindow>      dsts;
        std::vector<PrefactorScalar> pfs;
        std::vector<TensorId>        outs;
        for (size_t i = 0; i < c_tiles.size(); ++i) {
            dsts.push_back(window_of(dst, c_tiles[i], dc));
            pfs.push_back(c_tile_pf[i]);
            outs.push_back(dsts.back().id);
        }
        Node sc;
        sc.id     = graph.reserve_node_id();
        sc.kind   = OpKind::TileScatter;
        sc.label  = "tile_scatter(C)";
        sc.inputs = {idc};
        // A nonzero prefactor reads the destination, so declare it an input too
        // (the RMW convention) or a later pass may reorder past the read.
        for (size_t i = 0; i < outs.size(); ++i) {
            if (!is_zero(pfs[i])) {
                sc.inputs.push_back(outs[i]);
            }
        }
        sc.outputs        = outs;
        auto const anchor = graph.anchor();
        use_custom_executor(sc, [anchor, idc, dsts = std::move(dsts), pfs = std::move(pfs)]() {
            T const *source = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(idc))->data();
            for (size_t i = 0; i < dsts.size(); ++i) {
                auto const &w    = dsts[i];
                T          *tile = static_cast<Dense *>(anchor->graph().live_tensor_ptr(w.id))->data();
                if (is_zero(pfs[i])) {
                    for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                        T const *s = source + buffer_offset;
                        T       *d = tile + tile_offset;
                        for (size_t k = 0; k < w.run; ++k) {
                            d[k] = s[k];
                        }
                    });
                } else {
                    T const pf = as<T>(pfs[i]);
                    for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                        T const *s = source + buffer_offset;
                        T       *d = tile + tile_offset;
                        for (size_t k = 0; k < w.run; ++k) {
                            d[k] = pf * d[k] + s[k];
                        }
                    });
                }
            }
        });
        out.push_back(std::move(sc));
    };

    auto emit_densified = [&](Plan const &pl, std::vector<Node> &out) -> bool {
        size_t const ra = pl.src_a.rank, rb = pl.src_b.rank, rc = pl.dst.rank;

        // The executors walk their odometer on the stack; decline rather than
        // grow it per replay. Checked before anything is emitted, so declining
        // leaves the per-tile lowering a clean slate.
        if (ra > kMaxWindowRank || rb > kMaxWindowRank || rc > kMaxWindowRank) {
            return false;
        }

        std::vector<size_t> const da = dense_dims(pl.src_a), db = dense_dims(pl.src_b), dc = dense_dims(pl.dst);

        // Distinct output tiles, each with the prefactor its FIRST write carried.
        // The dense contraction produces the whole sum, so the scatter applies that
        // prefactor once: C_tile = c_pf * C_tile + dense_slice.
        std::vector<std::vector<int>> c_tiles;
        std::vector<PrefactorScalar>  c_tile_pf;
        {
            std::map<std::vector<int>, size_t> seen;
            for (size_t i = 0; i < pl.c_coords.size(); ++i) {
                if (auto const it = seen.find(pl.c_coords[i]); it == seen.end()) {
                    seen.emplace(pl.c_coords[i], c_tiles.size());
                    c_tiles.push_back(pl.c_coords[i]);
                    c_tile_pf.push_back(pl.c_pfs[i]);
                }
            }
        }

        bool ok = true;
        detail::dispatch_scalar_type(pl.dtype, [&]<typename T>(T tag) {
            using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;

            TensorId const idc = declare_buffer(tag, "densify_c", dc);

            TensorId const ida = make_dense_gather(tag, pl.src_a, da, "a", out, pl.a_coords, pl.touched[0], pl.index);
            TensorId const idb = make_dense_gather(tag, pl.src_b, db, "b", out, pl.b_coords, pl.touched[1], pl.index);

            // One dense contraction. c_pf is 0 because the scatter applies the real
            // one per output tile; ab_pf rides along here as it would per tile.
            out.push_back(graph.make_einsum_node(ida, idb, idc, pl.spec, PrefactorScalar{double{0}}, pl.ab_pf,
                                                 /*conj_a=*/false, /*conj_b=*/false, "densified_einsum"));

            // Scatter into exactly the tiles the per-tile path would have written,
            // so symmetry-forbidden output blocks are still never created.
            make_dense_scatter(tag, idc, pl.dst, dc, c_tiles, c_tile_pf, out);
        });
        return ok;
    };

    // Densified permute: gather A into a dense buffer, permute ONCE, scatter into
    // C. The gathered buffer holds zeros wherever A has no tile, so the permuted
    // buffer is zero over every C tile the permutation never reaches -- scattering
    // C_tile = beta*C_tile + slice over targets AND leftovers alike therefore
    // reproduces the leftover-scale rule with no separate scale nodes.
    auto emit_densified_permute = [&](Plan const &pl, std::vector<Node> &out) -> bool {
        if (pl.src_a.rank > kMaxWindowRank || pl.dst.rank > kMaxWindowRank) {
            return false;
        }

        std::vector<size_t> const da = dense_dims(pl.src_a), dc = dense_dims(pl.dst);

        std::vector<std::vector<int>> c_tiles = pl.c_coords;
        c_tiles.insert(c_tiles.end(), pl.leftover.begin(), pl.leftover.end());
        std::vector<PrefactorScalar> const c_tile_pf(c_tiles.size(), pl.beta);

        detail::dispatch_scalar_type(pl.dtype, [&]<typename T>(T tag) {
            using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;

            TensorId const idc = declare_buffer(tag, "densify_c", dc);

            TensorId const ida = make_dense_gather(tag, pl.src_a, da, "a", out, pl.a_coords);

            // One dense permute carrying alpha; beta is 0 here because the scatter
            // applies the real beta per output tile.
            out.push_back(emit_tile_permute(ida, idc, pl.pspec, pl.alpha, PrefactorScalar{double{0}}, pl.dtype, "densified_permute"));

            make_dense_scatter(tag, idc, pl.dst, dc, c_tiles, c_tile_pf, out);
        });
        return true;
    };

    // ── Blocked lowering ─────────────────────────────────────────────────────
    // One block of tile pairs (see detail::tile_blocks) is one GEMM once its tiles sit side by side:
    // A's tiles as a matrix of the block's row keys by its contracted keys, B's as column keys by
    // contracted keys, C's as row keys by column keys. Each tile occupies a rectangle of its
    // operand's matrix, so placing it is a copy of column runs, as the dense gather's windows are,
    // after the tile is permuted into the matrix's axis order if it is not stored in it.
    // The matrices' axis orders are MatrixOrders, fixed at planning so the pricing can count the
    // tiles that need a permute.
    struct BlockSide {
        TiledView const   *view{nullptr};
        std::vector<int>   order;   ///< the matrix's axes, as positions in the operand's own index list
        size_t             lead{0}; ///< how many of them make the matrix's first dimension
        [[nodiscard]] bool identity() const {
            for (size_t w = 0; w < order.size(); ++w) {
                if (order[w] != static_cast<int>(w)) {
                    return false;
                }
            }
            return true;
        }
        /// The tile's coordinates on the matrix's first dimension (first) or its second.
        [[nodiscard]] std::vector<int> key(std::vector<int> const &co, bool first) const {
            std::vector<int> out;
            for (size_t w = first ? 0 : lead; w < (first ? lead : order.size()); ++w) {
                out.push_back(co[static_cast<size_t>(order[w])]);
            }
            return out;
        }
        /// Elements of a tile along those axes.
        [[nodiscard]] size_t extent(std::vector<int> const &co, bool first) const {
            size_t e = 1;
            for (size_t w = first ? 0 : lead; w < (first ? lead : order.size()); ++w) {
                auto const ax = static_cast<size_t>(order[w]);
                e *= static_cast<size_t>((*view->sizes)[ax][static_cast<size_t>(co[ax])]);
            }
            return e;
        }
        /// The tile's extents, in its own axis order.
        [[nodiscard]] std::vector<size_t> dims(std::vector<int> const &co) const {
            std::vector<size_t> d(view->rank);
            for (size_t ax = 0; ax < view->rank; ++ax) {
                d[ax] = static_cast<size_t>((*view->sizes)[ax][static_cast<size_t>(co[ax])]);
            }
            return d;
        }
        /// The permute spec between the tile's axes and the matrix's, letters standing for axes.
        [[nodiscard]] std::pair<std::string, std::string> letters() const {
            std::string tile, matrix;
            for (size_t ax = 0; ax < order.size(); ++ax) {
                tile.push_back(static_cast<char>('a' + ax));
                matrix.push_back(static_cast<char>('a' + order[ax]));
            }
            return {tile, matrix};
        }
    };
    /// A key's offset along a matrix dimension and its extent there; keys in ascending order, so a
    /// matrix's layout is a function of the tiles it holds.
    using KeyPlacement    = std::map<std::vector<int>, std::pair<size_t, size_t>>;
    auto const place_keys = [](KeyPlacement &keys) {
        size_t total = 0;
        for (auto &[k, at] : keys) {
            at.first = total;
            total += at.second;
        }
        return total;
    };

    // Gather one operand's tiles of a block into a (first x second) matrix. Zeroed first unless the
    // tiles cover it, which they do for a complete block; a hole holds zero, as an absent tile does
    // in the dense gather.
    //
    // Never reused, unlike the dense gather. A buffer lives from its gather to its last reader, so
    // reusing one holds it across every node in between: the CC-like graph's T2, gathered alike for
    // its W term and its ladder, kept a second copy of T2 alive across the terms between them. A
    // block worth grouping spends far longer in its GEMM than in a bandwidth-bound copy of its
    // operands, so gathering again costs little, and the memory a reuse would hold is what a
    // budgeted, backed program is short of.
    auto make_block_gather = [&]<typename T>(T /*tag*/, BlockSide const &side, std::set<std::vector<int>> const &tiles,
                                             KeyPlacement const &first, KeyPlacement const &second, size_t rows, size_t cols,
                                             char const *what, std::vector<Node> &out) -> TensorId {
        using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;

        std::vector<TileWindow>          windows;
        std::vector<std::vector<size_t>> tile_dims;
        std::vector<TensorId>            ins;
        size_t                           largest = 0;
        for (auto const &co : tiles) {
            auto const &[r0, rn] = first.at(side.key(co, true));
            auto const &[c0, cn] = second.at(side.key(co, false));
            TileWindow w;
            w.id   = side.view->tile_id(co);
            w.base = r0 + c0 * rows;
            w.run  = rn;
            w.runs = cn;
            w.extent.push_back(cn);
            w.step.push_back(rows);
            windows.push_back(w);
            ins.push_back(w.id);
            tile_dims.push_back(side.dims(co));
            largest = std::max(largest, rn * cn);
        }
        std::vector<size_t> const dims{rows, cols};
        TensorId const            buf_id = declare_buffer(T{}, fmt::format("block_{}", what), dims);

        bool const covered  = tiles.size() == first.size() * second.size();
        bool const permuted = !side.identity();
        auto       scratch  = std::make_shared<std::vector<T>>(permuted ? largest : 0);
        auto const spec     = [&] {
            auto const [tile, matrix] = side.letters();
            return fmt::format("{} <- {}", matrix, tile);
        }();
        std::vector<int> order = side.order;

        Node g;
        g.id              = graph.reserve_node_id();
        g.kind            = OpKind::TileGather;
        g.label           = fmt::format("block_gather({})", what);
        g.inputs          = ins;
        g.outputs         = {buf_id};
        auto const anchor = graph.anchor();
        use_custom_executor(g, [anchor, buf_id, windows = std::move(windows), tile_dims = std::move(tile_dims), covered, permuted, scratch,
                                spec, order = std::move(order)]() {
            auto *buf = static_cast<Dense *>(anchor->graph().live_tensor_ptr(buf_id));
            if (!covered) {
                buf->zero();
            }
            T *dest = buf->data();
            for (size_t i = 0; i < windows.size(); ++i) {
                auto const &w    = windows[i];
                T          *tile = static_cast<Dense *>(anchor->graph().live_tensor_ptr(w.id))->data();
                T const    *src  = tile;
                if (permuted) {
                    std::vector<size_t> matrix_dims(order.size());
                    for (size_t ax = 0; ax < order.size(); ++ax) {
                        matrix_dims[ax] = tile_dims[i][static_cast<size_t>(order[ax])];
                    }
                    einsums::detail::TensorImpl<T> const from(tile, tile_dims[i], false);
                    einsums::detail::TensorImpl<T>       into(scratch->data(), matrix_dims, false);
                    tensor_permute::permute(spec, T{0}, &into, T{1}, from);
                    src = scratch->data();
                }
                for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                    T       *d = dest + buffer_offset;
                    T const *s = src + tile_offset;
                    for (size_t k = 0; k < w.run; ++k) {
                        d[k] = s[k];
                    }
                });
            }
        });
        out.push_back(std::move(g));
        return buf_id;
    };

    // One tile pair of a contraction, as the per-tile lowering emits it.
    auto emit_tile_einsum = [&graph](Plan const &pl, size_t i) {
        return graph.make_einsum_node(pl.src_a.tile_id(pl.a_coords[i]), pl.src_b.tile_id(pl.b_coords[i]), pl.dst.tile_id(pl.c_coords[i]),
                                      pl.spec, pl.c_pfs[i], pl.ab_pf, /*conj_a=*/false, /*conj_b=*/false,
                                      fmt::format("tile_einsum({})", fmt::join(pl.c_coords[i], ",")));
    };

    // Lower the blocks of a contraction that @p group marks to a gather of A's and B's tiles, one 2D
    // einsum, and a scatter into exactly the C tiles the block's pairs write, each as
    // C_tile = c_pf * C_tile + slice with the prefactor its first write carries; the other blocks'
    // pairs stay one node each. A C tile belongs to one block, since its row key does, so every tile
    // is written by one lowering and scattered once. Only for a plan with blocks, whose matrix orders
    // planning recorded.
    auto emit_blocks = [&](Plan const &pl, std::vector<bool> const &group, std::vector<Node> &out) {
        auto const &o = pl.orders;
        BlockSide   a{.view = &pl.src_a, .order = o.a, .lead = o.a_lead};
        BlockSide   b{.view = &pl.src_b, .order = o.b, .lead = o.b_lead};
        BlockSide   c{.view = &pl.dst, .order = o.c, .lead = o.c_lead};

        ParsedEinsumSpec matrix;
        matrix.c_indices = {"m", "n"};
        matrix.a_indices = {"m", "k"};
        matrix.b_indices = {"n", "k"};
        matrix.raw       = matrix.render();

        detail::dispatch_scalar_type(pl.dtype, [&]<typename T>(T tag) {
            using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;
            for (size_t bi = 0; bi < pl.blocks.size(); ++bi) {
                if (!group[bi]) {
                    continue;
                }
                auto const                   &blk = pl.blocks[bi];
                KeyPlacement                  rows, cols, ks;
                std::set<std::vector<int>>    a_tiles, b_tiles;
                std::vector<std::vector<int>> c_tiles;
                std::vector<PrefactorScalar>  c_pfs;
                std::set<std::vector<int>>    c_seen;
                for (size_t const p : blk.pair_index) {
                    auto const &ac = pl.a_coords[p], &bc = pl.b_coords[p], &cc = pl.c_coords[p];
                    rows.try_emplace(a.key(ac, true), 0, a.extent(ac, true));
                    ks.try_emplace(a.key(ac, false), 0, a.extent(ac, false));
                    cols.try_emplace(b.key(bc, true), 0, b.extent(bc, true));
                    a_tiles.insert(ac);
                    b_tiles.insert(bc);
                    if (c_seen.insert(cc).second) {
                        c_tiles.push_back(cc);
                        c_pfs.push_back(pl.c_pfs[p]);
                    }
                }
                size_t const m = place_keys(rows), n = place_keys(cols), k = place_keys(ks);

                TensorId const ida = make_block_gather(tag, a, a_tiles, rows, ks, m, k, "a", out);
                TensorId const idb = make_block_gather(tag, b, b_tiles, cols, ks, n, k, "b", out);

                TensorId const idc = declare_buffer(tag, "block_c", {m, n});
                // c_pf is 0 here: the scatter applies each tile's own.
                out.push_back(graph.make_einsum_node(ida, idb, idc, matrix, PrefactorScalar{double{0}}, pl.ab_pf,
                                                     /*conj_a=*/false, /*conj_b=*/false, fmt::format("block_einsum({}x{}x{})", m, n, k)));

                std::vector<TileWindow>          dsts;
                std::vector<std::vector<size_t>> tile_dims;
                std::vector<TensorId>            outs;
                size_t                           largest = 0;
                for (auto const &cc : c_tiles) {
                    auto const &[r0, rn] = rows.at(c.key(cc, true));
                    auto const &[c0, cn] = cols.at(c.key(cc, false));
                    TileWindow w;
                    w.id   = pl.dst.tile_id(cc);
                    w.base = r0 + c0 * m;
                    w.run  = rn;
                    w.runs = cn;
                    w.extent.push_back(cn);
                    w.step.push_back(m);
                    dsts.push_back(w);
                    outs.push_back(w.id);
                    tile_dims.push_back(c.dims(cc));
                    largest = std::max(largest, rn * cn);
                }
                Node sc;
                sc.id     = graph.reserve_node_id();
                sc.kind   = OpKind::TileScatter;
                sc.label  = "block_scatter(C)";
                sc.inputs = {idc};
                for (size_t i = 0; i < outs.size(); ++i) {
                    if (!is_zero(c_pfs[i])) {
                        sc.inputs.push_back(outs[i]); // the destination is read, as the dense scatter declares it
                    }
                }
                sc.outputs          = outs;
                bool const permuted = !c.identity();
                auto       scratch  = std::make_shared<std::vector<T>>(permuted ? largest : 0);
                auto const spec     = [&] {
                    auto const [tile, mat] = c.letters();
                    return fmt::format("{} <- {}", tile, mat);
                }();
                auto const anchor = graph.anchor();
                use_custom_executor(sc, [anchor, idc, dsts = std::move(dsts), pfs = std::move(c_pfs), tile_dims = std::move(tile_dims),
                                         permuted, scratch, spec, order = c.order]() {
                    T const *source = static_cast<Dense const *>(anchor->graph().live_tensor_ptr(idc))->data();
                    for (size_t i = 0; i < dsts.size(); ++i) {
                        auto const &w    = dsts[i];
                        T          *tile = static_cast<Dense *>(anchor->graph().live_tensor_ptr(w.id))->data();
                        T const     pf   = is_zero(pfs[i]) ? T{0} : as<T>(pfs[i]);
                        if (permuted) {
                            // The slice into scratch in the matrix's axis order, then permuted into the tile.
                            T *s = scratch->data();
                            for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                                for (size_t k = 0; k < w.run; ++k) {
                                    s[tile_offset + k] = source[buffer_offset + k];
                                }
                            });
                            std::vector<size_t> matrix_dims(order.size());
                            for (size_t ax = 0; ax < order.size(); ++ax) {
                                matrix_dims[ax] = tile_dims[i][static_cast<size_t>(order[ax])];
                            }
                            einsums::detail::TensorImpl<T> const from(s, matrix_dims, false);
                            einsums::detail::TensorImpl<T>       into(tile, tile_dims[i], false);
                            tensor_permute::permute(spec, pf, &into, T{1}, from);
                        } else if (is_zero(pfs[i])) {
                            for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                                for (size_t k = 0; k < w.run; ++k) {
                                    tile[tile_offset + k] = source[buffer_offset + k];
                                }
                            });
                        } else {
                            for_each_run(w, [&](size_t buffer_offset, size_t tile_offset) {
                                for (size_t k = 0; k < w.run; ++k) {
                                    tile[tile_offset + k] = pf * tile[tile_offset + k] + source[buffer_offset + k];
                                }
                            });
                        }
                    }
                });
                out.push_back(std::move(sc));
                ++_stats.num_blocks_grouped;
            }
        });
        // The blocks left per tile, their pairs in the order the per-tile lowering emits them.
        std::vector<size_t> rest;
        for (size_t bi = 0; bi < pl.blocks.size(); ++bi) {
            if (!group[bi]) {
                rest.insert(rest.end(), pl.blocks[bi].pair_index.begin(), pl.blocks[bi].pair_index.end());
            }
        }
        std::ranges::sort(rest);
        for (size_t const i : rest) {
            out.push_back(emit_tile_einsum(pl, i));
        }
    };

    // Scales of a set of output tiles, fused or one per tile. Every leftover set --
    // a contraction's, a divide's -- goes through here too, since scaling a tile
    // the operation never reached is the same elementwise op at the same size.
    auto append_scales = [&](TiledView const &v, std::vector<std::vector<int>> const &coords, PrefactorScalar pf,
                             packed_gemm::ScalarType dt, size_t elem_size, std::vector<Node> &out) {
        if (coords.empty()) {
            return;
        }
        if (should_fuse(v, coords, elem_size, /*streams=*/is_zero(pf) ? 1 : 2, v.backed)) {
            std::vector<TensorId> tids;
            tids.reserve(coords.size());
            for (auto const &co : coords) {
                tids.push_back(v.tile_id(co));
            }
            out.push_back(emit_fused_scale(std::move(tids), pf, dt, fmt::format("tile_scale(x{})", coords.size())));
            ++_stats.num_fused;
            return;
        }
        for (auto const &co : coords) {
            out.push_back(emit_tile_scale(v.tile_id(co), pf, dt, fmt::format("tile_scale({})", fmt::join(co, ","))));
        }
    };

    // Whether a plan touches a backed tiled tensor, which is never densified or fused.
    auto any_backed = [](Plan const &pl) { return pl.src_a.backed || pl.src_b.backed || pl.dst.backed; };

    // ── Emit ─────────────────────────────────────────────────────────────────
    for (size_t p = 0; p < plans.size(); ++p) {
        if (!alive[p]) {
            continue;
        }
        Plan             &pl = plans[p];
        std::vector<Node> emitted;

        switch (pl.kind) {
        case Plan::Kind::Einsum: {
            // Three lowerings, priced by the shared CostModel: one node per tile pair; per block,
            // a gather, one GEMM and a scatter, block by block, wherever that is cheaper than the
            // block's pairs; or the whole contraction densified. Densifying does more arithmetic
            // than the blocks, and the blocks more than the pairs when a block has a hole, but each
            // pays fewer calls, so the comparison has to be in time; the class documentation
            // records why a gate on the flop RATIO cannot decide it.
            std::vector<bool> group(pl.blocks.size(), _densify == Densify::Blocks);
            double            by_blocks = 0.0;
            for (size_t bi = 0; bi < pl.blocks.size(); ++bi) {
                auto const &blk = pl.blocks[bi];
                if (_densify == Densify::Auto) {
                    group[bi] = blk.block_us < blk.tiles_us;
                }
                by_blocks += group[bi] ? blk.block_us : blk.tiles_us;
            }
            bool const has_blocks = !pl.blocks.empty() && std::ranges::any_of(group, std::identity{});
            bool const dense_ok   = !pl.a_coords.empty() && !any_backed(pl);
            bool       densify    = dense_ok && _densify == Densify::Always;
            bool       grouped    = has_blocks && _densify == Densify::Blocks;
            if (_densify == Densify::Auto) {
                double const best_other = has_blocks ? std::min(by_blocks, pl.est_tiled_us) : pl.est_tiled_us;
                densify                 = dense_ok && pl.est_dense_us < best_other;
                grouped                 = !densify && has_blocks && by_blocks < pl.est_tiled_us;
            }
            {
                BlockReport summary{.node = nodes[pl.index].label, .pairs = pl.a_coords.size(), .no_blocks = pl.no_blocks};
                for (size_t bi = 0; bi < pl.blocks.size(); ++bi) {
                    auto const &blk = pl.blocks[bi];
                    ++summary.blocks;
                    summary.complete += blk.complete ? 1 : 0;
                    summary.grouped += grouped && group[bi] ? 1 : 0;
                    summary.tiles_us += blk.tiles_us;
                    summary.blocks_us += blk.block_us;
                    summary.m.push_back(blk.m);
                    summary.n.push_back(blk.n);
                    summary.k.push_back(blk.k);
                }
                summary.dense_us = pl.est_dense_us;
                _block_reports.push_back(std::move(summary));
            }
            if (grouped) {
                emit_blocks(pl, group, emitted);
                report(2, fmt::format("grouped '{}': {} of {} block(s) as gather+einsum+scatter, the rest per tile (est {:.1f} us vs "
                                      "{:.1f} us per tile, {:.1f} us dense)",
                                      nodes[pl.index].label, std::ranges::count(group, true), pl.blocks.size(), by_blocks, pl.est_tiled_us,
                                      pl.est_dense_us));
                append_scales(pl.dst, pl.leftover, pl.leftover_pf, pl.dtype, pl.elem_size, emitted);
                break;
            }
            if (densify && emit_densified(pl, emitted)) {
                ++_stats.num_densified;
                report(2, fmt::format("densified '{}': {} tile contractions -> gather+einsum+scatter (est {:.1f} us vs {:.1f} us)",
                                      nodes[pl.index].label, pl.a_coords.size(), pl.est_dense_us, pl.est_tiled_us));
                append_scales(pl.dst, pl.leftover, pl.leftover_pf, pl.dtype, pl.elem_size, emitted);
                break;
            }
            emitted.reserve(pl.a_coords.size() + pl.leftover.size());
            for (size_t i = 0; i < pl.a_coords.size(); ++i) {
                emitted.push_back(emit_tile_einsum(pl, i));
            }
            append_scales(pl.dst, pl.leftover, pl.leftover_pf, pl.dtype, pl.elem_size, emitted);
            break;
        }
        case Plan::Kind::Scale:
            emitted.reserve(pl.coords.size());
            append_scales(pl.dst, pl.coords, pl.alpha, pl.dtype, pl.elem_size, emitted);
            break;
        case Plan::Kind::Axpy:
            emitted.reserve(pl.coords.size());
            if (should_fuse(pl.dst, pl.coords, pl.elem_size, /*streams=*/3, any_backed(pl))) {
                std::vector<TensorId> xs, ys;
                xs.reserve(pl.coords.size());
                ys.reserve(pl.coords.size());
                for (auto const &coord : pl.coords) {
                    xs.push_back(pl.src_a.tile_id(coord));
                    ys.push_back(pl.dst.tile_id(coord));
                }
                emitted.push_back(
                    emit_fused_axpy(std::move(xs), std::move(ys), pl.alpha, pl.dtype, fmt::format("tile_axpy(x{})", pl.coords.size())));
                ++_stats.num_fused;
                break;
            }
            for (auto const &coord : pl.coords) {
                // One dense `y_tile += alpha * x_tile`, recorded as a real
                // OpKind::Axpby with the destination among its inputs so the
                // liveness and hoisting passes read it as the accumulation it is.
                emitted.push_back(graph.make_axpby_node(pl.src_a.tile_id(coord), pl.dst.tile_id(coord), pl.alpha, PrefactorScalar{1.0},
                                                        fmt::format("tile_axpy({})", fmt::join(coord, ","))));
            }
            break;
        case Plan::Kind::Permute: {
            // Same time-based gate as the contraction: per-tile pays a dispatch
            // per tiny move, densified pays gather + one permute + scatter.
            bool const densify = !pl.a_coords.empty() && !any_backed(pl) &&
                                 (_densify == Densify::Always || (_densify == Densify::Auto && pl.est_dense_us < pl.est_tiled_us));
            if (densify && emit_densified_permute(pl, emitted)) {
                ++_stats.num_densified;
                report(2, fmt::format("densified '{}': {} tile permutes -> gather+permute+scatter (est {:.1f} us vs {:.1f} us)",
                                      nodes[pl.index].label, pl.a_coords.size(), pl.est_dense_us, pl.est_tiled_us));
                break;
            }
            emitted.reserve(pl.a_coords.size() + pl.leftover.size());
            for (size_t i = 0; i < pl.a_coords.size(); ++i) {
                emitted.push_back(emit_tile_permute(pl.src_a.tile_id(pl.a_coords[i]), pl.dst.tile_id(pl.c_coords[i]), pl.pspec, pl.alpha,
                                                    pl.beta, pl.dtype, fmt::format("tile_permute({})", fmt::join(pl.c_coords[i], ","))));
            }
            append_scales(pl.dst, pl.leftover, pl.leftover_pf, pl.dtype, pl.elem_size, emitted);
            break;
        }
        case Plan::Kind::ViewCopy: {
            // One node per tile. Copying into the parent writes only the view's slice of the tile, so
            // it reads the tile too: the destination, listed last.
            emitted.reserve(pl.coords.size());
            for (auto const &co : pl.coords) {
                TensorId const                                   s_id = pl.src_a.tile_id(co);
                TensorId const                                   d_id = pl.dst.tile_id(co);
                std::vector<std::pair<std::size_t, std::size_t>> slice;
                for (size_t ax = 0; ax < pl.view_ranges.size(); ++ax) {
                    auto const [first, last] = pl.view_ranges[ax][static_cast<size_t>(co[ax])];
                    slice.emplace_back(static_cast<std::size_t>(first), static_cast<std::size_t>(last));
                }
                Node n;
                n.id                  = graph.reserve_node_id();
                n.kind                = OpKind::Custom;
                n.label               = fmt::format("tile_view_copy{}({})", pl.into_parent ? "_out" : "_in", fmt::join(co, ","));
                n.inputs              = pl.into_parent ? std::vector<TensorId>{s_id, d_id} : std::vector<TensorId>{s_id};
                n.outputs             = {d_id};
                auto const anchor_ref = graph.anchor();
                detail::dispatch_scalar_type(pl.dtype, [&]<typename T>(T /*tag*/) {
                    using Dense = GeneralRuntimeTensor<T, std::allocator<T>>;
                    use_custom_executor(n, [anchor_ref, s_id, d_id, slice, into_parent = pl.into_parent]() {
                        auto const *source = static_cast<Dense const *>(anchor_ref->graph().live_tensor_ptr(s_id));
                        auto       *dest   = static_cast<Dense *>(anchor_ref->graph().live_tensor_ptr(d_id));
                        auto const  cut    = [&slice](std::size_t ax, std::size_t) { return slice[ax]; };
                        auto const  whole  = [](std::size_t, std::size_t n) { return std::pair<std::size_t, std::size_t>{0, n}; };
                        auto const  rank   = slice.size();
                        if (into_parent) {
                            detail::block_copy<false, T>(detail::block_of<T const>(source->impl(), rank, whole),
                                                         detail::block_of<T>(dest->impl(), rank, cut));
                        } else {
                            detail::block_copy<false, T>(detail::block_of<T const>(source->impl(), rank, cut),
                                                         detail::block_of<T>(dest->impl(), rank, whole));
                        }
                    });
                });
                emitted.push_back(std::move(n));
            }
            break;
        }
        case Plan::Kind::Dot: {
            std::vector<TensorId> as_, bs;
            as_.reserve(pl.a_coords.size());
            bs.reserve(pl.a_coords.size());
            for (auto const &co : pl.a_coords) {
                as_.push_back(pl.src_a.tile_id(co));
                bs.push_back(pl.src_b.tile_id(co));
            }
            emitted.push_back(emit_tiled_dot(std::move(as_), std::move(bs), pl.result_id, pl.conj, pl.dtype,
                                             fmt::format("tile_dot(x{})", pl.a_coords.size())));
            break;
        }
        case Plan::Kind::Reduction: {
            std::vector<TensorId> as_, bs;
            as_.reserve(pl.a_coords.size());
            bs.reserve(pl.b_coords.size());
            for (size_t i = 0; i < pl.a_coords.size(); ++i) {
                as_.push_back(pl.src_a.tile_id(pl.a_coords[i]));
                bs.push_back(pl.src_b.tile_id(pl.b_coords[i]));
            }
            emitted.push_back(emit_tiled_reduction(std::move(as_), std::move(bs), pl.result_id, pl.spec, pl.beta, pl.ab_pf, pl.dtype,
                                                   fmt::format("tile_reduction(x{})", pl.a_coords.size())));
            break;
        }
        case Plan::Kind::UnaryEinsum: {
            // Scale first, then add, as the runtime does; see the planning comment.
            if (pl.result_id == 0) {
                append_scales(pl.dst, pl.leftover, pl.beta, pl.dtype, pl.elem_size, emitted);
                for (auto const &co : pl.coords) {
                    (void)pl.dst.tile_id(co); // created and left as the runtime leaves it
                }
            } else if (!is_one(pl.beta)) {
                emitted.push_back(emit_scalar_scale(pl.result_id, pl.beta, pl.dtype, "tile_unary_einsum_scale"));
            }
            for (size_t i = 0; i < pl.a_coords.size(); ++i) {
                TensorId const c = pl.result_id != 0 ? pl.result_id : pl.dst.tile_id(pl.c_coords[i]);
                emitted.push_back(graph.make_node(OpKind::UnaryEinsum, pl.dtype, OpData{pl.unary}, {pl.src_a.tile_id(pl.a_coords[i])}, {c},
                                                  fmt::format("tile_unary_einsum({})", fmt::join(pl.a_coords[i], ","))));
            }
            break;
        }
        case Plan::Kind::Producer:
            emitted.reserve(pl.coords.size() + pl.leftover.size());
            for (std::size_t i = 0; i < pl.coords.size(); ++i) {
                emitted.push_back(graph.make_node(OpKind::Custom, pl.dtype, pl.tile_descriptors[i], pl.dense_inputs,
                                                  {pl.dst.tile_id(pl.coords[i])},
                                                  fmt::format("{}({})", nodes[pl.index].label, fmt::join(pl.coords[i], ","))));
            }
            append_scales(pl.dst, pl.leftover, pl.leftover_pf, pl.dtype, pl.elem_size, emitted);
            break;
        case Plan::Kind::Divide:
            emitted.reserve(pl.coords.size() + pl.leftover.size());
            if (should_fuse(pl.dst, pl.coords, pl.elem_size, /*streams=*/is_zero(pl.beta) ? 3 : 4, any_backed(pl))) {
                std::vector<TensorId> as_, bs, cs;
                as_.reserve(pl.coords.size());
                bs.reserve(pl.coords.size());
                cs.reserve(pl.coords.size());
                for (auto const &coord : pl.coords) {
                    as_.push_back(pl.src_a.tile_id(coord));
                    bs.push_back(pl.src_b.tile_id(coord));
                    cs.push_back(pl.dst.tile_id(coord));
                }
                emitted.push_back(emit_fused_divide(std::move(as_), std::move(bs), std::move(cs), pl.alpha, pl.beta, pl.dtype,
                                                    fmt::format("tile_divide(x{})", pl.coords.size())));
                ++_stats.num_fused;
            } else {
                for (auto const &coord : pl.coords) {
                    emitted.push_back(emit_tile_divide(pl.src_a.tile_id(coord), pl.src_b.tile_id(coord), pl.dst.tile_id(coord), pl.alpha,
                                                       pl.beta, pl.dtype, fmt::format("tile_divide({})", fmt::join(coord, ","))));
                }
            }
            append_scales(pl.dst, pl.leftover, pl.leftover_pf, pl.dtype, pl.elem_size, emitted);
            break;
        }

        // Anything this group writes invalidates every gathered copy covering it.
        // Done after the whole group so a contraction that reads a tensor it also
        // writes still gathers the pre-write contents, exactly as it did before.
        for (auto const &nd : emitted) {
            for (TensorId const written : nd.outputs) {
                std::erase_if(gathered, [written](GatheredBuffer const &g) { return g.source_set.contains(written); });
            }
        }

        _stats.num_tile_nodes += emitted.size();
        ++_stats.num_expanded;
        remove[pl.index] = true;
        inserts.emplace_back(pl.index, std::move(emitted));
        modified = true;
    }

    if (!modified) {
        return false;
    }

    // The expanded node's own slot IS erased, so its replacements land exactly
    // where it used to be. @see Graph::replace_nodes for the position bookkeeping.
    graph.replace_nodes(remove, std::move(inserts));
    graph.topological_sort();

    // A parent's handle records whether its tiles were held when it was registered, and minting
    // allocates every tile of an unbacked tensor. A parent whose tiles are now all held is held: left
    // Deferred, Materialization would give it a materialize() that allocates nothing, and the replay
    // would count it at the parent's dense extent, which a tensor of symmetry blocks never holds.
    std::set<TensorId> parents;
    for (auto const &entry : tile_ids) {
        parents.insert(entry.first.first);
    }
    for (TensorId const owner : parents) {
        TensorHandle const &handle = graph.tensor(owner);
        if (handle.alloc_state == AllocState::Deferred && handle.ops != nullptr && handle.ops->is_materialized != nullptr &&
            handle.ops->is_materialized(handle.live_ptr())) {
            graph.mark_materialized(owner);
        }
    }

    EINSUMS_LOG_INFO("TiledExpansion: expanded {} tiled einsum(s) into {} per-tile nodes ({} declined)", _stats.num_expanded,
                     _stats.num_tile_nodes, _stats.num_declined);
    report(1, fmt::format("expanded {} tiled op(s) into {} node(s) ({} densified, {} elementwise group(s) fused, {} gather(s) reused), "
                          "declined {}",
                          _stats.num_expanded, _stats.num_tile_nodes, _stats.num_densified, _stats.num_fused, _stats.num_gathers_reused,
                          _stats.num_declined));
    return true;
}

EINSUMS_NAMESPACE_END(compute_graph::passes)
