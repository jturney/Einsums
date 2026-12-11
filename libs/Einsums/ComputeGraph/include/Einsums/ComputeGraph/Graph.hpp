//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/CXX23/Expected.hpp>
#include <Einsums/Comm/Collectives.hpp>
#include <Einsums/Comm/DistributionDescriptor.hpp>
#include <Einsums/ComputeGraph/Approximation.hpp>
#include <Einsums/ComputeGraph/BoundExpr.hpp>
#include <Einsums/ComputeGraph/Decision.hpp>
#include <Einsums/ComputeGraph/Detail/BindingSession.hpp>
#include <Einsums/ComputeGraph/Detail/CommonTensorTypes.hpp>
#include <Einsums/ComputeGraph/Detail/MaintainedViews.hpp>
#include <Einsums/ComputeGraph/Detail/NodeList.hpp>
#include <Einsums/ComputeGraph/Detail/OptimizationRecord.hpp>
#include <Einsums/ComputeGraph/Detail/ParamStore.hpp>
#include <Einsums/ComputeGraph/Detail/RunContext.hpp>
#include <Einsums/ComputeGraph/Detail/SpaceTable.hpp>
#include <Einsums/ComputeGraph/Detail/StandIns.hpp>
#include <Einsums/ComputeGraph/Detail/ThreadPlan.hpp>
#include <Einsums/ComputeGraph/DeviceShadowMap.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/Error.hpp>
#include <Einsums/ComputeGraph/Executor.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/GateFlags.hpp>
#include <Einsums/ComputeGraph/InterfaceManifest.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Observer.hpp>
#include <Einsums/ComputeGraph/RunMetrics.hpp>
#include <Einsums/ComputeGraph/TensorHandle.hpp>
#include <Einsums/ComputeGraph/TensorRank.hpp>
#include <Einsums/ComputeGraph/TensorSlot.hpp>
#include <Einsums/ComputeGraph/UsageAnalysis.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/Python/Annotations.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <fmt/format.h>

#include <array>
#include <atomic>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/**
 * @brief One dimension of a declared tensor, given as an index space rather than a number.
 *
 * Converts implicitly from @ref SpaceId so a shape reads as what its axes MEAN
 * (``{occ, virt}``). An axis that is genuinely a fixed size is spelled @ref fixed
 * (``{occ, fixed(3)}``).
 *
 * There is deliberately NO implicit conversion from an integer. A braced list of plain
 * numbers must keep selecting the dims-based overload unambiguously, and an all-literal
 * shape means the caller opted out of spaces entirely - @ref fixed is how they say that
 * about one axis while still naming spaces for the others.
 *
 * @see fixed
 * @versionadded{2.0.0}
 */
struct APIARY_EXPOSE APIARY_MODULE("graph") SpaceDim {
    /// The space this axis ranges over, or an invalid id when the axis is a literal.
    APIARY_EXPOSE APIARY_READONLY SpaceId space{};

    /// The extent, when @ref space is invalid. Meaningless otherwise.
    APIARY_EXPOSE APIARY_READONLY std::size_t extent{0};

    /// @brief An axis over @p s, sized from what the graph has learned about it.
    /// @param[in] s The index space.
    // NOLINTNEXTLINE(google-explicit-constructor)
    APIARY_EXPOSE constexpr SpaceDim(SpaceId s) noexcept : space{s} {}

    /// @brief An axis of fixed size, with no space attached. Prefer @ref fixed.
    /// @param[in] n The extent.
    /// @param[in] tag Disambiguates from the space-taking constructor.
    constexpr SpaceDim(std::size_t n, std::nullptr_t tag) noexcept : extent{n} { (void)tag; }
};

/**
 * @brief One axis of a declared TILED tensor: what it means, and how it is cut up.
 *
 * A tiled axis is described by a PARTITION, not an extent: an index space fixes the total
 * (``occ`` is 4) but ``{2,2}``, ``{1,3}`` and ``{4}`` all tile it. So the two halves are
 * supplied separately, and either may come from the space:
 *
 * @code
 * {occ, virt}                        // both axes take their space's canonical tiling
 * {{occ, {2, 2}}, {virt, {4, 4}}}    // this tensor tiles differently from the default
 * {occ, tiles({4, 4})}               // second axis is a partition with no chemical meaning
 * @endcode
 *
 * Converts implicitly from @ref SpaceId so the first form needs no ceremony. There is no
 * conversion from a bare tile list, so a plain ``{{2,2},{4,4}}`` keeps selecting the
 * tile-sizes overload unambiguously; @ref tiles is how a space-less axis joins a shape that
 * names spaces elsewhere.
 *
 * @see tiles
 * @see Graph::pin_space_tiling
 * @versionadded{2.0.0}
 */
struct APIARY_EXPOSE APIARY_MODULE("graph") SpaceTiling {
    /// The space this axis ranges over, or an invalid id when the axis names none.
    APIARY_EXPOSE APIARY_READONLY SpaceId space{};

    /// How the axis is cut up. Empty means "whatever @ref space is canonically tiled as".
    APIARY_EXPOSE APIARY_READONLY std::vector<int> tile_sizes;

    /// @brief An axis over @p s, tiled the way @p s is canonically tiled.
    /// @param[in] s The index space.
    // NOLINTNEXTLINE(google-explicit-constructor)
    APIARY_EXPOSE SpaceTiling(SpaceId s) : space{s} {}

    /// @brief An axis over @p s with a tiling of its own.
    /// @param[in] s The index space.
    /// @param[in] sizes The tile sizes, which must sum to what @p s measures.
    APIARY_EXPOSE SpaceTiling(SpaceId s, std::vector<int> sizes) : space{s}, tile_sizes{std::move(sizes)} {}
};

/**
 * @brief A tiled axis with a partition and no space.
 * @param[in] sizes The tile sizes.
 * @return The axis.
 *
 * The tiled counterpart of @ref fixed: an axis that is cut up but means nothing chemically,
 * so it gets no space and no dim symbol and a bind may not move it.
 * @versionadded{2.0.0}
 */
[[nodiscard]] APIARY_EXPOSE APIARY_MODULE("graph") EINSUMS_EXPORT SpaceTiling tiles(std::vector<int> sizes);

/**
 * @brief An axis whose size is a number and whose meaning is nothing.
 * @param[in] extent The size.
 * @return The dimension.
 *
 * A DIIS history depth or a fixed block count is a real thing to want in a shape that
 * otherwise names spaces, and it must NOT pick up a dim symbol: a literal axis is one a
 * bind may not move, which is exactly what "fixed" says.
 * @versionadded{2.0.0}
 */
[[nodiscard]] APIARY_EXPOSE APIARY_MODULE("graph") constexpr SpaceDim fixed(std::size_t extent) noexcept {
    return SpaceDim{extent, nullptr};
}

class PassManager; // Forward declaration
class NodeRunner;
class PlacementPolicy;
namespace alias_geometry {
class StructuralAliasResolver;
}

namespace graph_ir {
struct LoaderAccess;
} // namespace graph_ir
namespace detail {
struct PipelineAccess;
struct RunnerAccess;
} // namespace detail
class OptimizerPass;
enum class OptLevel : std::uint8_t; // Optimizer.hpp

/**
 * @brief Run @p pass on @p graph and, when the pass opts into sub-graph recursion, on every
 *        descendant loop body and branch.
 *
 * The one recursion driver: PassManager and Graph::apply both go through it, so a pass reaches
 * the same graphs however it is applied.
 *
 * @return Whether any invocation modified its graph.
 */
EINSUMS_EXPORT bool run_pass_tree(OptimizerPass &pass, Graph &graph);

/**
 * @brief When ``einsums:pass:verify`` is set, fail if @p graph breaks a structural invariant,
 *        naming @p pass_name as the pass that left it that way. A no-op otherwise.
 *
 * @throws std::logic_error listing every problem @ref Graph::verify found.
 */
EINSUMS_EXPORT void verify_after_pass(Graph const &graph, std::string_view pass_name);

/**
 * @brief Run @p pass, which the caller owns, over @p graph through a PassManager.
 *
 * The one way a single pass is applied, so it gets exactly what a pipeline gives each pass: view
 * storage linked across the tree, settled and unique node ids, verification, and the checks that
 * a read-only phase did not rewrite and that a changed node set was declared. Graph::apply<PassType>
 * is built on it.
 *
 * @return Whether the pass changed the graph.
 */
EINSUMS_EXPORT bool apply_single_pass(OptimizerPass &pass, Graph &graph);
struct ParsedEinsumSpec;

/**
 * @brief Per-node timing entry.
 */
struct APIARY_EXPOSE APIARY_MODULE("graph") NodeTiming {
    APIARY_EXPOSE APIARY_READONLY NodeId id;                    ///< The node.
    APIARY_EXPOSE APIARY_READONLY std::string label;            ///< Its label.
    APIARY_EXPOSE APIARY_READONLY OpKind      kind;             ///< Its kind.
    APIARY_EXPOSE APIARY_READONLY double      duration_ms{0.0}; ///< Wall-clock time in milliseconds
    APIARY_EXPOSE APIARY_READONLY unsigned    width{0};         ///< Width it ran at; 0 if unplaced. @see NodeTimingSample::width
};

/**
 * @brief One raw timing sample, as a replay records it.
 *
 * Deliberately label-free: a replay writes one of these per node, and the
 * label is recoverable from the node id, so copying a label string per
 * node per replay was pure waste in an SCF/CC loop that replays the same
 * graph hundreds of times. @ref Graph::timing_report attaches the labels once,
 * only if anyone asks for the report.
 */
struct NodeTimingSample {
    NodeId id;
    OpKind kind;
    double duration_ms{0.0}; ///< Wall-clock time in milliseconds

    /// Thread width the node ACTUALLY ran at, or 0 when the executor did
    /// not place it at a chosen width.
    ///
    /// A duration is only meaningful beside the width that produced it.
    /// ThreadPlanning consumes a measurement as the node's SERIAL time, so
    /// without this a node the previous plan widened reports t(w) as t(1),
    /// looks cheaper than it is by its own speedup, drops under the fork
    /// floor and gets narrowed - the planner punishing exactly the nodes
    /// its last plan widened, and the harder the wider they ran.
    ///
    /// Recorded rather than read back off the node because the node's
    /// thread_width says what was PLANNED, not what happened: a stale plan
    /// reaches the dataflow executor with widths_active false and every
    /// node runs unwrapped with its thread_width still set. Inferring from
    /// the node would then correct a measurement that needed no correcting.
    unsigned width{0};
};

class Graph;

/**
 * @brief How far an inferred symmetry reaches: the graph's annotation only, or the tensor too.
 *
 * @see Graph::infer_symmetry
 */
enum class SymmetryReach : std::uint8_t {
    /// Annotate the graph's handle only. For a symmetry a pass found by looking at a tensor's
    /// data: what holds of today's values is no declaration to write back onto someone's tensor.
    GraphOnly,
    /// Annotate the handle and give the tensor itself the descriptor (its ``set_symmetry``), so
    /// the rank-2 BLAS dispatch sees it on the next replay. Only for a graph-owned intermediate.
    Tensor,
};

/**
 * @brief A name for a graph that stays correct when the graph is moved.
 *
 * An executor a pass bakes into a node often looks its tensors up by id when it runs, and so
 * needs the graph those ids belong to. The graph's address is the wrong name for that: a
 * @ref Graph can be moved, and an executor holding the old address then reads the moved-from
 * object. The anchor lives on the heap, the graph points it at itself again on every move, and
 * detaches it when the graph is destroyed or assigned over, so an executor holding one reaches
 * the graph that owns it now, or fails with an exception rather than a dangling read.
 *
 * @see Graph::anchor
 */
class EINSUMS_EXPORT GraphAnchor {
  public:
    /**
     * @brief The graph this anchor names.
     * @return The graph, wherever it has been moved to.
     * @throws std::logic_error If the graph has been destroyed or assigned over.
     */
    [[nodiscard]] Graph &graph() const;

  private:
    friend class Graph;
    Graph *_graph{nullptr};
};

/// Copies between host and device memory; see @ref Graph::device_transfers.
struct DeviceTransferCounts {
    std::size_t uploads{0};        ///< Host-to-device copies.
    std::size_t upload_bytes{0};   ///< Bytes they moved.
    std::size_t downloads{0};      ///< Device-to-host copies.
    std::size_t download_bytes{0}; ///< Bytes they moved.
};

namespace detail {
struct ArenaBlock;
struct GraphBackdoor;

/// One node's timing in the replay running now: its wall-clock time and the width it ran at.
///
/// Padded to its own cache line, because a concurrent executor's workers each write the slot of
/// the node they finished, and eight unpadded slots on one line had every write invalidate the
/// line under seven other nodes.
struct alignas(64) NodeRunSlot {
    double   ms{-1.0}; ///< Milliseconds; negative when the node did not run.
    unsigned width{0}; ///< See NodeTimingSample::width.
    /// Whether a device kernel ran the node: it was dispatched to the device and the device took
    /// it. False for a node that ran on the host, including one dispatched to the device whose
    /// dispatch was declined.
    bool on_device{false};
};

/// The copies between host and device memory one replay made, counted as they happen from whichever
/// thread makes them. Copyable and movable like the rest of the replay state: a copy takes the
/// values it reads.
struct TransferTally {
    std::atomic<std::size_t> uploads{0};
    std::atomic<std::size_t> upload_bytes{0};
    std::atomic<std::size_t> downloads{0};
    std::atomic<std::size_t> download_bytes{0};

    TransferTally() = default;
    TransferTally(TransferTally const &other) noexcept { *this = other; }
    TransferTally &operator=(TransferTally const &other) noexcept {
        uploads.store(other.uploads.load());
        upload_bytes.store(other.upload_bytes.load());
        downloads.store(other.downloads.load());
        download_bytes.store(other.download_bytes.load());
        return *this;
    }
    ~TransferTally() = default;

    void reset() noexcept {
        uploads.store(0);
        upload_bytes.store(0);
        downloads.store(0);
        download_bytes.store(0);
    }
};

/// A recursive mutex that stays with its object. Moving the object hands the destination a
/// fresh, unlocked mutex and leaves the source its own: the lock guards one object's contents,
/// and a mutex another thread may hold must never travel.
class ContentMutex {
  public:
    ContentMutex() = default;
    ContentMutex(ContentMutex &&) noexcept {}
    ContentMutex &operator=(ContentMutex &&) noexcept { return *this; }
    ContentMutex(ContentMutex const &)            = delete;
    ContentMutex &operator=(ContentMutex const &) = delete;
    ~ContentMutex()                               = default;

    void lock() { _mutex.lock(); }
    void unlock() { _mutex.unlock(); }
    bool try_lock() { return _mutex.try_lock(); }

  private:
    std::recursive_mutex _mutex;
};

/// Cleanup callbacks, each run exactly once, newest first. A move leaves the source empty, and
/// assigning over a stack runs what it held first, so no callback is dropped or run twice.
class CleanupStack {
  public:
    CleanupStack() = default;
    CleanupStack(CleanupStack &&other) noexcept : _callbacks(std::exchange(other._callbacks, {})) {}
    CleanupStack &operator=(CleanupStack &&other) noexcept {
        if (this != &other) {
            run();
            _callbacks = std::exchange(other._callbacks, {});
        }
        return *this;
    }
    CleanupStack(CleanupStack const &)            = delete;
    CleanupStack &operator=(CleanupStack const &) = delete;
    ~CleanupStack() { run(); }

    void push(std::function<void()> callback) { _callbacks.push_back(std::move(callback)); }

    /// Run every callback, newest first, and forget them.
    void run() noexcept {
        while (!_callbacks.empty()) {
            auto callback = std::move(_callbacks.back());
            _callbacks.pop_back();
            if (callback) {
                callback();
            }
        }
    }

  private:
    std::vector<std::function<void()>> _callbacks;
};

/**
 * @brief Everything a graph's replays record or cache between them.
 *
 * The profiler payloads, the per-node timings and their labelled report, the run context a
 * graph shares with its bodies, the run metrics of the last outermost replay and the memos
 * behind them, the device shadows, the arena, and the executor a plain execute() uses.
 *
 * The metrics walk the graph tree, so the functions that compute them take the graph as an
 * argument rather than holding it, and take @c tree_stamp (Graph::tensor_tree_stamp) as a value:
 * the memos are keyed on it. @ref NodeRunner is a friend, for the per-node slots, the profiler
 * payloads and the device shadows it reads and writes while a replay runs.
 */
class EINSUMS_EXPORT ReplayState {
  public:
    ReplayState()                                   = default;
    ReplayState(ReplayState &&) noexcept            = default;
    ReplayState &operator=(ReplayState &&) noexcept = default;
    ReplayState(ReplayState const &)                = delete;
    ReplayState &operator=(ReplayState const &)     = delete;
    ~ReplayState()                                  = default;

    /// Pre-interned profiler payloads for one node: the zone name plus every
    /// annotation whose value is invariant across replays. Built once per
    /// graph mutation instead of fmt::format-ing per node per execute() -
    /// for an SCF/CC loop that replays the graph hundreds of times, the
    /// formatting dominated the serial replay overhead.
    ///
    /// The ids are string-table ids, not strings: interning a key and a value
    /// per annotation per node per replay took the table's lock several times
    /// per node, which is what made a profiled replay several times the cost
    /// of an unprofiled one. Ids are stable for the life of the process (the
    /// table only grows), so caching them here is safe across enable/disable.
    struct NodeProfileStrings {
        NodeId                                     node_id{0}; ///< owner, checked against the node at replay
        uint32_t                                   zone_id{0}; ///< interned "graph:<name>/<label>"
        std::vector<std::pair<uint32_t, uint32_t>> texts;      ///< invariant string annotations (key id, value id)
        std::vector<std::pair<uint32_t, int64_t>>  numbers;    ///< invariant integer annotations
        std::vector<std::pair<uint32_t, double>>   reals;      ///< invariant floating-point annotations
    };

    // ── Profiler payloads ─────────────────────────────────────────────────

    /// Whether the payloads describe a node list of @p nodes nodes as it now is.
    [[nodiscard]] bool profile_strings_current(std::size_t nodes) const noexcept {
        return _profile_strings_valid && _profile_strings.size() == nodes;
    }

    /// Start rebuilding the payloads: one empty entry per node, and the graph's own zone.
    [[nodiscard]] std::vector<NodeProfileStrings> &rebuild_profile_strings(std::uint32_t exec_zone, std::size_t nodes);

    /// The rebuild is complete.
    void profile_strings_built() noexcept { _profile_strings_valid = true; }

    /// The node list or its annotated metadata changed.
    void invalidate_profile_strings() noexcept { _profile_strings_valid = false; }

    /// The interned zone of the graph's whole replay.
    [[nodiscard]] std::uint32_t exec_zone_id() const noexcept { return _exec_zone_id; }

    // ── Whether a replay has run since the graph last changed ─────────────

    [[nodiscard]] bool executed() const noexcept { return _executed; }
    void               mark_executed() noexcept { _executed = true; }
    void               mark_unexecuted() noexcept { _executed = false; }

    // ── Timings ───────────────────────────────────────────────────────────

    [[nodiscard]] std::vector<NodeTimingSample> const &timing_samples() const noexcept { return _timing_samples; }

    /// Append a run's samples to this replay's.
    void record_timings(std::vector<NodeTimingSample> &&samples);

    /// Forget the samples and the report, as a replay starts.
    void clear_timings() noexcept;

    /// The samples changed, so the labelled report must be rebuilt.
    void invalidate_timing_report() noexcept { _timing_report_valid = false; }

    /// The samples, labelled from @p nodes.
    [[nodiscard]] std::vector<NodeTiming> const &timing_report(std::span<Node const> nodes) const;

    // ── What a replay runs with ───────────────────────────────────────────

    [[nodiscard]] std::shared_ptr<RunContext> const &run_context() const noexcept { return _run_context; }

    /// Join the run context of the graph that holds this one.
    void share_run_context(std::shared_ptr<RunContext> context) noexcept { _run_context = std::move(context); }

    [[nodiscard]] std::shared_ptr<ArenaBlock> const &arena() const noexcept { return _arena; }
    void                                             set_arena(std::shared_ptr<ArenaBlock> arena) noexcept { _arena = std::move(arena); }

    [[nodiscard]] std::shared_ptr<Executor> const &executor() const noexcept { return _executor; }
    void set_executor(std::shared_ptr<Executor> executor) noexcept { _executor = std::move(executor); }

    /// Whether a device kernel ran the node at @p index in the last replay.
    [[nodiscard]] bool ran_on_device(std::size_t index) const noexcept { return index < _run_slots.size() && _run_slots[index].on_device; }

    /// The host-device copies the replay running now, or the last one, has made.
    [[nodiscard]] DeviceTransferCounts device_transfers() const noexcept {
        return {.uploads        = _transfers.uploads.load(),
                .upload_bytes   = _transfers.upload_bytes.load(),
                .downloads      = _transfers.downloads.load(),
                .download_bytes = _transfers.download_bytes.load()};
    }

    /// The placement policy installed on this graph, or nullptr when it has none.
    [[nodiscard]] std::shared_ptr<PlacementPolicy const> const &placement_policy() const noexcept { return _placement; }
    void set_placement_policy(std::shared_ptr<PlacementPolicy const> policy) noexcept { _placement = std::move(policy); }

    // ── Run metrics ───────────────────────────────────────────────────────

    /// What the outermost replay of @p graph starts from: the managed tensors held now, and
    /// every backing's counts.
    void begin_run_metrics(Graph const &graph, std::uint64_t tree_stamp);

    /// Hand this replay's node times to the run context; @p self is null for the outermost
    /// graph, whose samples are its own.
    void contribute_run_samples(Graph const *self);

    /// Record the outermost replay of @p graph, which took @p wall_ms, and say once if it held
    /// more than its memory budget (@ref memory_budget).
    void end_run_metrics(Graph const &graph, double wall_ms, std::uint64_t tree_stamp);

    /// Record the budget the last pass pipeline planned against, empty when it named none.
    /// A new budget is a new plan, which the over-budget warning reports afresh.
    void set_planned_budget(std::optional<std::size_t> bytes) {
        if (bytes != _planned_budget) {
            _warned_over_budget = false;
        }
        _planned_budget = bytes;
    }

    /// The budget the last pass pipeline planned against, empty when it named none.
    [[nodiscard]] std::optional<std::size_t> planned_budget() const noexcept { return _planned_budget; }

    /// The budget a replay is held to: the planned one, --einsums:max-memory without one.
    [[nodiscard]] std::size_t memory_budget() const;

    /// The bytes @p graph's tree holds outside the tensors its lifecycle nodes manage.
    [[nodiscard]] std::uint64_t resident_bytes(Graph const &graph, std::uint64_t tree_stamp) const;

    /// The last outermost replay of @p graph, labelled.
    [[nodiscard]] RunMetrics const &last_run(Graph const &graph) const;

  private:
    friend class compute_graph::NodeRunner;

    /// Parallel to the node list (position i describes node i), which is what lets
    /// the replay loop index straight in instead of hashing a NodeId per node.
    /// @c node_id is checked against the node anyway, so an UNdeclared
    /// mutation degrades to a bare label rather than mislabelling a zone.
    /// Only built when something is recording; a run with the profiler off
    /// never formats or interns any of it.
    std::vector<NodeProfileStrings> _profile_strings;
    bool                            _profile_strings_valid{false};
    uint32_t                        _exec_zone_id{0};

    bool _executed{false}; ///< True after a successful execute since the graph last changed.

    /// What resident_bytes() last returned, and the tree stamp it was computed at.
    mutable std::uint64_t _resident_bytes_memo{0};
    mutable std::uint64_t _resident_bytes_stamp{0};
    mutable bool          _resident_bytes_valid{false};

    /// Every backed tensor of the tree once, for begin_run_metrics(), and the tree stamp it
    /// was collected at.
    struct BackedTensor {
        std::string                          tensor;
        std::shared_ptr<TensorBacking const> backing;
    };
    std::vector<BackedTensor> _tree_backings;
    std::uint64_t             _tree_backings_stamp{0};
    bool                      _tree_backings_valid{false};

    /// Device shadow allocations for GPU execution.
    /// Persists across execute() calls so shadows can be reused.
    DeviceShadowMap _device_shadows;

    /// One slot per node for the replay running now, written by whichever thread runs the node
    /// and turned into @ref _timing_samples when the replay ends. Kept between replays so that a
    /// replay of an unchanged graph allocates none.
    std::vector<NodeRunSlot> _run_slots;

    /// The host-device copies this replay has made; see @ref TransferTally.
    TransferTally _transfers;

    /// Per-node timing from last execute() call, as recorded (no labels).
    std::vector<NodeTimingSample> _timing_samples;

    /// Labelled view of _timing_samples, materialized on demand by
    /// timing_report(). Mutable so the const accessor can fill it.
    mutable std::vector<NodeTiming> _timing_report;
    mutable bool                    _timing_report_valid{true};

    /// What this graph and every body under it share while a replay runs. A body takes its
    /// parent's when attached.
    std::shared_ptr<RunContext> _run_context{std::make_shared<RunContext>()};

    /// The block MemoryPlanning placed this graph's planned intermediates in; null without a plan.
    std::shared_ptr<ArenaBlock> _arena;

    /// A backing's counts when the outermost replay started, to report the replay's share.
    struct ReplayBacking {
        std::string                          tensor;
        std::shared_ptr<TensorBacking const> backing;
        std::uint64_t                        bytes_read{0};
        std::uint64_t                        bytes_written{0};
        std::uint64_t                        reads{0};
        std::uint64_t                        writes{0};
        std::uint64_t                        publishes{0};
    };
    std::vector<ReplayBacking> _replay_backings;

    /// The last outermost replay, as recorded; last_run assembles it on demand. A sample
    /// whose graph is null is this graph's own, so a moved graph still finds it.
    std::vector<RunSample>  _last_samples;
    std::vector<BackingRun> _last_backings;
    double                  _last_wall_ms{0.0};
    std::uint64_t           _last_peak_bytes{0};
    std::uint64_t           _last_resident_bytes{0};
    std::uint64_t           _last_arena_bytes{0};
    /// Whether a replay's peak has been reported over its budget; once per graph and plan.
    bool                       _warned_over_budget{false};
    std::optional<std::size_t> _planned_budget;
    std::uint64_t              _last_budget_bytes{0};
    mutable RunMetrics         _last_run;
    mutable bool               _last_run_valid{true};

    /// Executor plain execute() delegates to; nullptr means the built-in sequential path.
    /// Loop bodies replay through this.
    std::shared_ptr<Executor> _executor;

    /// Policy installed by the caller; nullptr defers to the enclosing replay's, then the option.
    std::shared_ptr<PlacementPolicy const> _placement;
};

/**
 * @brief Every tensor a graph knows: the handles and their ids, the by-address index, the
 *        tensors and cleanups the graph owns, the slots and their redirects, and the alias
 *        declarations and link state.
 *
 * The registry keeps its own invariants: ids start at 1 and only grow, the address index names
 * the tensor that lives at an address now, redirects always name a terminal id. The algorithms
 * that relate tensors through the node list (alias linking, the hazard scan, rebinding) stay on
 * @ref Graph and edit the table through @ref handles, since they also say what their change
 * invalidates.
 *
 * @ref NodeRunner reaches one member, @ref mark_host_resident, through the graph's runner
 * access.
 */
class EINSUMS_EXPORT TensorRegistry {
  public:
    using HandleMap   = std::unordered_map<TensorId, TensorHandle>;
    using SlotMap     = std::unordered_map<TensorId, std::unique_ptr<TensorSlot>>;
    using RedirectMap = std::unordered_map<TensorId, TensorId>;

    // ── Handles ───────────────────────────────────────────────────────────

    [[nodiscard]] HandleMap const &handles() const noexcept { return _tensors; }
    [[nodiscard]] HandleMap       &handles() noexcept { return _tensors; }

    [[nodiscard]] TensorHandle const *find(TensorId id) const noexcept;
    [[nodiscard]] TensorHandle       *find(TensorId id) noexcept;

    /// The id the next registration gets.
    [[nodiscard]] TensorId next_id() const noexcept { return _next_tensor_id; }

    /// Give @p handle the next id, store it, and index the addresses it can be found by.
    /// @return The stored handle.
    TensorHandle const &insert(TensorHandle handle);

    /// The id filed under @p ptr, or 0. A raw lookup: whether the entry is still live is the
    /// caller's question.
    [[nodiscard]] TensorId indexed(void const *ptr) const noexcept;

    /// File @p id under @p ptr, replacing whatever was filed there.
    void index(void const *ptr, TensorId id);

    /// Drop the entry under @p ptr, but only while it still names @p id: a later registration
    /// at a reused address is the one that must survive.
    void unindex(TensorId id, void const *ptr);

    /// Record that a GPU-placed node which fell back to the CPU left @p id current on the host.
    ///
    /// For the replay alone: it runs on whichever worker ran the node, so it moves no counter.
    /// Each node writes only its own outputs, so no two calls in one replay share a handle.
    void mark_host_resident(TensorId id) noexcept;

    // ── Change counters ───────────────────────────────────────────────────

    /// Moved by an edit to an already registered handle that no other counter records: a
    /// backing attached, a bare scalar bound.
    [[nodiscard]] std::uint64_t handle_version() const noexcept { return _handle_version; }
    void                        bump_handle_version() noexcept { ++_handle_version; }

    [[nodiscard]] bool aliases_linked() const noexcept { return _aliases_linked; }
    void               set_aliases_linked(bool linked) noexcept { _aliases_linked = linked; }

    [[nodiscard]] bool slots_validated() const noexcept { return _slots_validated; }
    void               set_slots_validated(bool validated) noexcept { _slots_validated = validated; }

    // ── Declared aliases and ownership scopes ─────────────────────────────

    [[nodiscard]] RedirectMap const &declared_aliases() const noexcept { return _declared_aliases; }
    [[nodiscard]] RedirectMap       &declared_aliases() noexcept { return _declared_aliases; }

    [[nodiscard]] std::vector<TensorScopeMapPtr> const &scope_maps() const noexcept { return _scope_maps; }

    /// Add @p map unless it is already held.
    /// @return Whether it was added.
    bool add_scope_map(TensorScopeMapPtr map);

    // ── What the graph owns ───────────────────────────────────────────────

    [[nodiscard]] bool owns(void const *ptr) const noexcept { return _owned_tensor_ptrs.contains(ptr); }

    /// Take ownership of @p ptr, destroyed by @p deleter with the graph.
    void own(void *ptr, void (*deleter)(void *));

    /// Give back the tensor @ref own took last, @p ptr.
    void disown_last(void const *ptr);

    void add_cleanup(std::function<void()> cleanup) { _adopted_cleanups.push(std::move(cleanup)); }
    void run_cleanups() noexcept { _adopted_cleanups.run(); }

    // ── Slots ─────────────────────────────────────────────────────────────

    [[nodiscard]] SlotMap const &slots() const noexcept { return _slot_map; }
    [[nodiscard]] SlotMap       &slots() noexcept { return _slot_map; }

    [[nodiscard]] TensorSlot *find_slot(TensorId id) noexcept;

    [[nodiscard]] RedirectMap const &redirects() const noexcept { return _slot_redirects; }
    [[nodiscard]] RedirectMap       &redirects() noexcept { return _slot_redirects; }

    // ── Per-replay bookkeeping ────────────────────────────────────────────

    /// Give every leasable intermediate registered since the last call a scratch lease, naming
    /// @p graph_name and answering from @p context whether a replay is running.
    void lease_scratch(std::string const &graph_name, std::shared_ptr<RunContext> const &context);

    /// The distinct ids @p nodes name, in first-use order, cached against @p version and the
    /// node count.
    [[nodiscard]] std::vector<TensorId> const &resync_ids(std::span<Node const> nodes, std::uint64_t version);

  private:
    HandleMap _tensors;

    /// Ownership-scope tables published by a declaring Workspace or Pipeline.
    /// Shared, so a declaration made after this graph was created still reaches it.
    std::vector<TensorScopeMapPtr> _scope_maps;

    /// Manifest-declared alias relations: child entry id -> the entry whose storage it
    /// is part of.
    ///
    /// Kept beside the handles rather than only on them because a declaration is an
    /// INPUT to alias discovery, not an output: it is the only relation that survives
    /// a save (no address, no ``View`` node), so it has to be reapplied by every
    /// linking pass and must not be lost when the links are cleared.
    RedirectMap _declared_aliases;

    // Starts at 1: id 0 is reserved as the "no tensor" / "no alias" sentinel
    // (TensorHandle::aliases defaults to 0 and the codebase tests `aliases == 0`
    // for "not a view"). If a real tensor could be id 0, a view of it would have
    // aliases == 0 and silently fail to resolve to its parent in the scheduler.
    TensorId _next_tensor_id{1};

    /// False once a tensor has been registered since the last link pass.
    bool _aliases_linked{true};

    /// ``TensorHandle::tensor_ptr`` to id, and the handle's ``caller_ptr`` and stand-in to the same
    /// id where they differ from it. Capture asks "is this object already registered?" for every
    /// operand, which was a linear scan of the tensor table and so quadratic over a capture; a
    /// DLPNO-MP2 graph registers ~13k tensors.
    ///
    /// LAST registration wins (``insert_or_assign``): an address freed during a capture can be
    /// reused by a different tensor, and the index must name the one that lives there now. Every
    /// by-address lookup goes through it; scanning the table would depend on hash order.
    std::unordered_map<void const *, TensorId> _ptr_index;

    /// Type-erased storage for graph-owned tensors (from create_tensor()).
    /// Each entry uses a typed deleter captured at creation time.
    std::vector<std::unique_ptr<void, void (*)(void *)>> _owned_tensors;

    /// Addresses of the wrappers in @ref _owned_tensors, for the "do I already own this one?" test.
    std::unordered_set<void const *> _owned_tensor_ptrs;

    /// Captured cleanup callbacks from ``adopt()``, invoked in
    /// reverse-insertion order when the graph is destroyed or assigned over.
    /// Used by capture-time helpers (``cg::view``) that allocate auxiliary
    /// state on the heap.
    CleanupStack _adopted_cleanups;

    /// Tensor slots for rebindable tensor references (TensorId → TensorSlot).
    SlotMap _slot_map;

    /// Whether every slot pointer has been checked since the last change to
    /// the slot table. The check catches cross-pipeline tensor misuse before
    /// it segfaults, but nothing can invalidate a pointer between two replays
    /// of an unchanged graph, so walking the whole map per replay only taxed
    /// iterative workloads.
    bool _slots_validated{false};

    std::uint64_t _handle_version{0};

    /// lease_scratch() has visited every tensor id below this one. Ids only
    /// grow, and every write that makes a handle leasable happens as it is
    /// registered, so a table with no new id has nothing new to lease.
    TensorId _scratch_leased_below{1};

    /// The distinct ids the node list names, and the node list they were collected from
    /// (analysis version and node count: the contract the dependency lists the executors
    /// schedule by already rely on).
    std::vector<TensorId> _resync_ids;
    std::uint64_t         _resync_ids_version{0};
    std::size_t           _resync_ids_nodes{0};
    bool                  _resync_ids_valid{false};

    /// Durable slot redirects: key resolves to value's buffer. Chains are collapsed at insert,
    /// so values are always terminal ids.
    RedirectMap _slot_redirects;
};

/// Everything a @ref Graph holds.
///
/// Graph derives from this so that moving one is the defaulted move of its members plus the
/// one step no member can take for itself: handing over the registry entry that names the
/// graph by address. A member added here therefore travels with every move with nothing to keep
/// in step, and the only question it raises is the one `GraphIR.cpp` asks, whether it is
/// structure that a saved file carries.
///
/// The declaration order is the destruction order, reversed, as it was when these were
/// Graph's own members.
struct GraphState {
    GraphState()                                  = default;
    GraphState(GraphState &&) noexcept            = default;
    GraphState &operator=(GraphState &&) noexcept = default;
    GraphState(GraphState const &)                = delete;
    GraphState &operator=(GraphState const &)     = delete;
    ~GraphState()                                 = default;

    using NodeProfileStrings = ReplayState::NodeProfileStrings;

    using BoundSpan   = BindingSession::BoundSpan;
    using DimSolution = BindingSession::DimSolution;
    using PendingBind = BindingSession::PendingBind;

    /// What binds have recorded about the caller's problem: the slots bound, their interface
    /// names, the ragged extent tables, the setup key, and a bind still being assembled.
    /// @see bind, bind_begin, set_setup_key, bind_ragged_extents
    BindingSession _binding;

    std::string _name;
    std::string _pipeline_name;   ///< Parent pipeline name (empty if standalone)
    std::string _workspace_name;  ///< Parent workspace name (empty if none)
    std::string _stage_name;      ///< Stage name within pipeline
    std::string _stage_type;      ///< "graph" or "loop"
    int         _stage_index{-1}; ///< Order within pipeline

    /// The nodes in program order, their dependency lists, the change counters and the analyses
    /// cached against them. @see nodes, dependencies, analysis_version, usage
    NodeList _node_list;

    /// Which symbol each index space ties to, what each measures, how each is tiled, and the
    /// registry their ids came from. @see symbol_spaces, space_extent, space_tiling, space_registry
    SpaceTable _spaces;

    /// The parameter table this graph shares with its pipeline and bodies, and the gate-flag
    /// arrays it can name. @see params_ptr, name_gate_flags
    ParamStore _param_store;

    /// The thread count the node widths assume, and the trial a cold plan is in.
    /// @see planned_thread_count, plan_threads
    ThreadPlan _thread_plan;

    /// Serializes structural reads/writes of the node list, the tensor table and the timing report
    /// so the profiler server thread's to_json() cannot observe a torn or
    /// half-moved node vector while the owning thread mutates the graph. Locked
    /// by to_json (reader) and by the mutating entry points: add_node,
    /// register_tensor, topological_sort, erase_nodes, insert_node_groups,
    /// record_node_timings, and the pass runners apply(). Recursive because a
    /// locked pass runner calls the also-locked primitives. Each graph keeps its
    /// own across a move (see @ref ContentMutex).
    mutable ContentMutex _content_mutex;

    /// What executors baked by passes hold to reach this graph; see @ref GraphAnchor. Created on
    /// first request, carried by a move, and re-pointed by @ref Graph's move operations.
    std::shared_ptr<GraphAnchor> _anchor;

    /// Every tensor this graph knows, what it owns, its slots and redirects, and the alias
    /// declarations. @see tensor, find_tensor, tensors_map, slot_redirects
    TensorRegistry _registry;

    /// What the replays record and cache between them: profiler payloads, timings, run
    /// metrics, the run context, device shadows, the arena and the executor.
    /// @see execute, timing_report, last_run
    ReplayState _replay;

    /// The passes that shaped this graph, the last optimize() report, and the lossy rewrites it
    /// carries. @see structural_passes, explain, approximations
    OptimizationRecord _optimization;
};

} // namespace detail

/**
 * @brief The fields of one node while a pass edits it through @ref Graph::edit.
 *
 * A pass changes what it wants through @ref node and says nothing else; the commit at the end
 * of the edit does the follow-up a pass used to have to remember. See @ref Graph::edit for what
 * the commit does.
 *
 * The node's @ref Node::execute reads empty for the length of the edit, and assigning it is
 * refused: the commit gives the node its executor, from the builder or from
 * @ref set_executor.
 *
 * @versionadded{2.0.0}
 */
class EINSUMS_EXPORT NodeEdit {
  public:
    NodeEdit(NodeEdit const &)            = delete;
    NodeEdit &operator=(NodeEdit const &) = delete;
    NodeEdit(NodeEdit &&)                 = delete;
    NodeEdit &operator=(NodeEdit &&)      = delete;
    ~NodeEdit()                           = default;

    /// @brief The node's fields, to read and change.
    /// @return The node.
    [[nodiscard]] Node &node() noexcept { return _node; }

    /// @brief The node's fields, to read and change.
    /// @return The node.
    [[nodiscard]] Node *operator->() noexcept { return &_node; }

    /**
     * @brief Give the node an executor its pass wrote, which the builder cannot derive from the
     *        node's fields.
     *
     * The node keeps it through later edits that leave what it reads and writes alone; an edit
     * that changes those must give a new one.
     * @param[in] executor What the node runs.
     */
    void set_executor(std::function<void()> executor);

    /**
     * @brief Keep the executor the node's pass wrote although this edit changes what the node
     *        reads or writes.
     *
     * For an edit that renames an operand after @ref Graph::redirect_slot pointed the old one's
     * slot at the new one's storage: the executor resolves that slot, so it already reads what
     * the new lists say. Does nothing on a node whose executor the builder makes, which the
     * commit rebuilds as always.
     */
    void keep_executor() noexcept { _executor_given = true; }

    /**
     * @brief Replace the node with @p replacement, a node its pass built whole (a fused or a
     *        batched form) to take this one's position.
     *
     * Every field comes from @p replacement except the id and the target, which belong to the
     * position: state keyed by the id, such as profiler payloads, refers to the node being
     * replaced, and placement is changed only through @ref place_on. The executor is the
     * builder's, or the one the pass wrote when it made @p replacement with
     * @ref use_custom_executor.
     * @param[in] replacement The node to put here.
     */
    void replace(Node replacement);

    /**
     * @brief Mark the node as having done all it ever will: from now on its executor is a
     *        no-op, whatever its fields say, through every later edit.
     */
    void fold() noexcept { _node.folded = true; }

    /**
     * @brief Run @p hook before the node's executor on every replay, after the hooks it has.
     *
     * Kept through every later edit, so a pass that edits the node afterwards cannot drop it.
     * @param[in] hook The work to run first.
     */
    void add_pre_run(std::function<void()> hook);

    /**
     * @brief Run the node on @p target.
     *
     * A node placed off the CPU keeps the CPU executor the commit gives it as its
     * @ref Node::cpu_fallback, through every later edit; one placed back on the CPU drops it.
     * Changing @ref Node::target any other way is refused.
     * @param[in] target Where the node runs.
     */
    void place_on(Target target) noexcept {
        _node.target = target;
        _placed      = true;
    }

  private:
    friend class Graph;
    explicit NodeEdit(Node &node) noexcept : _node(node) {}

    Node &_node;
    bool  _executor_given{false};
    bool  _placed{false};
};

/**
 * @brief A directed acyclic graph (DAG) of tensor operations.
 *
 * The Graph class is the central container for the computation graph. It stores
 * a sequence of operation nodes and the tensor handles they reference. Key features:
 *
 * - **Capture**: Operations are added during a capture phase (via CaptureGuard).
 * - **Topological sorting**: Nodes are sorted based on data dependencies before execution.
 * - **Execution**: All nodes execute in dependency order. Calling execute() multiple
 *   times replays the same operations (useful for iterative algorithms).
 * - **Optimization**: Passes can be applied to fuse, eliminate, or reorder nodes.
 * - **Tensor ownership**: Intermediate tensors can be created via create_tensor()
 *   so the graph manages their lifetimes.
 * - **Validation**: Before execution, tensor pointers are checked for use-after-free.
 * - **Profiling**: execute() wraps each node in profiler regions with annotations.
 * - **Visualization**: print_dot() exports GraphViz format; print_summary() prints text.
 *
 * @code
 *
 * namespace cg = einsums::compute_graph;
 *
 * auto A = create_random_tensor<double>("A", 10, 5);
 * auto B = create_random_tensor<double>("B", 5, 8);
 *
 * cg::Graph graph("my_graph");
 *
 * // declare_, not create_: C is a RESULT this code reads after execute(), so it must not be
 * // marked scratch. create_zero_tensor would make it an intermediate, and DeadNodeElimination
 * // removes the einsum below the moment the graph is optimized, leaving C as it was.
 * auto &C = graph.declare_zero_tensor<double, 2>("C", 10, 8);
 *
 * {
 *     cg::CaptureGuard guard(graph);
 *     cg::einsum("ik;kj->ij", &C, A, B);
 * }
 *
 * graph.optimize();  // also materializes C, whose allocation declare_ deferred
 *
 * graph.execute();   // C = A * B
 *
 * graph.execute();   // Replay: C = A * B again
 *
 * @endcode
 *
 * @see CaptureGuard for the RAII capture mechanism
 * @see Pipeline for multi-stage workflows with loops
 * @see OptimizerPass for graph optimization
 */
class APIARY_EXPOSE APIARY_MODULE("graph") APIARY_NOCOPY APIARY_NOMOVE EINSUMS_EXPORT Graph : private detail::GraphState {
  public:
    /**
     * @brief Construct an empty graph.
     * @param[in] name Human-readable name for profiling and debugging output.
     */
    APIARY_EXPOSE explicit Graph(std::string name = "graph");
    ~Graph();

    Graph(Graph &&other) noexcept;
    Graph &operator=(Graph &&other) noexcept;
    Graph(Graph const &)            = delete;
    Graph &operator=(Graph const &) = delete;

    /**
     * @brief A handle naming this graph that stays valid when the graph is moved.
     *
     * An executor a pass bakes into a node must capture this, never ``&graph``, when it looks
     * tensors up through the graph at run time. A captured address names the moved-from object
     * once the graph is returned from a function or stored in a container.
     *
     * @return The graph's anchor, created on first request.
     */
    [[nodiscard]] std::shared_ptr<GraphAnchor const> anchor();

    /**
     * @brief Add an operation node to the graph.
     *
     * Assigns a unique NodeId and appends the node. Marks the graph as unsorted.
     * Typically called internally by CaptureContext::record(), not by users directly.
     * The node is taken as it is: its inputs must already follow the destination rule of
     * DestinationRead.hpp, which CaptureContext::record and make_node apply and verify() checks.
     * The graph loader relies on that, since verify() is what judges the lists a file gives.
     *
     * @param[in] node The node to add (moved into the graph).
     * @return The assigned NodeId.
     */
    NodeId add_node(Node node);

    /**
     * @brief Reserve a fresh unique NodeId without adding a node.
     *
     * For a pass that needs a spliced node's id before it hands the graph back. A pass
     * that does not can leave the node at @ref unassigned_node_id and let
     * @ref assign_node_ids issue one.
     */
    NodeId reserve_node_id() { return _node_list.reserve_id(); }

    /**
     * @brief Issue a fresh id to every node still carrying @ref unassigned_node_id.
     *
     * Runs when a pass hands the graph back and on every sort, so a node spliced into the
     * list directly, or moved in from another graph, is numbered before anything keys on its
     * id. Ids already issued are kept. Does not descend into sub-graphs.
     */
    void assign_node_ids();

    /**
     * @brief Every structural invariant this graph and its sub-graphs break, one message each.
     *
     * Checks that every node id is issued and unique within its graph, that every operand is a
     * registered tensor, that each lifecycle node names the registered tensor it manages, that
     * every node has an executor, and that each contraction and permutation carries index lists
     * as long as its operands' ranks. Backings are checked both ways: no node may write a tensor
     * whose backing is only read, and a tensor with a write backing must be written, in memory or
     * straight into its storage. Empty for a well-formed graph. Run after every pass when
     * ``einsums:pass:verify`` is set.
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<std::string> verify() const;

    /**
     * @brief Register a tensor handle with the graph.
     *
     * Assigns a unique TensorId and stores the handle's metadata. The tensor itself
     * is NOT copied, only a pointer and metadata are stored.
     *
     * @param[in] handle The tensor handle to register (moved into the graph).
     * @return The assigned TensorId.
     */
    TensorId register_tensor(TensorHandle handle);

    /**
     * @brief Link a freshly registered handle to any registered tensor whose
     *        storage contains it (or that it contains).
     *
     * ``cg::view()`` sets ``TensorHandle::aliases`` itself, but a view sliced
     * OUTSIDE a capture never goes through it: Python's capture-aware
     * ``__getitem__`` falls through to the eager slice, and the resulting view
     * reaches the graph as an ordinary operand on first use. Registered as-is
     * it has ``aliases == 0``, so the scheduler sees no relationship to its
     * parent and is free to order a read of the parent before a write through
     * the view. That produced silently wrong results with no error, and the
     * pattern is not exotic: a captured view must outlive the graph, which
     * pushes callers to build views up front.
     *
     * So containment is detected here from the registration-time data pointer
     * and strides, which closes the hole whatever the view's provenance.
     * Runs once over all registered tensors rather than per registration:
     * a containment test is O(n) against what is already there, so doing it on
     * every registration is quadratic, and a DLPNO-MP2 capture registers ~13k
     * tensors. Idempotent and cheap to call; register_tensor just marks it
     * stale.
     *
     * @note DELEGATES to @ref link_alias_structural when no handle in the graph
     *       carries an address at all, which is the state of a graph read from a
     *       file: nothing is allocated, so there is nothing to compare. Linking
     *       nothing there is not a safe default - it is the shape of the
     *       full-cover alias bug, a silently incomplete relation that surfaces
     *       as a race rather than an error.
     *
     * @note A MIXED graph - some handles with addresses, some without - is the
     *       ordinary case, not an error: a deferred shell has no address until
     *       it is materialized, and ``TensorHandle::data_ptr`` is a
     *       registration-time snapshot nothing refreshes. The rule is that the
     *       pointer derivation runs whenever ANY handle carries an address and
     *       simply cannot see a null-address handle, unchanged from before,
     *       while the structural derivation takes the whole graph only when NONE
     *       does. Spanning both modes are @ref declare_alias declarations, which
     *       are applied first in either and are the only way an alias between
     *       two address-less operands is expressible at all.
     *
     * @see link_alias_structural
     */
    APIARY_EXPOSE void link_alias_storage();

    /**
     * @brief Derive the alias relation from ``View`` nodes and manifest
     *        declarations, with no address consulted anywhere.
     *
     * The counterpart of @ref link_alias_storage for a graph that has no
     * addresses to derive from, and the mechanism a loaded graph uses: the
     * structure was read from a file, nothing is allocated, and the tensors
     * bound afterwards are not the tensors that were captured. Writes its result
     * through the same two fields - @ref TensorHandle::aliases and
     * @ref TensorHandle::alias_box - so @ref resolve_alias, the hazard edges and
     * @ref rebind's redirect chain consume it unchanged.
     *
     * Two sources, and they are exhaustive because nothing else can survive a
     * save:
     *
     * - **``View`` nodes.** A @ref ViewDescriptor says which parent axis each
     *   result axis reads (through @ref ViewDescriptor::permutation) and what
     *   interval that axis is restricted to. Chains COMPOSE: a view of a view is
     *   placed inside its parent's own region and linked to the root, the same
     *   path compression the pointer derivation does and for the same reason -
     *   @ref resolve_alias walks the chain on every hazard-scan lookup. A bound
     *   that is not a compile-time constant (a Param or a Callback, unknown until
     *   execute) yields NO box, so the view conflicts as its whole parent, which
     *   is the same conservative answer the pointer path gives for a region it
     *   cannot prove.
     * - **Manifest declarations.** Two caller-supplied tensors that share storage
     *   with no ``View`` node recording it are declared through
     *   @ref declare_alias, which @ref ManifestEntry::aliases_input carries
     *   across a save. The declaration names a buffer, never a region, so such a
     *   pair conflicts as the whole parent until the schema records boxes.
     *
     * Recurses into ``Loop`` bodies and ``Conditional`` branches, which are
     * separate graphs with their own handles; a body left unlinked answers "this
     * view aliases nothing" and loses its hazard edges silently.
     *
     * @note Does NOT mark the pointer derivation as done. Running this and then
     *       @ref link_alias_storage on a graph with addresses leaves the relation
     *       unchanged, which is the equivalence stated the other way round and is
     *       what every scheduling path enforces once this has been called.
     *
     * @note Idempotent, and safe to run on a graph that HAS addresses - it is
     *       then strictly a second opinion, describing the ``View`` chains the
     *       pointer path skipped (it skips any handle capture already linked) and
     *       leaving the pointer-only relations, a reshaped window of a scratch
     *       pool among them, to @ref link_alias_storage. Structural is therefore
     *       not a replacement for the pointer derivation on a live graph; it is
     *       what a graph with no addresses has instead of one.
     *
     * @see link_alias_storage
     * @see declare_alias
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void link_alias_structural();

    /**
     * @brief Declare that @p child's storage is part of @p parent's.
     *
     * The manifest-level alias relation, and the only kind that survives a save:
     * an aliasing pair with no
     * ``View`` node recording it exists solely as two addresses that happen to
     * coincide, and a loaded graph has neither. Installs the link immediately
     * (with no box, since a declaration names a buffer and not a region) and
     * remembers it, so it is reapplied by every later linking pass and is not
     * lost to @ref clear_alias_links.
     *
     * @param[in] child  The tensor whose storage is part of another's.
     * @param[in] parent The tensor that owns the storage.
     *
     * @note A no-op when the two ids are equal or either is 0, the "no tensor" id.
     * @throws std::invalid_argument If either id names no tensor in this graph.
     * @throws std::invalid_argument If the declaration would make the two tensors each
     *         other's alias parent. Containment is not symmetric, and a cycle turns
     *         every later @ref resolve_alias into a throw whose message is about a
     *         corrupt link rather than about the declaration that made it.
     * @see link_alias_structural
     * @see Graph::bind
     * @versionadded{2.0.0}
     */
    void declare_alias(TensorId child, TensorId parent);

    /**
     * @brief Forget every derived alias link, keeping the declared ones.
     *
     * Clears @ref TensorHandle::aliases and @ref TensorHandle::alias_box on every
     * handle and marks the relation stale, so the next @ref link_alias_storage
     * rebuilds it from scratch. Exists so the two derivations can be compared on
     * the same footing - the equivalence is tested rather than hoped for - and so
     * a loader can install a fresh relation over a graph that
     * carries a stale one.
     *
     * @note Declarations made through @ref declare_alias SURVIVE, because they
     *       are an input to the derivation rather than an output of it.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void clear_alias_links() noexcept;

    /**
     * @brief Reuse or mint a TensorId for @p handle's buffer in this graph.
     *
     * Looks @p handle's ``tensor_ptr`` up in the pointer INDEX and returns the id it
     * names; otherwise registers @p handle. This is the orphan-parent-handle convention,
     * and effective_io, LoopInvariantHoisting, Materialization, FreeInsertion and IOPrefetch
     * all reach it through here: a buffer used only inside sub-graphs gets one stable parent
     * id, so every parent node touching it (hoisted lifecycle nodes and the control-flow
     * node's effective I/O) resolves to the same id and a dependency edge forms.
     *
     * @param[in] handle Handle whose tensor_ptr keys the lookup.
     * @return The existing or newly assigned TensorId.
     */
    TensorId find_or_register_tensor_ptr(TensorHandle const &handle);

    /// The id registered for @p ptr, or 0 if there is none. A caller's address whose object has
    /// been destroyed names nothing: the handle filed under it is not returned.
    [[nodiscard]] TensorId find_tensor_id_by_ptr(void const *ptr) const noexcept;

    /**
     * @brief The handle of the tensor that lives at @p ptr NOW, or null when none is registered there.
     *
     * The lookup for a tensor this graph has just allocated or declared and needs the
     * handle of. It goes through the pointer index rather than a first-match scan of the
     * tensor table, because an address does not identify a tensor across a destruction:
     * capture lets a caller's wrapper die while its handle stays registered, filed under that
     * wrapper's address among others (@ref TensorHandle::caller_ptr, or the identity itself for a
     * type with no liveness token), and the next allocation of the same size can land on the
     * freed address. A scan then finds two handles at one address and returns
     * whichever the table happens to iterate first, which under the MSVC STL is the STALE
     * one. The index has no such ambiguity: @ref register_tensor reassigns it to the tensor
     * that lives there now.
     */
    [[nodiscard]] TensorHandle const *find_tensor_by_ptr(void const *ptr) const noexcept { return find_tensor(find_tensor_id_by_ptr(ptr)); }

    /**
     * @brief Look up a tensor handle by its TensorId.
     *
     * Read-only: a pass changes a registered handle through the method for that change
     * (@ref infer_spaces, @ref relayout, @ref set_distribution, ...), never by writing its fields.
     *
     * @param[in] id The tensor identifier.
     * @return Reference to the TensorHandle.
     * @throws std::out_of_range If no tensor with the given ID exists.
     */
    [[nodiscard]] TensorHandle const &tensor(TensorId id) const;

    /**
     * @brief Look up a tensor handle by its TensorId, without throwing.
     * @param[in] id The tensor identifier.
     * @return Pointer to the TensorHandle, or nullptr if no tensor with the
     *         given ID exists. The non-throwing counterpart of tensor() for
     *         the optimizer passes' "handle or skip" lookups.
     */
    [[nodiscard]] TensorHandle const *find_tensor(TensorId id) const noexcept;

    /**
     * @brief The id registered for @p ptr, when that registration is still about the SAME tensor.
     * @param[in] ptr Address of the caller's tensor.
     * @param[in] token The caller's liveness token. An untracked token on either side matches,
     *            which keeps tensor types that expose no token on the pre-existing behaviour.
     * @return The id, or 0 when there is none, or when the cached one belongs to a tensor that
     *         has since been destroyed.
     *
     * An address does not identify a tensor across a destruction: a wrapper freed while a graph
     * is being built leaves its address free for the next allocation, and a tensor allocated on
     * top of a dead one would inherit its @ref TensorId. Every by-object lookup on this class
     * goes through here rather than through @ref find_tensor_id_by_ptr for that reason.
     */
    [[nodiscard]] TensorId live_tensor_id_by_ptr(void const *ptr, std::weak_ptr<void> const &token) const noexcept;

    // ── Index spaces ────────────────────────────────────────────────────────

    /**
     * @brief The registry this graph resolves index spaces against.
     * @return The registry set by @ref set_space_registry, or the process-global one.
     *
     * A graph annotated against one registry must be queried against the same one: a
     * @ref SpaceId is a handle into the registry that issued it and means nothing anywhere else.
     * The process-global registry is the default precisely so that the common case never has to
     * think about it; a test (or a capture that wants an isolated set of spaces) overrides it.
     */
    APIARY_EXPOSE APIARY_RVP(reference) APIARY_GETTER("space_registry") [[nodiscard]] SpaceRegistry &space_registry() const noexcept;

    /**
     * @brief Resolve this graph's index spaces against @p registry instead of the global one.
     * @param[in] registry The registry to use. It must outlive the graph.
     *
     * Set it BEFORE annotating anything. Ids already stored on this graph's handles were issued
     * by the previous registry and are not translated.
     */
    APIARY_EXPOSE APIARY_KEEP_ALIVE(1, 2) void set_space_registry(SpaceRegistry &registry) noexcept;

    /**
     * @brief Annotate a registered tensor's axes with the index spaces they range over.
     * @param[in] id The tensor to annotate.
     * @param[in] spaces One space per axis, in axis order. Pass an empty vector to clear the
     *            annotation. Every axis must name a real space; to leave one axis unannotated,
     *            see @ref annotate_space_axis.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @throws std::invalid_argument if the count differs from the tensor's rank, or if any id is
     *         invalid or does not resolve in @ref space_registry.
     *
     * Annotation is a declaration, so it is checked here, once, rather than on any path that
     * later reads it. Annotate before capturing the operations that use the tensor: capture
     * reads the annotation off the handle to bind the letters of each contraction, and an
     * annotation added afterwards does not reach nodes that are already recorded.
     */
    APIARY_EXPOSE void annotate_spaces(TensorId id, std::vector<SpaceId> spaces);

    /**
     * @brief Annotate ONE axis, leaving the others as they are.
     * @param[in] id The tensor to annotate.
     * @param[in] axis Which axis.
     * @param[in] space The space that axis ranges over.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @throws std::invalid_argument if @p axis is past the tensor's rank, or if @p space is
     *         invalid or does not resolve in @ref space_registry.
     *
     * @ref annotate_spaces takes THE COMPLETE annotation and rightly refuses a hole in it: a
     * caller handing over a whole vector has said something about every axis, and an invalid id
     * in one slot is far more likely a mistake than an intention. This is how the hole is made
     * deliberately, one axis at a time, for a tensor that mixes axes over a space with axes
     * whose extent is a fixed number meaning nothing chemically - a DIIS history depth beside a
     * pair of orbital indices. Axes nobody has named stay unannotated, which every reader of
     * the annotation already handles per axis.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void annotate_space_axis(TensorId id, std::size_t axis, SpaceId space);

    /**
     * @brief Annotate a tensor's axes, addressing it by the caller's tensor object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to annotate.
     * @param[in] spaces One space per axis, in axis order.
     * @throws std::invalid_argument if the count differs from the tensor's rank, or if any id is
     *         invalid or does not resolve in @ref space_registry.
     *
     * The by-object form of ``annotate_spaces(TensorId, std::vector<SpaceId>)``, mirroring
     * @ref rebind's pair of overloads. A tensor the graph has not seen yet is registered here,
     * exactly the way capture would register it (storage adopted into a graph-owned stand-in,
     * filed under the caller's object as well), so annotating before the first capture that uses
     * the tensor costs it none of the ownership guarantees capture would have given it.
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_spaces", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    void annotate_spaces(TensorType const &tensor, std::vector<SpaceId> spaces);

    /// @name Changes to a registered tensor's handle
    /// Each change a pass makes to a handle the graph holds has one method here, which owns the
    /// rules for that change and bumps the handle version. The accessors hand out const handles,
    /// so these are the only way to make the change.
    /// @{

    /**
     * @brief Record index spaces inferred for an intermediate's axes.
     *
     * Leaves the handle alone, and returns false, when the tensor is not a graph-owned
     * intermediate (an inference never changes a tensor the caller owns), when @p spaces is not
     * one space per axis (an annotation is that or nothing), when the axes carry a declared
     * annotation (a declaration is authoritative and an inference never argues with it), or when
     * the handle already says @p spaces (so a re-run reports nothing new).
     *
     * @param[in] id     The tensor.
     * @param[in] spaces One space per axis.
     * @return Whether the handle changed.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    bool infer_spaces(TensorId id, std::vector<SpaceId> spaces);

    /**
     * @brief Record a symmetry inferred or detected for a tensor.
     *
     * Replaces the handle's descriptor with @p descriptor; a caller that means to add to what is
     * there merges first. Leaves the handle alone, and returns false, when it already holds an
     * equal descriptor, or when @p reach is @ref SymmetryReach::Tensor and the tensor is not a
     * graph-owned intermediate.
     *
     * @param[in] id         The tensor.
     * @param[in] descriptor The symmetry.
     * @param[in] reach      Whether the tensor itself is given the descriptor too.
     * @return Whether the handle changed.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    bool infer_symmetry(TensorId id, SymmetryDescriptor descriptor, SymmetryReach reach);

    /**
     * @brief Store a deferred tensor with its axes permuted: axis ``k`` of the new layout is
     *        axis ``order[k]`` of the old.
     *
     * The tensor object, the handle's dims, strides (column-major), spaces and dim symbols, and
     * the tensor's slot all move together.
     *
     * @param[in] id    The tensor; must be deferred, with a resize hook.
     * @param[in] order A permutation of ``0 .. rank - 1``.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @throws std::logic_error if the tensor is allocated, has no resize hook, or @p order is not
     *         a permutation of its axes.
     * @versionadded{2.0.0}
     */
    void relayout(TensorId id, std::span<std::size_t const> order);

    /**
     * @brief Decide how a tensor is laid out across ranks.
     *
     * @param[in] id          The tensor.
     * @param[in] distributed Its distribution, or empty to replicate it on every rank.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    void set_distribution(TensorId id, std::optional<comm::DistributionDescriptor> distributed);

    /**
     * @brief Take a tensor's lifecycle from the handle a declaring scope (a Pipeline or a
     *        Workspace) holds for it: its allocation state and how it is initialized. How it is
     *        allocated and filled is its type's @ref TensorOps table, which both handles share.
     *
     * @param[in] id   The tensor in this graph.
     * @param[in] from The declaring scope's handle.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    void adopt_lifecycle(TensorId id, TensorHandle const &from);

    /**
     * @brief Mark a tensor already allocated and initialized, so no stage allocates or fills it
     *        again.
     *
     * @param[in] id The tensor.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    void mark_materialized(TensorId id);

    /**
     * @brief Record where a tensor's data lives once the planned transfers have run, for the next
     *        transfer pass over this graph to start from.
     *
     * @param[in] id        The tensor.
     * @param[in] residency Where it lives.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    void set_residency(TensorId id, Residency residency);

    /// @}

    /**
     * @brief The index spaces annotated on a registered tensor's axes.
     * @param[in] id The tensor to read.
     * @return One space per axis, or an empty vector when the tensor carries no annotation.
     * @throws std::out_of_range if no tensor with that id is registered.
     */
    [[nodiscard]] APIARY_EXPOSE std::vector<SpaceId> const &tensor_spaces(TensorId id) const;

    /**
     * @brief The index spaces annotated on a tensor's axes, addressing it by the caller's object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to read.
     * @return One space per axis, or an empty vector when the tensor carries no annotation.
     * @throws std::out_of_range if this graph has never seen that tensor.
     *
     * The read counterpart of ``annotate_spaces(TensorType const &, std::vector<SpaceId>)``, and
     * deliberately NOT its mirror image: reading is const and registers nothing. A tensor the
     * graph does not know has no annotation to report and no handle to put one on, and saying so
     * is more useful than silently adopting its storage on a read.
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_spaces", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    [[nodiscard]] std::vector<SpaceId> const &tensor_spaces(TensorType const &tensor) const;

    // ── Provenance ──────────────────────────────────────────────────────────

    /**
     * @brief Declare what a tensor IS, by name.
     * @param[in] id The tensor to tag.
     * @param[in] tag The tag. An empty name clears any tag the tensor carried.
     * @throws std::out_of_range if no tensor with that id is registered.
     *
     * Index spaces say how big a tensor's axes are; this says what the tensor is, which is the
     * question a pass that wants to RECOGNIZE something has to ask. ``DeltaElimination`` looks
     * for @ref provenance_identity; a factorization provider will look for its own name.
     *
     * The vocabulary is open and unvalidated on purpose, because the set of things worth
     * recognizing grows with the passes that recognize them. The cost is real and worth stating:
     * a misspelled name is a tag nothing matches, and the only symptom is a pass that quietly
     * finds no candidates. A pass is expected to report that through its skip tally rather than
     * to stay silent.
     *
     * Attributes are sorted on the way in, so two tags built by setting the same keys in a
     * different order compare equal and a saved graph's bytes do not depend on call order.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void annotate_tag(TensorId id, ProvenanceTag tag);

    /**
     * @brief Declare what a tensor is, addressing it by the caller's tensor object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to tag.
     * @param[in] tag The tag.
     *
     * The by-object form, registering the tensor if the graph has not seen it, exactly as
     * ``annotate_spaces(TensorType const &, ...)`` does and for the same reason.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_tag", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    void annotate_tag(TensorType const &tensor, ProvenanceTag tag);

    /**
     * @brief What a registered tensor is declared to be.
     * @param[in] id The tensor to read.
     * @return The tag, whose @ref ProvenanceTag::name is empty for an untagged tensor.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] APIARY_EXPOSE ProvenanceTag const &tensor_tag(TensorId id) const;

    /**
     * @brief What a tensor is declared to be, addressing it by the caller's object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to read.
     * @return The tag, empty-named when untagged.
     * @throws std::out_of_range if this graph has never seen that tensor.
     *
     * Reading is const and registers nothing, which is the same asymmetry
     * @ref tensor_spaces has against its writer and for the same reason.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_tag", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    [[nodiscard]] ProvenanceTag const &tensor_tag(TensorType const &tensor) const;

    // ── Backing ─────────────────────────────────────────────────────────────

    /**
     * @brief Declare that a tensor's data lives in storage the graph reads at each replay.
     * @param[in] id The tensor.
     * @param[in] backing The storage, built by the module that knows it.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @throws std::invalid_argument when the tensor is not a deferred, owning tensor, dense or
     *         tiled; when it is declared as an intermediate rather than an input; when its extents,
     *         element type or tile grid differ from the backing's, or one is tiled and the other
     *         dense; when it already carries a backing; when the backing has no reader; or when a
     *         tiled tensor is given a write backing.
     *
     * The tensor becomes a read-only input whose elements the caller never holds. Materialization
     * fills it whole from the backing before its first reader, at every replay, so a graph that
     * reads a backed tensor is correct with no other pass; a pass that streams it instead reads
     * it a slab at a time and the whole tensor is never allocated. A node that writes it is an
     * error that @ref verify reports, since the write would reach the copy in memory and never
     * the storage.
     *
     * The backing is kept by a saved graph by kind and location and rebuilt at load through the
     * kind's registered @ref BackingKind. A backed tensor is not part of the graph's interface:
     * it has no manifest entry, and so nothing to bind.
     *
     * A tiled tensor takes a tiled backing (@ref TensorBacking::tile_sizes set), as a read or an
     * update backing, over the same tile grid: it then holds exactly the tiles the storage holds,
     * each deferred, and tiled expansion gives each tile it mints the dense backing of that tile,
     * so each tile is filled, freed and stored as a dense backed tensor is. A node tiled
     * expansion leaves whole over such a tensor is refused when the graph executes.
     *
     * Separate from @ref annotate_tag, and a tensor may carry both: a tag says what the tensor is,
     * a backing where it lives.
     * @versionadded{2.0.0}
     */
    void annotate_backing(TensorId id, TensorBacking backing);

    /**
     * @brief Declare a tensor's backing, addressing it by the caller's tensor object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor, declared on this graph and still deferred.
     * @param[in] backing The storage.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_backing", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    void annotate_backing(TensorType const &tensor, TensorBacking backing);

    /**
     * @brief The storage a registered tensor is backed by.
     * @param[in] id The tensor to read.
     * @return The backing, or nothing for a tensor this graph's handle carries none for.
     * @throws std::out_of_range if no tensor with that id is registered.
     *
     * Asks this graph's handle only. A loop body's handle for a parent's backed tensor carries
     * none (see @ref TensorHandle::backing); resolve it through the enclosing graph.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::optional<TensorBacking> tensor_backing(TensorId id) const;

    /**
     * @brief The storage a tensor is backed by, addressing it by the caller's object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to read.
     * @return The backing, or nothing.
     * @throws std::out_of_range if this graph has never seen that tensor.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_backing", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    [[nodiscard]] std::optional<TensorBacking> tensor_backing(TensorType const &tensor) const;

    // ── Space-typed dimensions (prototype) ──────────────────────────────────

    /**
     * @brief The extent this graph has learned for @p space, if it knows one.
     * @param[in] space The space to ask about.
     * @return The extent, or an empty optional when no annotated tensor has pinned it or when
     *         two of them disagree.
     *
     * Learned, not declared: @ref annotate_spaces on a tensor whose dims are concrete says how
     * big that space is on this problem, so the graph records it rather than making the caller
     * repeat it. Two annotated axes over one space that disagree leave the space UNPINNED, which
     * is not an error - a PNO domain legitimately has a different extent per pair - but it does
     * mean a space-typed dimension cannot be sized from it.
     *
     * @see declare_zero_runtime_tensor(std::string, std::vector<SpaceDim>, bool)
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::optional<std::size_t> space_extent(SpaceId space) const noexcept;

    /**
     * @brief How @p space is canonically cut up, if this graph has been told.
     * @param[in] space The space to ask about.
     * @return The tile sizes, or an empty optional when none was stated or two statements
     *         disagreed.
     *
     * A tiled program usually cuts one space the same way everywhere - every occupied axis in a
     * tiled CC lands on the same block boundaries - so the partition is worth saying ONCE, at
     * the space, instead of at every tensor that has such an axis. Retiling is then one edit
     * rather than one per declaration.
     *
     * Unlike @ref space_extent this is never learned: a tensor's tiling is a property of that
     * tensor, and taking the first one seen as canonical would silently make one scratch
     * buffer's layout everyone else's.
     *
     * @see pin_space_tiling
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::optional<std::vector<int>> space_tiling(SpaceId space) const;

    /**
     * @brief State how @p space is cut up, for every tiled axis that ranges over it.
     * @param[in] space The space.
     * @param[in] tile_sizes The partition. Empty clears it.
     * @throws std::invalid_argument If @p space is invalid, if any tile is not positive, or if
     *         the tiles sum to something other than an extent already known for @p space.
     *
     * Also pins the extent to the sum, because a partition states one: a space cut into
     * ``{2,2}`` measures 4, and leaving those two facts able to disagree would be a bug waiting
     * to happen.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void pin_space_tiling(SpaceId space, std::vector<int> tile_sizes);

    /**
     * @brief State what @p space measures on this problem, rather than waiting to learn it.
     * @param[in] space The space.
     * @param[in] extent Its extent. Zero clears whatever was known.
     *
     * For the graph whose first tensor over a space is the one being declared, so there is
     * nothing to have learned from yet. A later disagreeing annotation still unpins the space.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void pin_space_extent(SpaceId space, std::size_t extent);

    // ── Symbolic extents ────────────────────────────────────────────────────

    /**
     * @brief Declare which of a tensor's extents a @ref bind may move, and which move together.
     *
     * The extent counterpart of @ref annotate_spaces, and what makes a captured graph valid
     * for a family of problem sizes rather than for the one geometry it was captured at.
     * @ref rebind rejects any dim mismatch, which is right for a same-problem pointer swap
     * and fatal for cross-problem reuse; a symbol is how a caller says "this axis is
     * ``nv``, whatever ``nv`` turns out to be next time".
     *
     * @param[in] id The tensor to annotate.
     * @param[in] symbols One entry per axis, in axis order. The empty string leaves an axis
     *            LITERAL (a bind must match it exactly). Any other string names a symbol:
     *            every axis in this graph carrying that symbol has one extent, and a bind
     *            solves it. A ``"ragged:<space>"`` spelling (see @ref make_ragged_symbol,
     *            or use @ref annotate_ragged_dim) marks an axis whose extent differs per
     *            instance. Pass an empty vector to clear the annotation.
     *
     * @throws std::out_of_range if no tensor with that id is registered.
     * @throws std::invalid_argument if the count differs from the tensor's rank; if a ragged
     *         symbol names a space @ref space_registry cannot resolve; or if a symbol is
     *         already tied to a DIFFERENT index space elsewhere in this graph.
     *
     * @par Symbol-space ties
     * When an annotated axis also carries a @ref annotate_spaces annotation, the pair
     * ``(symbol, space)`` is recorded. One symbol tied to two different spaces anywhere in
     * one graph is a contradiction - ``nv`` cannot be both the virtual space and the
     * auxiliary basis - and is refused here, where both spaces are still in hand, rather
     * than surfacing as an unsolvable bind. The tie is recorded from either side, so
     * annotating spaces after dims catches it too.
     *
     * @see bind
     * @see symbol_spaces
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void annotate_dims(TensorId id, std::vector<std::string> symbols);

    /**
     * @brief Declare a tensor's symbolic extents, addressing it by the caller's tensor object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to annotate. Registered here if the graph has not seen it,
     *            exactly as @ref annotate_spaces does.
     * @param[in] symbols One entry per axis; see ``annotate_dims(TensorId, std::vector<std::string>)``.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_dims", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    void annotate_dims(TensorType const &tensor, std::vector<std::string> symbols);

    /**
     * @brief Declare one axis ragged over an index space.
     *
     * One symbol per space is not enough for the workload that motivates symbolic extents:
     * a PNO domain has a different virtual extent per pair, and a block or tiled tensor
     * carries per-block dims, so no single ``nv`` describes them. A ragged axis says so
     * explicitly instead of pretending otherwise - it constrains nothing across slots, and
     * a bind accepts whatever extent each bound instance carries.
     *
     * Sugar over @ref annotate_dims: it writes @ref make_ragged_symbol into @p axis of the
     * tensor's existing symbol vector, creating an all-literal one first if the tensor has
     * none.
     *
     * @param[in] id The tensor to annotate.
     * @param[in] axis Which axis is ragged.
     * @param[in] space_name The index space the axis is ragged over.
     *
     * @throws std::out_of_range if no tensor with that id is registered.
     * @throws std::invalid_argument if @p axis is past the tensor's rank, or if
     *         @p space_name does not resolve in @ref space_registry.
     *
     * @see bind_ragged_extents
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void annotate_ragged_dim(TensorId id, std::size_t axis, std::string_view space_name);

    /**
     * @brief Declare one axis ragged, addressing the tensor by the caller's object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to annotate.
     * @param[in] axis Which axis is ragged.
     * @param[in] space_name The index space the axis is ragged over.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("annotate_ragged_dim", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    void annotate_ragged_dim(TensorType const &tensor, std::size_t axis, std::string_view space_name);

    /**
     * @brief The symbolic extent declaration on a registered tensor's axes.
     * @param[in] id The tensor to read.
     * @return One entry per axis, or an empty vector when every axis is literal.
     * @throws std::out_of_range if no tensor with that id is registered.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<std::string> const &tensor_dim_symbols(TensorId id) const;

    /**
     * @brief The symbolic extent declaration on a tensor's axes, addressed by the caller's object.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to read.
     * @return One entry per axis, or an empty vector when every axis is literal.
     * @throws std::out_of_range if this graph has never seen that tensor.
     *
     * The extent counterpart of ``tensor_spaces(TensorType const &)``, and const in the same way:
     * reading registers nothing.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::TiledRuntimeTensor<float>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::TiledRuntimeTensor<double>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::TiledRuntimeTensor<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("tensor_dim_symbols", TensorType = einsums::TiledRuntimeTensor<std::complex<double>>)
    // clang-format on
    [[nodiscard]] std::vector<std::string> const &tensor_dim_symbols(TensorType const &tensor) const;

    /**
     * @brief Every ``(symbol, space)`` tie this graph's annotations have established.
     * @return The map, empty when no annotated axis carries both a symbol and a space.
     *
     * Read by a serializer (the tie is part of what a saved manifest says) and by
     * @ref annotate_dims itself, which refuses a second, different tie for one symbol.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::unordered_map<std::string, SpaceId> const &symbol_spaces() const noexcept { return _spaces.symbol_spaces(); }

    /**
     * @brief The tensor object a node may legally dereference at EXECUTE time.
     *
     * Use this, never ``tensor(id).tensor_ptr``, in any lambda a pass bakes
     * into ``Node::execute``.
     *
     * ``TensorHandle::tensor_ptr`` is the handle's identity, and for an adopted
     * operand it is usually the stand-in the graph keeps alive, but not always:
     * an adopted tensor some graph owns, or one whose type has no liveness
     * token, keeps the caller's address as its identity while the graph reads
     * it through the stand-in (``TensorHandle::owner``). Every built-in node
     * reaches its operands through ``TensorSlot::ptr``; a pass that rewrites a
     * node into an ``OpKind::Custom`` closure over ``tensor_ptr`` can read a
     * tensor the caller has destroyed, silently, with a zeroed intermediate as
     * the usual symptom.
     *
     * @param[in] id The tensor identifier.
     * A redirected id (see @ref redirect_slot) answers with the tensor its slot
     * was redirected to, since that is the storage its slot reads; the id's own
     * object is the merged-away duplicate that nothing writes any more.
     *
     * @return The stand-in when capture adopted one, otherwise the registered
     *         pointer. Null if no tensor with that id exists.
     */
    [[nodiscard]] void *live_tensor_ptr(TensorId id) const noexcept;

    /**
     * @brief Execute all nodes in topological order.
     *
     * Performs topological sorting (if not already sorted), validates that all
     * tensor pointers are still alive, then executes each node's lambda in order.
     *
     * Can be called multiple times to replay the same computation sequence.
     * All tensors must have the same dimensions as at capture time.
     *
     * @throws std::runtime_error If a tensor appears to have been destroyed (use-after-free detected).
     * @throws std::runtime_error If a cycle is detected during topological sort.
     */
    APIARY_EXPOSE APIARY_RELEASE_GIL void execute();

    /**
     * @brief Execute using a custom executor.
     *
     * Performs topological sorting and validation, then delegates
     * node execution to the provided executor. A loop body, branch or setup
     * body with no executor of its own runs under @p executor too.
     *
     * @param[in] executor The execution backend (e.g., OpenMPExecutor).
     *
     * @note The GIL is released for the duration of execution. The parallel
     *       executors run nodes on worker threads; any node that invokes a
     *       Python callback (e.g. element_transform) re-acquires the GIL from
     *       its worker. Holding the GIL here would deadlock that re-acquire
     *       against the waiting main thread.
     */
    APIARY_EXPOSE APIARY_RELEASE_GIL void execute(Executor &executor);

    /**
     * @brief Choose the executor plain execute() uses for THIS graph.
     *
     * The stored executor applies wherever this graph is executed without an
     * explicit executor argument. A loop body, branch or setup body with no
     * executor of its own runs under whichever executor runs the graph holding
     * it; one with its own keeps it, whatever runs its parent:
     *
     * @code{.py}
     * body = g.add_loop("iter", 100, cont)
     * body.set_executor(cg.DataflowExecutor())   # this body overlaps independent nodes
     * g.execute(cg.OpenMPExecutor())             # the rest of g runs under OpenMP
     * @endcode
     *
     * Pass nullptr/None to restore the built-in sequential path. Every
     * executor runs a node through the same node runner, so GPU-placed nodes
     * and transfers run the same under each.
     *
     * @param[in] executor Shared ownership of the executor, or nullptr to reset.
     */
    APIARY_EXPOSE void set_executor(std::shared_ptr<Executor> executor) { _replay.set_executor(std::move(executor)); }

    /// The executor plain execute() will use, or nullptr for the built-in sequential path.
    [[nodiscard]] std::shared_ptr<Executor> const &executor() const { return _replay.executor(); }

    /**
     * @brief Install the policy that chooses where each node of this graph runs as it is dispatched.
     *
     * Takes precedence over the ``einsums:graph:placement`` option. A loop body, branch or setup
     * body with no policy of its own is replayed under the policy of the graph that holds it, as
     * it is under that graph's executor; one with its own keeps it. Nothing about the policy is
     * saved with the graph or makes it machine dependent.
     *
     * @param[in] policy The policy, or nullptr to defer to the option.
     * @see PlacementPolicy
     * @versionadded{2.0.0}
     */
    void set_placement_policy(std::shared_ptr<PlacementPolicy const> policy) { _replay.set_placement_policy(std::move(policy)); }

    /**
     * @brief Whether a device kernel ran the node at @p index in the last replay.
     *
     * False for a node that ran on the host, which includes a node that was sent to the device
     * and whose dispatch was declined. Read after the replay returns. It says where the node ran,
     * where @ref Node::target says where it was planned and a @ref PlacementPolicy says where it
     * was sent.
     * @param[in] index The node's position in this graph.
     * @return True when a device kernel ran it.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] bool ran_on_device(std::size_t index) const noexcept { return _replay.ran_on_device(index); }

    /**
     * @brief The copies between host and device memory the last replay of this graph made.
     *
     * Counts the copies that happened, not the ones requested: a tensor already current on the
     * side that needed it costs none, and a build whose device shares the host's memory makes
     * none. Reset as each replay starts and read after it returns, or by an observer between nodes
     * of a replay that runs them one at a time. A body a node replays keeps its own counts.
     * @return The number of uploads and downloads, and the bytes each direction moved.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] DeviceTransferCounts device_transfers() const noexcept { return _replay.device_transfers(); }

    /// The policy installed with @ref set_placement_policy, or nullptr when there is none.
    [[nodiscard]] std::shared_ptr<PlacementPolicy const> const &placement_policy() const { return _replay.placement_policy(); }

    // Note: execute() always instruments with the profiler (no separate execute_profiled variant).

    /**
     * @brief Apply a PassManager (ordered sequence of passes) to the graph.
     *
     * Runs all passes in the PassManager in order.
     *
     * @param[in,out] pm The pass manager to run.
     * @return True if any pass modified the graph.
     *
     * @code
     * auto pm = cg::PassManager::create_default();
     * graph.apply(pm);
     * @endcode
     */
    APIARY_EXPOSE bool apply(PassManager &pm);

    /**
     * @brief Optimize with the full default pipeline (OptLevel::O2).
     *
     * Compiler-style front door over PassManager: builds the pipeline, runs
     * it, and records a human-readable summary retrievable via explain().
     *
     * @code
     * graph.optimize();
     * std::cout << graph.explain();
     * @endcode
     */
    APIARY_EXPOSE bool optimize();

    /// @overload Optimize at a specific level (O0 none, O1 cleanup, O2 full).
    APIARY_EXPOSE bool optimize(OptLevel level);

    /**
     * @brief What the last optimize() did, as a human-readable report.
     *
     * Node counts before/after plus the per-pass highlights (chains
     * restructured with estimated speedups, buffers merged in place, Frees
     * inserted, arena size vs the buffers it hosts, batches formed and
     * profitability-gate skips). Empty until optimize() has run.
     */
    APIARY_EXPOSE APIARY_GETTER("explain") [[nodiscard]] std::string const &explain() const { return _optimization.last_report(); }

    /// @brief What the last optimize() decided, as records: the ones @ref explain prints from.
    /// @return Every pass's decisions, in pipeline order. Empty until optimize() has run.
    /// @versionadded{2.0.0}
    APIARY_EXPOSE APIARY_GETTER("decisions") [[nodiscard]] std::vector<Decision> const &decisions() const {
        return _optimization.last_decisions();
    }

    /**
     * @brief Apply a single pass by type (convenience).
     *
     * Creates the pass, runs it, and returns a pair of (modified, pass).
     * Useful for single-pass application and retrieving analysis results.
     * It runs through a PassManager (see @ref apply_single_pass), so it gets
     * every preparation and check a pipeline gives its passes, and a pass that
     * opts into sub-graph recursion reaches loop bodies and branches exactly as
     * it does there.
     *
     * Constructor arguments are forwarded, mirroring PassManager::add, so a
     * cost-model pass can be priced against an explicit profile.
     *
     * @tparam PassType The pass class.
     * @tparam Args Types of the pass's constructor arguments.
     * @param args Arguments forwarded to the pass's constructor.
     * @return Pair of (was_modified, pass_instance).
     *
     * @code
     * auto [modified, mem] = graph.apply<cg::passes::MemoryPlanning>();
     * mem.print_report(std::cout);
     * @endcode
     */
    template <typename PassType, typename... Args>
    std::pair<bool, PassType> apply(Args &&...args) {
        PassType   pass{std::forward<Args>(args)...};
        bool const modified = apply_single_pass(pass, *this);
        return {modified, std::move(pass)};
    }

    // Note: use apply(PassManager&) or apply<PassType>() for optimization passes.

    /**
     * @brief Validate that tensor dimensions are compatible between connected nodes.
     *
     * For each node, checks that input tensor ranks match the expected number
     * of indices (for Einsum nodes). Called automatically at end of capture.
     *
     * @throws std::runtime_error If a shape mismatch is detected.
     */
    void validate_shapes_at_capture() const;

    /**
     * @brief Print a timing report from the last execute() call.
     *
     * Shows per-node wall-clock times sorted by duration (longest first).
     * Only populated after calling execute().
     *
     * @param[out] os Output stream.
     */
    void print_timing_report(std::ostream &os) const;

    /// Access the timing data from the last execute() call. Labels are
    /// resolved here (cached until the next recorded sample), not on the
    /// replay path.
    /// @return One entry per node the last replay ran, in run order.
    APIARY_EXPOSE [[nodiscard]] std::vector<NodeTiming> const &timing_report() const;

    /**
     * @brief What the last completed replay did, measured as it ran.
     * @return Time per node (this graph's and every body's, a loop body's summed over its
     *         iterations), bytes and calls per backing, and the most graph-managed memory held at
     *         once. Empty before the first replay; a replay that threw leaves the one before.
     *
     * Assembled when asked for, from counts the replay kept: nodes add their times as every
     * executor already records them, a backing counts its own reads and writes on whichever
     * thread runs them, and lifecycle nodes count what they allocate and free.
     * @see RunMetrics
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] RunMetrics const &last_run() const;

    /**
     * @brief The memory budget the last pass pipeline run on this graph planned against.
     * @return Its bytes (0 for none) when the pipeline named one with
     *         @ref PassManager::set_max_memory; empty when it planned against --einsums:max-memory.
     *
     * A replay is held to this budget, or to --einsums:max-memory when it is empty: the warning
     * that a replay held more than its budget, and @ref RunMetrics::budget_bytes, use it.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::optional<std::size_t> planned_memory_budget() const noexcept { return _replay.planned_budget(); }

    /// Record the budget a pass pipeline planned this graph against; PassManager::run calls it.
    void set_planned_memory_budget(std::optional<std::size_t> bytes) { _replay.set_planned_budget(bytes); }

    /**
     * @brief The bytes a replay holds from its start to its end that no lifecycle node of it
     *        allocates or frees.
     * @return The bytes of every tensor this graph and its bodies read or write that is in memory
     *         for the whole replay: the caller's tensors, and any intermediate given storage
     *         outside a Materialize node. Each tensor once; views and tensors a Materialize or Free
     *         node manages are left out. A backed tensor is read and written through buffers
     *         those nodes manage, so its stored bytes are not counted.
     *
     * The other half of the program's memory beside @ref RunMetrics::peak_bytes, which counts
     * what the lifecycle nodes hold. Their sum is what the budget check compares with
     * --einsums:max-memory.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::uint64_t resident_bytes() const;

    /**
     * @brief Attach @p observer to every replay of this graph and of every body under it.
     * @param[in] observer What hears the replays; null detaches the one attached.
     *
     * The observer belongs to the graph's tree, so attaching it to a body attaches it to the
     * graph that holds the body too. Attach between replays, not during one.
     * @see ExecutionObserver
     * @see EventLog
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void set_observer(std::shared_ptr<ExecutionObserver> observer) {
        _replay.run_context()->set_observer(std::move(observer));
    }

    /// @brief The run context this graph and its bodies share.
    /// @return The context, never null.
    [[nodiscard]] std::shared_ptr<detail::RunContext> const &run_context() const noexcept { return _replay.run_context(); }

    /**
     * @brief The block this graph's planned intermediates are placed in.
     *
     * A Materialize whose @ref AllocDescriptor carries an arena offset attaches its tensor here
     * rather than allocating it, which is what lets its executor be built again from the node.
     * @return The arena, or null when no memory plan was applied to this graph.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::shared_ptr<detail::ArenaBlock> const &arena() const noexcept { return _replay.arena(); }

    /**
     * @brief Hold @p arena as the block this graph's planned intermediates are placed in.
     *
     * Executors built against an earlier arena keep that one alive until they are rebuilt.
     * @param[in] arena The block, or null to drop the plan's.
     * @versionadded{2.0.0}
     */
    void set_arena(std::shared_ptr<detail::ArenaBlock> arena) noexcept { _replay.set_arena(std::move(arena)); }

    /**
     * @brief Sort nodes in topological order based on data dependencies.
     *
     * Uses Kahn's algorithm. Edges are inferred from tensor IDs:
     * if node A writes tensor T and node B reads tensor T (with A before B
     * in the original order), then A must execute before B.
     *
     * @throws std::runtime_error If a dependency cycle is detected.
     */
    void topological_sort();

    /**
     * @brief Throw if any execution level holds two nodes that touch overlapping storage.
     *
     * The invariant a level-scheduling executor runs on: everything in one
     * level is launched together, so nothing in one level may conflict. A
     * violation is not a slow schedule, it is a data race that changes the
     * answer from run to run while every serial replay stays correct.
     *
     * **Deliberately does not share the hazard scan's alias resolution.** This
     * exists because a scan whose owner lookup silently truncated put two
     * accesses to one buffer under different owners, found no conflict, and
     * let the executor run them together; a checker that resolved owners the
     * same way would have agreed with it. So storage is grouped here by
     * recomputed byte-span overlap, and element-level disjointness is derived
     * fresh from each handle's pointer and strides rather than read off the
     * `aliases` link.
     *
     * Conservative where it cannot prove disjointness, so it can report a
     * conflict that is not one; it never misses a real one. That is the right
     * direction for a debug check, and the reason it is not on in release
     * builds.
     *
     * One exception to "everything an output names is written": a `View` node
     * writes its slice handle's dims, strides and data pointer, not the
     * parent's elements, so it is modeled as a READER of the region it
     * describes plus a writer of that handle. Two views of one buffer are
     * therefore independent however their slices overlap, while a node that
     * uses the slice, or a second node binding the same handle, still
     * conflicts with the bind.
     *
     * Scope: it checks LEVELS, so it covers the level schedulers exactly.
     * Two nodes the dataflow executor may still overlap can sit in different
     * levels, so a clean run here is not a proof for that executor.
     *
     * @throws std::runtime_error naming both nodes and the storage they share.
     *
     * @versionadded{2.0.0}
     */
    void verify_level_independence() const;

    /**
     * @brief Export the graph in GraphViz DOT format.
     *
     * Tensor nodes are drawn as rectangles, operation nodes as ellipses.
     * Edges show data flow from tensors to operations and back.
     *
     * @param[out] os Output stream to write DOT content to.
     *
     * @code
     * std::ofstream f("graph.dot");
     * graph.print_dot(f);
     * // Then: dot -Tpng graph.dot -o graph.png
     * @endcode
     */
    void print_dot(std::ostream &os) const;

    /**
     * @brief Print a human-readable summary of the graph.
     *
     * Lists all nodes with their operation kind, label, and input/output tensor names.
     *
     * @param[out] os Output stream.
     */
    void print_summary(std::ostream &os) const;

    /// @brief The GraphViz text @ref print_dot writes, as a string.
    /// @return The DOT source.
    /// @versionadded{2.0.0}
    APIARY_EXPOSE [[nodiscard]] std::string to_dot() const;

    /// @brief The summary @ref print_summary writes, as a string.
    /// @return The summary text.
    /// @versionadded{2.0.0}
    APIARY_EXPOSE [[nodiscard]] std::string summary() const;

    /**
     * @brief Serialize the graph structure as a JSON string.
     *
     * Produces a JSON object with:
     * - "name": graph name
     * - "tensors": array of {id, name, rank, dims, element_size, dtype, is_intermediate}
     * - "nodes": array of {id, kind, label, inputs, outputs, timing_ms}
     * - "edges": array of {from_node, to_node, tensor_id} (data dependency edges)
     *
     * Used by the profile viewer to render an interactive node graph.
     * Can be called at any point, edges are computed on-the-fly from node
     * inputs/outputs, so this works both before and after execute().
     *
     * @return JSON string representation of the graph structure.
     */
    APIARY_EXPOSE [[nodiscard]] std::string to_json() const;

    /**
     * @brief The nodes that stand between this graph and being saved, with the reason for each.
     *
     * A graph can be written to a file only when every node can be rebuilt from
     * ``(kind, dtype, rank, descriptor, operand ids)`` - see
     * @ref build_executor. Conversion is per op kind and deliberately
     * incremental, so "can this graph be saved" has an actionable answer rather
     * than a boolean: this names each node that cannot, by id and label, and
     * says what blocks it.
     *
     * @return One entry per blocking node, in node order, a control-flow node's
     *         own verdict immediately before its body's. Empty means the graph
     *         and everything below it is fully reconstructible.
     *
     * @note Recursive: a ``Loop`` body and each ``Conditional`` branch is a
     *       separate sub-graph and is descended into, with
     *       @ref SerializabilityBlocker::subgraph_path naming the path that
     *       reaches each blocker. The earlier flat version was justified by
     *       Loop and Conditional always blocking on their own closure-shaped
     *       predicates, which made a body unreachable-but-unreported an
     *       impossibility. Making both predicates data (@ref PredExpr
     *       and @ref BoundExpr), so a clean control-flow node over a body full
     *       of closures now reports clean, and the justification is gone.
     *
     * @see reconstruction_blocker for the per-node verdict.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<SerializabilityBlocker> serializability_report() const;

    /**
     * @brief A hash of this graph's STRUCTURE, and of nothing else.
     *
     * The digest of the canonical IR bytes with the provenance block removed:
     * schema version, graph name, manifest, index spaces, parameters, gate-flag
     * arrays, tensors, slot redirects and nodes. Two captures of the same
     * program hash equal however they were produced and whoever wrote them; any
     * structural difference - a changed prefactor, a reordered node, a renamed
     * slot - changes the hash.
     *
     * @return The digest.
     * @throws std::invalid_argument When the graph cannot be written at all
     *         (see @ref serializability_report), because a structure that has no
     *         canonical form has no hash either. The message carries the report.
     *
     * @note Provenance-independent BY CONSTRUCTION rather than by convention:
     *       the hash is taken over the same object the writer emits, minus one
     *       key, so a field can only enter the hash domain by being put in the
     *       structure sections.
     * @see save_graph
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::uint64_t content_hash() const;

    // ── Named gate-flag arrays ──────────────────────────────────────────────

    /**
     * @brief Give a @ref GateFlags array a name this graph can refer to it by.
     *
     * A @ref PredExpr::FlagTest holds the shared buffer itself and nothing else,
     * which is exactly right at run time and unwritable to a file: a
     * ``shared_ptr`` has no identity that survives a restart. Naming the array
     * is the minimal thing that gives it one, and it is a GRAPH-level table
     * rather than a field on the predicate so that many conditionals gating on
     * one array record one name between them.
     *
     * An unnamed array is fully legal and simply cannot be saved:
     * @ref save_graph refuses such a node, naming it and pointing here.
     *
     * @param[in] name  The name. Must not be empty.
     * @param[in] flags The array to name. Shared, not copied.
     *
     * @throws std::invalid_argument If @p name is empty, if @p name is already
     *         bound to a DIFFERENT array, or if @p flags is already registered
     *         under a different name. Both directions have to be unique for the
     *         name to identify the array in a saved file.
     * @versionadded{2.0.0}
     */
    void name_gate_flags(std::string name, GateFlags const &flags) { name_gate_flags(std::move(name), flags.buffer()); }

    /**
     * @brief Name a gate-flag array given its shared buffer directly.
     * @param[in] name   The name; see ``name_gate_flags(std::string, GateFlags const &)``.
     * @param[in] buffer The array to name.
     * @versionadded{2.0.0}
     */
    void name_gate_flags(std::string name, std::shared_ptr<std::vector<std::uint8_t>> buffer);

    /**
     * @brief Every named gate-flag array, in name order.
     * @return The (name, buffer) pairs. Read by the serializer, and by a caller
     *         enumerating what a loaded graph expects to be told.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::vector<std::pair<std::string, std::shared_ptr<std::vector<std::uint8_t>>>> const &named_gate_flags() const noexcept;

    /**
     * @brief The name @p buffer was registered under.
     * @param[in] buffer The array to look up.
     * @return The name, or an empty string when the array is unnamed.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::string gate_flag_name(std::shared_ptr<std::vector<std::uint8_t>> const &buffer) const;

    /**
     * @brief The named gate-flag array, as a handle a caller can write through.
     * @param[in] name The name it was registered under.
     * @return A handle sharing the graph's buffer, so a write reaches the nodes
     *         that gate on it.
     * @throws std::invalid_argument When no array carries that name; the message
     *         lists the names that do.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] GateFlags gate_flags(std::string_view name) const;

    APIARY_EXPOSE APIARY_GETTER("name") [[nodiscard]] std::string const &name() const { return _name; } ///< Graph name.

    /// Hand a custom cleanup function to the graph. Used by capture-time
    /// helpers (e.g., ``cg::view``) that allocate auxiliary objects on the
    /// heap whose lifetime must match the graph's. The deleter runs when
    /// the graph is destroyed.
    void adopt(std::function<void()> deleter);

    /// Take ownership of @p object for the graph's lifetime and return it. Unlike a raw ``new``
    /// followed by @ref adopt, nothing can leak between the allocation and the hand-over.
    template <typename T>
    T *own(std::unique_ptr<T> object) {
        std::shared_ptr<T> shared(std::move(object));
        T *const           raw = shared.get();
        adopt([shared = std::move(shared)]() mutable { shared.reset(); });
        return raw;
    }

    /// The @ref ParamTable used by the View executor and ``BoundExpr::Param``
    /// resolution. A pipeline hands its own table to each stage graph at
    /// construction; a standalone graph starts with an empty table of its own.
    /// Write a parameter through the table this returns.
    ///
    /// A loop body, a conditional branch and a setup body are scopes of the
    /// graph that holds them, not separate ones: each is created holding this
    /// graph's table.
    [[nodiscard]] std::shared_ptr<ParamTable> const &params_ptr() const { return _param_store.table(); }
    [[nodiscard]] int                                stage_index() const { return _stage_index; }
    [[nodiscard]] std::string const                 &pipeline_name() const { return _pipeline_name; }
    [[nodiscard]] std::string const                 &workspace_name() const { return _workspace_name; }
    [[nodiscard]] std::string const                 &stage_name() const { return _stage_name; }
    [[nodiscard]] std::string const                 &stage_type() const { return _stage_type; }
    /// @brief The nodes, in schedule order. A pass changes them through @ref edit,
    ///        @ref set_schedule and the node-set functions, which keep what follows from a change in step.
    [[nodiscard]] std::vector<Node> const &nodes() const { return _node_list.nodes(); }

    /**
     * @brief Make every node's input list follow the destination rule (see DestinationRead.hpp),
     *        in this graph and every descendant.
     *
     * The graph loader calls it on the lists a file gives. A pass needs no such repair: a
     * @ref edit lists the destination again as it commits, and @ref insert_node_groups lists
     * it for each node it splices in.
     *
     * @return True when any node's inputs changed.
     */
    bool                               sync_destination_inputs();
    APIARY_EXPOSE [[nodiscard]] size_t num_nodes() const { return _node_list.nodes().size(); }    ///< Number of operation nodes.
    APIARY_EXPOSE [[nodiscard]] size_t num_tensors() const { return _registry.handles().size(); } ///< Number of registered tensors.

    /**
     * @brief Drop nodes flagged for removal, preserving the survivors' order.
     *
     * @p remove is indexed by node position: position @c i is erased when
     * @c i < remove.size() && remove[i]. Indices at or past @c remove.size()
     * are always kept, so a caller may size the mask to a prefix (e.g. only the
     * pre-existing nodes before it appended new ones) and keep the tail.
     *
     * Encapsulates the "rebuild a filtered node vector" idiom shared by the
     * mutating passes. It does NOT resort or touch the sortedness flags: erasing
     * while preserving order keeps an existing valid topological order valid, so
     * a pass that only removed nodes should follow with mark_sorted(), while a
     * pass that also appended nodes should follow with topological_sort().
     *
     * @return The number of nodes removed.
     */
    size_t erase_nodes(std::vector<bool> const &remove);

    /**
     * @brief Change the fields of the node at @p index, and everything that has to follow.
     *
     * @p change gets the node's fields through a @ref NodeEdit. When it returns, the edit
     * commits. First the destination is listed as the node's trailing input exactly when the
     * node reads it, as @ref sync_destination_input keeps it. Then the node gets its executor:
     * a no-op once folded; else the one its pass wrote, which an edit that changed what the node
     * reads or writes, or its descriptor, must have given anew; else the one @ref build_executor derives from the
     * node's fields, so a repointed operand is the one the replay reads. Its pre-run hooks go
     * ahead of that executor, and ahead of its asynchronous start phase when it has one, and its
     * CPU fallback, when placement gave it one, becomes the new executor. Last, the graph's
     * analysis version moves, so @ref usage and the schedule are rebuilt.
     *
     * If @p change throws, or the commit refuses the edit, the node is left as it was.
     *
     * @param[in] index  The node's position in this graph.
     * @param[in] change What to change.
     * @throws std::out_of_range If there is no node at @p index.
     * @throws std::logic_error If @p change assigned the executor directly, or changed the
     *         target other than through @ref NodeEdit::place_on, or changed the operands or the
     *         descriptor of a node whose pass wrote its executor without giving a new one (a
     *         descriptor type without ``operator==`` cannot tell, and is let through), or the node has no
     *         executor the builder can make and none was given.
     * @versionadded{2.0.0}
     */
    void edit(std::size_t index, std::function<void(NodeEdit &)> const &change);

    /**
     * @brief Set how a replay runs the node at @p index: its width, admission priority and stream.
     *
     * Unlike @ref edit, this rebuilds nothing and leaves the analysis version alone: no executor
     * is built from these fields and no analysis reads them, and a planner that tries a plan per
     * replay sets them on every node each time.
     * @param[in] index    The node's position in this graph.
     * @param[in] schedule The fields to give it; @ref schedule_of reads the ones it has.
     * @throws std::out_of_range If there is no node at @p index.
     * @versionadded{2.0.0}
     */
    void set_schedule(std::size_t index, NodeSchedule const &schedule);

    /**
     * @brief Record which places the node at @p index can run on.
     *
     * Like @ref set_schedule this rebuilds nothing: the set is a fact about this machine that no
     * executor is built from and no analysis reads.
     * @param[in] index    The node's position in this graph.
     * @param[in] eligible The places to record; see @ref Node::eligible.
     * @throws std::out_of_range If there is no node at @p index.
     * @versionadded{2.0.0}
     */
    void set_eligible(std::size_t index, EligiblePlaces const &eligible);

    /**
     * @brief Put the nodes in a new order: position @c k takes the node that was at @c order[k].
     *
     * The caller vouches that the order respects every dependency, as @ref mark_sorted has it
     * do; the node set is unchanged, so @ref structure_version does not move, and the analysis
     * version does, since every position-keyed answer may have changed.
     * @param[in] order A permutation of the node positions.
     * @throws std::invalid_argument If @p order is not a permutation of ``0 .. num_nodes() - 1``.
     * @versionadded{2.0.0}
     */
    void reorder(std::span<std::size_t const> order);

    /**
     * @brief Move the node at @p from to position @p to, keeping every other node's order.
     *
     * The caller vouches for the new order as for @ref reorder.
     * @param[in] from The node's position now.
     * @param[in] to   Its position after the move.
     * @throws std::out_of_range If either position is past the last node.
     * @versionadded{2.0.0}
     */
    void move_node(std::size_t from, std::size_t to);

    /**
     * @brief Move nodes out of a body of one of this graph's nodes, to @p position in this graph.
     *
     * The nodes keep their order. Each tensor a moved node names is given this graph's id for it,
     * found or registered by the tensor's storage as @ref find_or_register_tensor_ptr does, so a
     * moved node is ordered against every node here that touches the same buffer. A node the
     * builder can make gets its executor rebuilt against those ids, so it reaches its operands
     * through this graph's slots; one whose pass wrote its executor keeps it, with a pre-run hook
     * that re-seats the body's slots for the tensors it names, which is where its executor reaches
     * them. A deferred intermediate the body declared moves out with the nodes: this graph's
     * handle becomes its declaration and the body's a stand-in for it, as for any tensor a body
     * borrows from its parent.
     *
     * The caller vouches that @p position comes after everything the moved nodes read and before
     * everything that reads what they write, as @ref reorder has it vouch for an order; anything
     * a pass adds to state that, such as the body's node now reading a moved output, is an
     * ordinary @ref edit.
     *
     * @param[in] child    The body, held by one of this graph's nodes.
     * @param[in] picks    The positions in @p child to move, ascending.
     * @param[in] position Where the first of them goes in this graph.
     * @return The moved nodes' positions in this graph, in order.
     * @throws std::invalid_argument If @p child is not a body of this graph's nodes, @p picks is
     *         not ascending within @p child, or @p position is past the end of this graph.
     * @throws std::logic_error If a moved node has no executor the builder can make and none its
     *         pass gave; neither graph is changed.
     * @versionadded{2.0.0}
     */
    std::vector<std::size_t> hoist(Graph &child, std::span<std::size_t const> picks, std::size_t position);

    /**
     * @brief Splice groups of nodes into the list. Each entry inserts its nodes
     *        immediately BEFORE index @c first in the current numbering.
     *
     * The counterpart to erase_nodes for the passes that build new nodes and
     * insert them at chosen positions. Applied in descending-position order
     * internally so earlier indices stay valid while later ones are spliced, so
     * callers pass positions in the ORIGINAL numbering and need not track shifts.
     * An "insert after node k" is expressed as position ``k+1``. Empty groups are
     * skipped. Marks the graph sorted (the caller vouches for the chosen order).
     * Each inserted node's inputs are brought to the destination rule of
     * DestinationRead.hpp: the destination is listed as the trailing input
     * exactly when the node reads it.
     */
    void insert_node_groups(std::vector<std::pair<std::size_t, std::vector<Node>>> groups);

    /**
     * @brief Erase the flagged nodes and splice @p inserts into the gaps they leave.
     *
     * The rewrite every reassociating pass performs: it walks the ORIGINAL node
     * list, marks the nodes it subsumes in @p remove, and records replacement
     * groups against the positions it saw them at. Both are expressed in the
     * pre-erase numbering, which is the only numbering a pass that has not
     * mutated anything yet can speak. This does the translation once:
     *
     *   - @p remove is applied by @ref erase_nodes (positions at or past its
     *     end are kept, so a mask sized to a prefix keeps the tail; a caller
     *     that appended Alloc nodes while planning relies on that),
     *   - each insert position is shifted down by the number of erased nodes
     *     BELOW it, and
     *   - the shifted groups go through @ref insert_node_groups, which splices
     *     each one immediately before its position.
     *
     * The consequence worth stating once, because every caller depends on it:
     * when a group's own position IS erased, the shifted position lands exactly
     * where that node used to be, so the replacements take its place. When the
     * position is NOT erased (a pass that leaves a consumer standing and only
     * builds an operand for it), the shifted position still names that same
     * node, so the group lands directly ahead of it.
     *
     * Leaves the graph marked sorted, as @ref insert_node_groups does. A caller
     * that appended nodes out of order should follow with @ref topological_sort.
     *
     * @param[in] remove  Removal mask in the pre-erase numbering.
     * @param[in] inserts (pre-erase position, nodes to splice before it) pairs.
     * @return The number of nodes erased.
     * @versionadded{2.0.0}
     */
    size_t replace_nodes(std::vector<bool> const &remove, std::vector<std::pair<std::size_t, std::vector<Node>>> inserts);

    /// Read-only access to the tensor registry (TensorId → TensorHandle map).
    /// @brief Durable slot redirects, child id to the terminal id its slot resolves to.
    /// @return The map, empty on a graph no merge has rewritten.
    ///
    /// Read by the serializer. A redirect is not a derived cache: CSE merges a
    /// duplicate by repointing the loser's SLOT and deliberately leaves the node
    /// dataflow naming the loser, so this map is the only record that such a node
    /// must read the winner's buffer.
    /// @see redirect_slot
    /// @versionadded{2.0.0}
    [[nodiscard]] std::unordered_map<TensorId, TensorId> const &slot_redirects() const noexcept { return _registry.redirects(); }

    /// The tensor registry, read-only; see @ref tensor.
    [[nodiscard]] std::unordered_map<TensorId, TensorHandle> const &tensors_map() const { return _registry.handles(); }

    /**
     * @brief Invoke @p visitor on each immediate child sub-graph.
     *
     * Walks this graph's nodes and, for every control-flow node, hands the
     * visitor a mutable reference to each owned sub-graph:
     *   - ``OpKind::Loop``         → ``LoopDescriptor::body``
     *   - ``OpKind::Conditional``  → ``ConditionalDescriptor::then_branch`` and
     *                                ``else_branch`` (when non-null)
     *   - ``OpKind::Setup``        → ``SetupDescriptor::body``
     *
     * Does not recurse into nested control flow, visitor must do its own
     * descent if it wants the whole sub-tree. The order of visits is the node
     * order in the parent graph (with then-branch visited before else-branch
     * for conditional nodes).
     *
     * Used by optimization passes that need to look inside or run on
     * sub-graphs. PassManager::run() calls this when a pass overrides
     * ``OptimizerPass::recurse_into_subgraphs()`` to true.
     *
     * @param[in] visitor       Called once per sub-graph.
     * @param[in] include_setup False to leave Setup bodies out.
     */
    void for_each_subgraph(std::function<void(Graph &)> const &visitor, bool include_setup = true);

    /**
     * @brief Call @p visitor on each body of the node at @p index, as @ref for_each_subgraph
     *        does for every node.
     *
     * The bodies are found before the first visit, so a visitor that adds or moves nodes of this
     * graph cannot leave the walk reading a moved descriptor.
     * @param[in] index         The node's position in this graph.
     * @param[in] visitor       Called once per body.
     * @param[in] include_setup False to leave a Setup body out.
     * @throws std::out_of_range If there is no node at @p index.
     * @versionadded{2.0.0}
     */
    void for_each_child(std::size_t index, std::function<void(Graph &)> const &visitor, bool include_setup = true);

    /// Const overload of @ref for_each_subgraph. Visitor sees ``Graph const &``.
    void for_each_subgraph(std::function<void(Graph const &)> const &visitor) const;

    /**
     * @brief Call @p visitor on every graph nested under this one, at any depth, parents first.
     *
     * The recursive form of @ref for_each_subgraph, which visits one level. This graph itself is
     * not visited.
     *
     * @param[in] visitor Called once per descendant graph.
     */
    void for_each_descendant(std::function<void(Graph &)> const &visitor);

    /// Const overload of @ref for_each_descendant. Visitor sees ``Graph const &``.
    void for_each_descendant(std::function<void(Graph const &)> const &visitor) const;

    /**
     * @brief Re-read the symmetry each tensor declares, in this graph and every graph under it.
     *
     * A handle copies its tensor's symmetry when the tensor is registered, and a tensor the graph
     * declared is registered by the declaration, so a symmetry set on it afterwards would never be
     * seen. Every pass pipeline calls this before its first pass. A tensor that declares a
     * symmetry replaces its handle's; one that declares none leaves the handle's alone, since a
     * pass may have inferred it.
     */
    void refresh_declared_symmetry();

    /**
     * @brief Collect the underlying tensor pointers referenced anywhere in
     *        this graph's descendant sub-graphs.
     *
     * Walks every loop body / conditional branch (recursively) and inserts
     * each referenced tensor's ``TensorHandle::tensor_ptr`` into @p out.
     * Does not include this graph's own node references, only its
     * descendants'.
     *
     * Why pointers, not TensorIds: each Graph assigns its own TensorIds, so
     * the same underlying tensor used in a parent and in a nested body has
     * *different* ids in each map. The ``tensor_ptr`` is the stable identity
     * across graphs.
     *
     * Used by passes that must treat a tensor consumed only by a nested
     * control-flow body as live, e.g. DeadNodeElimination, which would
     * otherwise eliminate the producer of a tensor that only a nested loop
     * reads (a Loop node does not list its body's tensor reads as inputs).
     *
     * @param[in,out] out Set the referenced pointers are inserted into. Existing entries are kept.
     * @param[out] saw_unresolved Set to true (never cleared) when some reference in the
     * subtree could not be resolved to a pointer, because the sub-graph's map has no entry
     * for that id or the handle is an unattached shell. Such a reference contributes
     * nothing to @p out, so a caller reading @p out alone cannot tell "not referenced"
     * from "could not tell". That distinction is harmless where a missed entry costs a
     * missed rewrite, and unsafe where it would let two live buffers share storage, so a
     * caller in the second group passes this and declines when it comes back true.
     */
    void collect_subtree_referenced_ptrs(std::unordered_set<void const *> &out, bool *saw_unresolved = nullptr) const;

    /**
     * @brief Effective (scheduling) inputs/outputs of a node.
     *
     * For ordinary nodes this is just ``{node.inputs, node.outputs}``. For a
     * Loop or Conditional node, whose declared input/output lists are empty
     * because the body/branches are captured after the node is created, this
     * augments them with the tensors the *subtree* reads (→ inputs) and writes
     * (→ outputs), mapped from the subtree's buffer pointers back to this
     * graph's TensorIds. A Setup node carries those lists on itself (see
     * @ref refresh_setup_io), and the augmentation is then a no-op that agrees
     * with them rather than a second source for them.
     *
     * Schedulers (``topological_sort`` and the Reorder pass) must use this
     * instead of the raw node lists, or a control-flow node has no dependency
     * edges and can be floated past a producer/consumer of a tensor its body
     * touches: silently reordering it relative to surrounding ops. The node's
     * own lists are left untouched so structural passes (e.g. DeadNodeElimination)
     * still see control-flow nodes as having no SSA outputs.
     *
     * Not const: a buffer used *only* inside sub-graphs has no TensorId in this
     * (parent) graph, so it would be dropped from the mapping and two
     * control-flow nodes touching the same such buffer would get no edge between
     * them. To give those buffers a stable shared id this registers a handle for
     * them in the parent on first sight (idempotent; the orphan handle is
     * harmless: no parent node references it).
     */
    std::pair<std::vector<TensorId>, std::vector<TensorId>> effective_io(Node const &node);

    /**
     * @brief The buffers a control-flow node's subtree reads and writes, as ids of THIS graph.
     *
     * The subtree half of @ref effective_io, factored out because @ref refresh_setup_io needs
     * the same answer and two derivations of one relation disagreeing is this module's
     * signature bug. Not const for the reason @ref effective_io is not: a buffer named only
     * inside a body gets a parent handle minted for it on first sight.
     */
    std::pair<std::vector<TensorId>, std::vector<TensorId>> subtree_io(Node const &node);

    /// The storage a control-flow node's subtree reads and writes, before any of it is given an
    /// id in this graph: one representative handle per buffer pointer, view aliases resolved,
    /// lifecycle nodes left out, and a View's output not counted as a write.
    struct SubtreeBuffers {
        std::set<void const *>                         reads;
        std::set<void const *>                         writes;
        std::unordered_map<void const *, TensorHandle> handles; ///< A representative handle per pointer.
    };

    /**
     * @brief The read-only half of @ref subtree_io: the buffer pointers the subtree touches.
     *
     * @ref subtree_io maps these to ids of this graph and mints an id for a buffer only the
     * subtree names. A reader that may not change the graph (the JSON snapshot, which the
     * profiler's server thread takes) looks them up with @ref find_tensor_id_by_ptr instead,
     * which finds every buffer once the graph has been sorted, since the sort mints them.
     */
    [[nodiscard]] SubtreeBuffers subtree_buffers(Node const &node) const;

    /**
     * @brief Write each Setup node's own input/output lists from what its body touches.
     *
     * A setup node is an ordinary node for the sort, for @ref UsageAnalysis and for
     * @ref passes::Reorder: its outputs are the parent tensors its body writes (the fitted
     * factors, the records' tensors) and its inputs the parent tensors its body reads (the
     * fit copy of a tagged tensor, the collocation matrices, the metric). Carrying them means
     * every rule that asks "which node produces this buffer" gets the setup by the ordinary
     * answer instead of by a special case, which is what four position-based bugs in
     * @ref passes::Materialization came down to.
     *
     * The lists are DERIVED and refreshed rather than fixed at construction, because a body is
     * captured after @ref add_setup returns and a pass may emit into one at any point: there
     * is no moment at which they could be final. This is called at the declaration points that
     * already say the node list may have moved (@ref topological_sort, each pass in
     * @ref PassManager::run) and after the capturing @ref add_setup overload closes its guard.
     * Rewriting a list is itself a node edit, so a call that changes one declares it
     * (@ref analysis_version moves and cached analyses rebuild); a call that changes nothing
     * declares nothing. It is idempotent and costs a walk of the setup bodies.
     *
     * A Loop or Conditional node is deliberately left alone. Its body runs a variable number
     * of times against its neighbours, so a pass reading its outputs as "produced once, here"
     * would be reading something false; a setup body runs at most once per bound problem,
     * which is exactly what an ordinary node's outputs mean.
     */
    void refresh_setup_io();

    /// Memoization store for effective_io_cached(). Keyed by NodeId so
    /// entries stay valid across in-sort node moves. Scoped to a single
    /// topological_sort() call: control-flow subtree I/O changes when passes
    /// move nodes across loop-body boundaries, so it must not persist.
    using EffectiveIoCache = std::unordered_map<NodeId, std::pair<std::vector<TensorId>, std::vector<TensorId>>>;

    /// See EffectiveIoCache. Span-returning fast path used by the hazard
    /// scans and UsageAnalysis: ordinary nodes view their own I/O lists (no
    /// copies), control-flow nodes memoize the subtree walk in @p cache.
    std::pair<std::span<TensorId const>, std::span<TensorId const>> effective_io_cached(Node const &node, EffectiveIoCache &cache);

    /**
     * @brief The tensor whose storage @p id actually reads and writes.
     *
     * Two relations make one buffer answer to several ids: a view names its parent
     * (``resolve_alias``, private), and a slot redirect sends a merged-away tensor to the survivor's
     * storage (@ref redirect_slot). This follows both, alternately, until neither moves, so every
     * id over one buffer answers the same. Any question of the form "is this the same data",
     * "who else writes this" or "who reads this before I change it" is a question about buffers
     * and asks this; following views alone misses a redirect, which is how a pass counted one
     * reader of a tensor two nodes read and fused a transpose into a caller's input.
     *
     * @param[in] id A tensor id of this graph.
     * @return The id of the tensor that owns @p id's storage, or @p id itself.
     */
    [[nodiscard]] TensorId buffer_of(TensorId id) const;

    /// Access dependency info (populated by topological_sort()).
    [[nodiscard]] DependencyInfo const &dependencies() const { return _node_list.deps(); }

    /**
     * @brief How many hazard edges the schedule holds, and how wide its levels are.
     *
     * The two structural numbers a change to the dependence machinery moves:
     * an access that cannot be described precisely widens to its whole buffer
     * and picks up edges against every other access to it, and those edges are
     * what cost a level scheduler its width. Both are deterministic, so they
     * are what a test about ordering should assert - and what a measurement of
     * ordering should report - rather than a wall clock or an energy.
     *
     * Both build the schedule if it is stale, exactly as ``execute()`` would,
     * and so may reorder nodes into a topological order.
     *
     * @return @ref schedule_edge_count the number of dependency edges;
     *         @ref schedule_level_sizes the size of each level in order.
     *
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] size_t schedule_edge_count();

    /// @copydoc schedule_edge_count
    APIARY_EXPOSE [[nodiscard]] std::vector<size_t> schedule_level_sizes();

    /**
     * @brief Hazard edges that nothing about the storage justifies.
     *
     * @ref verify_level_independence asks whether an edge is MISSING, and every alias defect this
     * module has shipped was found by it or by a race. The opposite direction has no detector at
     * all, and it is the direction an over-conservative alias relation fails in: merging two
     * unrelated tensors into one root costs a level scheduler its width and moves no number, so no
     * differential oracle can see it. The deferred-parent merge cost every hazard between the two
     * parents and was invisible for exactly that reason.
     *
     * The justification is derived WITHOUT consulting @ref TensorHandle::aliases, which is the
     * relation under test. Two tensors may share memory when they are the same tensor, when one is
     * reachable from the other through the graph's own ``View`` nodes, or when both have a known
     * byte span and the spans overlap. A pair with none of those and no shared parameter name has
     * no reason to be ordered.
     *
     * A tensor with no address is therefore related to another only structurally, which is what
     * makes this see the deferred case: two deferred parents have no spans, so an edge between
     * their writers can only come from an alias link that should not exist.
     *
     * Builds the schedule if it is stale, exactly as @ref schedule_edge_count does.
     *
     * @return One line per unjustified edge, naming both nodes; empty when the edge set is minimal.
     *
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<std::string> unjustified_hazard_edges();

    /**
     * @brief Mark the graph as topologically sorted.
     *
     * Called by optimization passes that produce a valid topological ordering
     * (e.g., Reorder) to prevent execute() from re-sorting.
     */
    void mark_sorted();

    /**
     * @brief Cached reader/writer/liveness index for the current node order.
     *
     * Rebuilt lazily when a mutation-declaration point (add_node,
     * mark_sorted, topological_sort, rebind) has been hit since the last
     * build, with a node-count defense for undeclared mutations (same
     * contract as DependencyInfo). A control-flow node's entries come from
     * its bodies, so a declared edit in any graph below this one rebuilds it
     * too (@ref subtree_stamp). Do NOT hold the reference across graph
     * mutations.
     */
    [[nodiscard]] UsageAnalysis const &usage();

    /// Mutation counter, bumped at every mutation-declaration point (add_node,
    /// mark_sorted, topological_sort, rebind). Anything caching a derived
    /// property of the node list - UsageAnalysis, an executor's per-node
    /// scratch - can stamp itself with this and rebuild when it goes stale.
    [[nodiscard]] std::uint64_t analysis_version() const { return _node_list.analysis_version(); }

    /**
     * @brief Counter of changes to the NODE SET, distinct from @ref analysis_version.
     *
     * Bumped when a node is added, removed or spliced in - the mutations that
     * make a downstream plan describe a graph that no longer exists. NOT bumped
     * by a reorder, by an annotation write (``annotate_spaces``, symmetry
     * inference), by @ref rebind, or by ``execute()``: those change values,
     * metadata or ordering, and a plan built over the node set survives them.
     *
     * @ref analysis_version cannot serve this role. It bumps at every
     * mutation-DECLARATION point, ``mark_sorted()`` included, so it cannot tell
     * a structural rewrite from a pass that merely re-sorted or refreshed a
     * cache - and that is exactly the distinction the phase rule needs. The two
     * live side by side: ``analysis_version`` invalidates position-keyed caches,
     * ``structure_version`` invalidates *plans*.
     *
     * The two uses today:
     * - ``PassManager::run`` watches it around every pass and throws when an
     *   @ref PassPhase::Analysis or @ref PassPhase::Diagnostic pass moves it,
     *   which is "analysis never rewrites" enforced rather than documented.
     * - A structural pass moving it is the signal that the resource and tuning
     *   phases must re-run rather than patch their annotations through the
     *   rewrite, and that the analysis phase must re-run at the end.
     *
     * Sub-graph mutations bump the SUB-graph's counter, not the parent's; a
     * caller reasoning about a whole tree must walk it.
     */
    [[nodiscard]] std::uint64_t structure_version() const { return _node_list.structure_version(); }

    /**
     * @brief Declare that a direct mutation of @ref nodes changed the node set.
     *
     * @ref add_node, @ref erase_nodes and @ref insert_node_groups bump
     * @ref structure_version themselves. A pass that instead rebuilds the node
     * vector in place (the ``nodes = std::move(rebuilt)`` idiom several of them
     * use) bypasses all three and must say so here, or the counter under-reports
     * and a stale plan survives the rewrite that invalidated it.
     *
     * Idempotent in effect but not in value: call it once per rewrite, not once
     * per node. Only the fact that the counter moved is meaningful.
     */
    void note_structural_change() { note(Change::NodeSetChanged); }

    /**
     * @brief Record that a structural-algebraic pass rewrote this graph.
     *
     * The saved form is whatever the structural-algebraic phase produced, so "which passes
     * produced it" is the first question asked of a file whose numbers turn out wrong, and
     * until this existed nothing in the library could answer it: the provenance block took the
     * pass list from whoever called ``save_graph``, which is to say from someone who had to
     * remember.
     *
     * Called by @ref OptimizerPass::run for each pass in that phase that reports a modification,
     * whether a pipeline ran it or a caller did.
     * Order is the order they ran, and a pass that ran twice and changed something twice is
     * recorded once: the list says what shaped this graph, not how many times.
     *
     * Provenance is DATA. Nothing reads this back and acts on it - a load does not re-run a
     * named pass, and does not refuse a graph because of what is in here.
     *
     * @param[in] pass_name The pass that modified this graph.
     * @versionadded{2.0.0}
     */
    void note_structural_pass(std::string pass_name);

    /**
     * @brief The structural-algebraic passes that have rewritten this graph, in order.
     * @return The names, empty on a graph nothing has rewritten.
     *
     * Survives a save and a load, so a graph loaded from a file reports what shaped it before
     * it was written rather than starting blank.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<std::string> const &structural_passes() const noexcept {
        return _optimization.structural_passes();
    }

    /**
     * @brief Record that a structural-resource or tuning pass has changed this graph.
     *
     * Those phases decide for one machine and one memory budget (tiling, materialization,
     * frees, the arena, batching, the schedule), and a file holds only the algebraic form, so
     * @ref save_graph refuses a graph this list is not empty for. Recorded by @ref OptimizerPass::run,
     * so a pass run on its own leaves the same record as one a pipeline runs, and skipped for
     * a pass whose changes a save drops (@ref OptimizerPass::changes_saved_form).
     *
     * @param[in] pass_name The pass that modified this graph.
     * @versionadded{2.0.0}
     */
    void note_machine_dependent_pass(std::string pass_name);

    /**
     * @brief The structural-resource and tuning passes that have changed this graph, in order.
     * @return The names, empty on a graph only capture and the structural passes have shaped.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<std::string> const &machine_dependent_passes() const noexcept {
        return _optimization.machine_dependent_passes();
    }

    // ── The accuracy contract ───────────────────────────────────────────────

    /**
     * @brief Every lossy rewrite applied to this graph, in the order it was applied.
     * @return The records, empty on a graph nothing has approximated. An empty list is
     *         EXACT mode: a differential comparison against eager stays at bit equality.
     *
     * Saved with the structure and restored by a load, because a record says what the graph
     * now computes rather than how it runs. Unlike @ref structural_passes, which is
     * provenance and is read by nobody, these ARE acted on: a second lossy pass composes
     * against them, and a tolerance-aware comparison widens by them.
     * @see note_approximation
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<ApproximationRecord> const &approximations() const noexcept {
        return _optimization.approximations();
    }

    /**
     * @brief Record a lossy rewrite this graph has just had applied.
     *
     * @param[in] record What the rewrite was and what it cost. See @ref ApproximationRecord.
     * @throws std::invalid_argument With the reason, when @ref can_approximate refuses it.
     *         Throwing rather than returning a flag, because a pass reaching here has already
     *         rewritten the graph: a refusal at this point is a pass that did not ask first,
     *         and the graph it leaves behind is wrong in a way no return value would fix.
     *
     * A pass asks @ref can_approximate BEFORE it rewrites anything, and declines through
     * @ref OptimizerPass::approximate when the answer is no.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void note_approximation(ApproximationRecord record);

    /**
     * @brief Install a whole approximation history, unchecked, as a load does.
     *
     * @param[in] records The records the file carried, in the order they were applied.
     *
     * Not @ref note_approximation in a loop, deliberately. That would re-run
     * @ref can_approximate against whatever budget THIS process happens to have set, and a
     * record perfectly legal where it was applied would be refused here. A file is a
     * statement of what was already done, not a request to do it.
     * @versionadded{2.0.0}
     */
    void restore_approximations(std::vector<ApproximationRecord> records);

    /**
     * @brief Whether a pass may apply @p candidate, and why not when it may not.
     *
     * @param[in] candidate The rewrite a pass is about to apply.
     * @return An empty string when it may; otherwise the reason, phrased for a skip tally.
     *
     * Three ways the answer is no, and each is a real case rather than a guard against
     * nonsense input:
     *
     * - The bound is negative or not finite. A pass that cannot state its effect has not met
     *   the contract, whatever else it can do.
     * - The composed bound exceeds the declared budget for some output it names.
     * - A budget is set and a record of a DIFFERENT effect already covers an output this one
     *   names. Only under a budget: bounds of different kinds coexist happily otherwise, and
     *   the tolerance carries them on separate sides. What a budget adds is a claim to be a
     *   cap, and a cap that governs one kind of error while another goes uncounted is
     *   misleading in a way that saying so is not.
     *
     * A graph with no budget therefore refuses only the first case: adding a lossy pass to a
     * manager is the opt-in, and a budget is the further cap on what several may spend
     * together.
     *
     * What is NOT decided here is whether a pass's own error model still holds once
     * something else has perturbed its inputs. Only that pass knows; @ref approximations is
     * readable so it can look, and it declines through @ref OptimizerPass::approximate like
     * any other refusal.
     * @see set_accuracy_budget
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::string can_approximate(ApproximationRecord const &candidate) const;

    /**
     * @brief The composed bound already spent on one output.
     *
     * @param[in] effect The units to answer in. Records of other effects are not counted,
     *            because they do not convert.
     * @param[in] output The manifest name to ask about, or empty for the graph-wide worst
     *            case, which counts every record whatever it names.
     * @return The composed bound, 0 when nothing applies.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] double accuracy_spent(ApproximationEffect effect, std::string const &output = "") const;

    /**
     * @brief The comparison tolerance this graph's records imply for one output.
     *
     * @param[in] output The manifest name to ask about, or empty for the graph-wide worst case.
     * @return The relative and absolute halves. Both zero on a graph with no records, which
     *         is exact mode.
     *
     * The point of entry for Part 5.4's tolerance-aware differential mode, and the reason it
     * lives here rather than in the harness: composition is arithmetic with a correctness
     * argument behind it (see @ref compose_approximation), and a second implementation of it
     * in the test layer would be a second thing to get right.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] ApproximationTolerance approximation_tolerance(std::string const &output = "") const;

    /**
     * @brief Cap what lossy passes may spend on this graph, together.
     *
     * @param[in] effect The units the cap is stated in. A pass bounding itself in any other
     *            effect will decline rather than convert.
     * @param[in] value The largest composed bound any single output may carry.
     * @throws std::invalid_argument If @p value is negative or not finite.
     *
     * Not set by default, and the default is not zero: a lossy pass runs only because a
     * caller put it in a manager, and that is the opt-in. This is the second guard, for the
     * caller who wants several of them and a ceiling on what they cost together.
     * @see clear_accuracy_budget
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void set_accuracy_budget(ApproximationEffect effect, double value);

    /**
     * @brief Remove the cap, if one was set.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void clear_accuracy_budget();

    /**
     * @brief Whether a budget is set, and what it is.
     * @return The effect and value, or an empty optional when none is set.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::optional<std::pair<ApproximationEffect, double>> accuracy_budget() const noexcept { return _optimization.budget(); }

    /**
     * @brief The budget's value, for a caller that cannot hold an optional pair.
     * @return The cap, or a negative number when no budget is set.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE APIARY_GETTER("accuracy_budget_value") [[nodiscard]] double accuracy_budget_value() const noexcept;

    /**
     * @brief Threads the per-node widths on this graph were planned against.
     *
     * A width is chosen for one machine at one moment: the planner divides a
     * known number of threads between the nodes, so the same widths on a
     * different thread count are not a worse plan, they are a wrong one.
     * Recording the count the plan assumed lets @ref DataflowExecutor notice
     * and fall back to running every node at width 1.
     *
     * 0 means nothing recorded, which is what a hand-set width or an unplanned
     * graph looks like; those are honored as they are found. Deliberately not
     * serialized with the graph, for the same reason the widths are not.
     */
    APIARY_EXPOSE APIARY_GETTER("planned_thread_count") [[nodiscard]] unsigned planned_thread_count() const;

    /// Record the thread count the current widths were planned for.
    /// @see planned_thread_count
    void set_planned_thread_count(unsigned threads) { _thread_plan.record_planned_threads(threads); }

    /**
     * @brief Choose a thread width for every node, for this machine, now.
     *
     * Runs the @ref passes::ThreadPlanning heuristic standalone - no pipeline
     * needed, because widths touch no structure - and records the thread count
     * the plan assumed so @ref DataflowExecutor can notice a machine change and
     * fall back to width 1. Loop bodies and conditional branches are planned
     * too, each against the same thread count; the one process-wide width
     * budget composes them at run time.
     *
     * Only @ref DataflowExecutor acts on the result. Under the other executors
     * the graph behaves exactly as an unplanned one.
     *
     * @par Re-plan policy
     * A plan needs per-node serial times, and the honest ones are measured -
     * but a measurement is taken under whatever plan and whatever concurrency
     * produced it, so a plan computed FROM those timings and the plan they
     * were measured UNDER are never comparable on paper: the re-plan's own
     * estimate is polluted by the incumbent's schedule. (Concretely: co-run
     * contention inflates every sample, the inflated area bound swallows the
     * critical path, and a timings re-plan can then only ever narrow - it
     * un-widened measurably profitable plans in every DLPNO trial.) The one
     * comparator that settles it is the wall clock, so the re-plan is a
     * measured trial rather than a decree:
     * - A graph that has already replayed is planned from its recorded
     *   timings, and that plan is final.
     * - A graph that has never replayed is planned from the cost model.
     *   Replay 1 warms up and records timings, and a re-plan is computed from
     *   them when replay 2 starts, so a graph that is executed once never pays
     *   for one; if it chooses the same widths the trial ends there (keeping the
     *   re-plan's measured admission priorities). Otherwise replay 2 runs the
     *   re-planned widths, replay 3 runs the cold widths again - both
     *   steady-state - and the graph keeps whichever replay was faster, the
     *   incumbent unless the candidate clearly beat it. A trial the workload
     *   never finishes (fewer than three replays) leaves the cold plan in
     *   place.
     *
     * The consequence is deliberate and is the determinism contract: widths
     * move only inside the trial window, so from the fourth replay onward -
     * or from the first, with @p freeze - repeated replays at a fixed thread
     * count are bit-identical.
     *
     * @param freeze Plan now and never re-plan, even from the cold-start model.
     *               For workflows that want every replay bit-identical to the
     *               first, at the cost of model-quality widths.
     * @return True when at least one node was given a width above 1.
     *
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE bool plan_threads(bool freeze = false);

    /// Whether the thread plan is still inside its measured trial window: a
    /// re-plan is waiting for the next replay, or the trial replays
    /// are still being timed. False once the widths are final. @see plan_threads
    APIARY_EXPOSE APIARY_GETTER("thread_replan_armed") [[nodiscard]] bool thread_replan_armed() const;

    /**
     * @brief Give one node a thread width by hand.
     *
     * For measuring a plan rather than making one: replay a graph with a node at each width in
     * turn and read what it cost from @ref last_run, which is how a planner's choice is checked
     * against the machine. The width is taken as given. None of the planner's vetoes apply (a
     * kernel that cannot be told a width, a node that is sequential by contract), and no kernel
     * route is pinned, so call @ref plan_threads first and change the widths it chose.
     *
     * Setting a width ends any plan trial in progress, so a later replay does not re-plan over
     * it. Only @ref DataflowExecutor acts on a width.
     *
     * @param[in] id    The node, by the id @ref last_run and @ref timing_report give it. Only this
     *                  graph's own nodes are searched, not those of a loop body or a branch.
     * @param[in] width Threads the node may use; 0 clears the width, which runs as 1.
     * @throws std::out_of_range If this graph has no node with that id.
     * @throws std::invalid_argument If @p width does not fit a node's width field.
     *
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void set_thread_width(NodeId id, unsigned width);

    /**
     * @brief Add a conditional (if-then-else) node to the graph.
     *
     * Returns references to the then-branch and else-branch subgraphs.
     * Use CaptureGuard on each to capture operations into the branches.
     * The predicate is evaluated at execution time to select the branch.
     *
     * @param[in] label Human-readable label for profiling.
     * @param[in] predicate Function returning true for then-branch, false for else-branch.
     *                      Can inspect tensor values and external state.
     * @return Tuple of references: (then_branch_graph, else_branch_graph).
     *         A tuple (not a pair) so the method can be bound to Python,
     *         pybind11 can't cast a pair/tuple of *references* to a
     *         non-copyable type cleanly, but a reference-tuple return casts
     *         each branch with ``reference_internal``. Structured bindings
     *         (``auto [t, e] = ...``) work identically for C++ callers.
     *
     * @code
     * auto [then_g, else_g] = graph.add_conditional("converge_check",
     *     [&]() { return delta < threshold; });
     * { CaptureGuard g(then_g); cg::scale(1.0, &result); }
     * { CaptureGuard g(else_g); cg::einsum(...); }
     * @endcode
     */
    APIARY_EXPOSE APIARY_RVP(reference_internal) std::tuple<Graph &, Graph &> add_conditional(std::string           label,
                                                                                              std::function<bool()> predicate);

    /**
     * @brief Add a conditional whose predicate is DATA rather than a closure.
     *
     * The same node the ``std::function`` overload builds -- that one wraps its
     * argument in a @ref PredExpr callback arm and calls this. The difference is
     * only what the node can then be: a comparison over @ref ParamTable entries,
     * a gate-flag load or a literal rebuilds from the descriptor and can be
     * written to a file, while a callback cannot.
     *
     * @param[in] label Human-readable label for profiling.
     * @param[in] predicate The condition. See @ref PredExpr for the arms.
     * @return Tuple of references: (then_branch_graph, else_branch_graph).
     *
     * @code
     * auto [then_g, else_g] = graph.add_conditional(
     *     "converged", cg::PredExpr::compare(cg::BoundExpr{"delta"}, cg::CmpOp::Lt, cg::BoundExpr{1}));
     * @endcode
     */
    std::tuple<Graph &, Graph &> add_conditional(std::string label, PredExpr predicate);

    /**
     * @brief Add a conditional whose predicate is one flag of a @ref GateFlags array.
     *
     * The same node @ref add_conditional builds, with the predicate replaced by a load from a
     * shared buffer. Use it when the answers are known before the replay starts and there are many
     * of them: a @c std::function bound to a Python callable takes the GIL every time it is
     * evaluated, and a graph whose conditionals run on several threads serializes on that.
     *
     * The array is shared, not copied, so the caller may keep writing to it between replays; a
     * copy of the @c shared_ptr is baked into the node, so the flags outlive the handle. An index
     * past the end of the array reads false.
     *
     * @param[in] label Human-readable label for profiling.
     * @param[in] flags The array to read.
     * @param[in] index Which flag in it selects this node's branch.
     * @return Tuple of references: (then_branch_graph, else_branch_graph).
     */
    APIARY_EXPOSE APIARY_RVP(reference_internal) std::tuple<Graph &, Graph &> add_conditional_flag(std::string      label,
                                                                                                   GateFlags const &flags, size_t index);

    /**
     * @brief Add a conditional node with lambda-captured branches.
     *
     * The then_fn and else_fn lambdas are called during graph construction
     * to capture operations into the respective branches. This is the
     * preferred API, more concise than the Graph-returning variant.
     *
     * @param[in] label Human-readable label.
     * @param[in] predicate Runtime predicate: true → then, false → else.
     * @param[in] then_fn Lambda capturing then-branch operations.
     * @param[in] else_fn Lambda capturing else-branch operations (optional).
     *
     * @code
     * graph.add_conditional("check", [&]() { return value(0) > 5.0; },
     *     [&]() { cg::scale(0.5, &value); },    // then
     *     [&]() { cg::scale(2.0, &value); }      // else
     * );
     * @endcode
     */
    template <typename ThenFn, typename ElseFn = std::nullptr_t>
    void add_conditional(std::string label, std::function<bool()> predicate, ThenFn &&then_fn,
                         ElseFn &&else_fn = nullptr); // Defined in CaptureContext.hpp

    /**
     * @brief Add a loop node to the graph (Graph-returning variant).
     *
     * Returns a reference to the loop body subgraph. Use CaptureGuard to
     * capture operations into the body.
     *
     * @param[in] label Human-readable label for profiling.
     * @param[in] max_iterations Maximum number of iterations (safety limit).
     * @param[in] condition Called after each iteration with the iteration number.
     * @return Reference to the loop body Graph.
     */
    APIARY_EXPOSE APIARY_RVP(reference_internal) Graph &add_loop(std::string label, size_t max_iterations,
                                                                 std::function<bool(size_t)> condition);

    /**
     * @brief Add a loop whose condition is DATA rather than a closure.
     *
     * The same node the ``std::function`` overload builds; see
     * ``add_conditional(std::string, PredExpr)`` for why the spelling matters.
     * A @ref PredExpr::Iteration arm compares against the index of the iteration
     * that just finished, which is how a loop expresses "stop after n" without a
     * parameter table entry that would otherwise be visible graph-wide.
     *
     * @param[in] label Human-readable label for profiling.
     * @param[in] max_iterations Maximum number of iterations (safety limit).
     * @param[in] condition Evaluated after each iteration: true continues.
     * @return Reference to the loop body Graph.
     */
    Graph &add_loop(std::string label, size_t max_iterations, PredExpr condition);

    /**
     * @brief Add a loop node at a chosen position rather than at the end.
     *
     * @param[in] label Human-readable label for profiling and diagnostics.
     * @param[in] max_iterations Maximum number of iterations (safety limit).
     * @param[in] condition Evaluated after each iteration: true continues.
     * @param[in] position Index in @ref nodes to splice at; clamped to the node count.
     * @return Reference to the loop body Graph.
     *
     * What @ref add_loop is, with the placement made explicit, and the same argument
     * @ref add_setup_at makes: a CAPTURING caller always wants the end, because program order is
     * the order they wrote things in, while a PASS that wraps a run of existing nodes in a loop
     * wants the position that run occupied. Appending and then moving would be a second way of
     * doing what @ref insert_node_groups already knows how to do.
     * @versionadded{2.0.0}
     */
    Graph &add_loop_at(std::string label, size_t max_iterations, PredExpr condition, std::size_t position);

    /**
     * @brief Add a loop node with lambda-captured body.
     *
     * The body_fn lambda is called during graph construction to capture
     * operations into the loop body.
     *
     * @param[in] label Human-readable label.
     * @param[in] max_iterations Maximum iterations (safety limit).
     * @param[in] condition After each iteration: true → continue, false → stop.
     * @param[in] body_fn Lambda capturing loop body operations.
     *
     * @code
     * graph.add_loop("converge", 100,
     *     [&](size_t iter) { return value(0) >= 1.0; },
     *     [&]() { cg::scale(0.5, &value); }
     * );
     * @endcode
     */
    template <typename BodyFn>
    void add_loop(std::string label, size_t max_iterations, std::function<bool(size_t)> condition,
                  BodyFn &&body_fn); // Defined in CaptureContext.hpp

    /**
     * @brief Add a loop node, std::function-typed body for Python-friendly binding.
     *
     * Identical semantics to the template-bodied @ref add_loop above; the
     * concrete std::function signature is what pybind11 can bind directly
     * without rvalue-reference deduction issues. C++ callers can keep
     * using either form.
     */
    APIARY_EXPOSE void add_loop(std::string label, size_t max_iterations, std::function<bool(size_t)> condition,
                                std::function<void()> body_fn);

    // ── Setup subgraphs ─────────────────────────────────────────────────────

    /**
     * @brief Add a setup node: a body computed once per bound problem, not once per replay.
     *
     * Returns the body sub-graph, to be captured into with a @ref CaptureGuard exactly as a
     * loop body is. What goes in it is the computation that depends on WHAT is bound rather
     * than on how many times the graph is replayed: a density fitting, a metric inverse, an
     * integral transform. The replay body then reads its outputs and never recomputes them.
     *
     * Structurally this is a control-flow node like any other, which is the point: it takes
     * its position in the ordinary schedule, its effective I/O is the sub-graph's reads and
     * writes (so the scheduler orders it before every consumer with no special case), and a
     * pass that walks sub-graphs reaches it through @ref for_each_subgraph. What is special
     * is only the executor, which skips a body that has already computed.
     *
     * @param[in] label Human-readable label for profiling and diagnostics.
     * @return Reference to the setup body Graph. Valid for the life of this graph.
     *
     * @par When the body runs
     * At the first @ref execute after capture, and at the first @ref execute after any
     * @ref bind. It is not run BY the bind: a bind that is never executed should cost
     * nothing, and a caller who wants the factors on hand earlier calls @ref run_setup.
     *
     * @par What a setup output must not be
     * Its outputs live across replays, so nothing may free them between two. @ref
     * passes::FreeInsertion is told this rather than left to infer it from a live range that
     * looks, within one replay, exactly like an ordinary intermediate's.
     *
     * @code
     * auto &fit = graph.add_setup("df_fit");
     * {
     *     cg::CaptureGuard const guard(fit);
     *     cg::einsum("Qmn <- QP ; Pmn", &B, metric_inv_sqrt, ints);
     * }
     * // ... the replay body reads B ...
     * graph.execute();   // fits, then replays
     * graph.execute();   // replays only
     * @endcode
     *
     * @see run_setup
     * @see set_setup_key
     * @see invalidate_setup
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE APIARY_RVP(reference_internal) Graph &add_setup(std::string label);

    /**
     * @brief Add a setup node at a chosen position rather than at the end.
     *
     * @param[in] label Human-readable label.
     * @param[in] position Index in @ref nodes to splice at; clamped to the node count.
     * @return Reference to the setup body Graph.
     *
     * What @ref add_setup is, with the placement made explicit. A CAPTURING caller always
     * wants the end, because program order is the order they wrote things in; a PASS that
     * introduces a fitting does not, because the nodes that will read the factors are
     * already there and a setup appended behind them is a writer behind its readers, which
     * the dependency sort reads as an anti-dependency and orders exactly the wrong way
     * round.
     * @versionadded{2.0.0}
     */
    Graph &add_setup_at(std::string label, std::size_t position);

    /**
     * @brief Add a setup node with a lambda-captured body.
     * @param[in] label Human-readable label.
     * @param[in] body_fn Called during construction to capture the body's operations.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void add_setup(std::string label, std::function<void()> body_fn);

    /**
     * @brief Whether this graph carries at least one setup node.
     * @return True when it does. Top-level only; a setup node inside a loop body is that
     *         body's business and not reported here.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE APIARY_GETTER("has_setup") [[nodiscard]] bool has_setup() const noexcept;

    /**
     * @brief Run every setup body that is not current, now.
     *
     * What the next @ref execute would do anyway, pulled forward for a caller who wants the
     * fitting cost paid at a moment of their choosing rather than inside the first replay's
     * timing. Nothing else differs: the same guards apply, so a body already computed for
     * the bound problem is skipped here exactly as it would be there.
     *
     * @param[in] force Run every body whatever its state, ignoring both the computed flag
     *            and the key. The escape hatch for a caller who changed the CONTENTS of a
     *            bound tensor without rebinding it, which nothing can observe.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE APIARY_RELEASE_GIL void run_setup(bool force = false);

    /**
     * @brief Mark every setup body as needing recomputation.
     *
     * Called by @ref bind, which is the one event that can change what a setup body would
     * produce. Public because a caller who mutates a bound tensor in place has made the same
     * change without going through a bind, and nothing else can see that.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void invalidate_setup();

    /**
     * @brief Name the problem currently bound, so a re-bind of it can skip refitting.
     *
     * The cache of the setup phase, and a claim the caller makes rather than one this graph
     * checks. A bind invalidates every setup body; if the key set here is non-empty and equal
     * to the key the body last computed for, the body is skipped anyway on the ground that
     * the caller has said this is the same problem.
     *
     * Empty (the default) disables the cache: every bind refits, which is always correct.
     * A caller supplying a key owns the consequence of supplying the same one for two
     * different problems, which is a stale factorization and no diagnostic. Use something
     * that identifies the problem rather than the call: a molecule and basis, a checkpoint
     * id, a content hash the caller computed for its own reasons.
     *
     * @param[in] key The problem identity, or empty to disable the cache.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void set_setup_key(std::string key);

    /**
     * @brief The key @ref set_setup_key last recorded.
     * @return The key, empty when none was set.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE APIARY_GETTER("setup_key") [[nodiscard]] std::string const &setup_key() const noexcept { return _binding.setup_key(); }

    /**
     * @brief Mark a tensor's lifetime end with a Free node.
     *
     * Inserts a Free node into the graph marking where the tensor is no longer needed.
     * The tensor is NOT actually deallocated (the graph still owns it), this is a
     * marker for the MemoryPlanning pass to identify buffer reuse opportunities.
     *
     * @param[in] id The TensorId (from create_tensor's Alloc node).
     * @param[in] name Tensor name for debugging.
     * @param[in] size_bytes Size of the tensor in bytes.
     */
    void free_tensor(TensorId id, std::string name = "", size_t size_bytes = 0);

    /**
     * @brief Create a tensor owned by the graph.
     *
     * The tensor is heap-allocated and stored in the graph's ``owned_tensors_`` list.
     * It is destroyed when the graph is destroyed. This ensures the tensor outlives
     * all captured lambdas, preventing dangling reference bugs.
     *
     * Prefer scratch() for intermediates: it defers allocation to execution
     * and hands the buffer to the memory passes (FreeInsertion,
     * InplaceOptimization, MemoryPlanning's arena). create_tensor allocates
     * NOW and stays allocated unless those passes intervene.
     *
     * An Alloc node is inserted into the graph marking the tensor's lifetime start.
     * Pair with free_tensor() to mark the lifetime end. The MemoryPlanning pass
     * uses these markers to identify buffer reuse opportunities.
     *
     * Marked as is_intermediate = TRUE, meaning SCRATCH: a tensor nothing in the graph
     * reads is a computation nobody needs, so @ref passes::DeadNodeElimination removes
     * the node that writes it. If a caller reads this tensor after ``execute()`` it is a
     * result rather than scratch, and creating it here means the answer is optimized away
     * and the buffer keeps whatever it held. Use @ref declare_tensor for that, or the
     * runtime-rank @ref create_runtime_tensor with ``intermediate = false``.
     *
     * @tparam T Element type (e.g., double, float, std::complex<double>).
     * @tparam Rank Number of dimensions.
     * @tparam Dims Dimension size types (must be integral).
     * @param[in] name Human-readable name for the tensor.
     * @param[in] dims Size of each dimension.
     * @return Reference to the newly created tensor.
     *
     * @code
     * cg::Graph graph("example");
     * auto &tmp = graph.create_tensor<double, 2>("tmp", 100, 100);
     * // tmp is valid for the lifetime of graph
     * @endcode
     */
    template <typename T, size_t Rank, typename... Dims>
    Tensor<T, Rank> &create_tensor(std::string name, Dims... dims) {
        auto *ptr = own_tensor<Tensor<T, Rank>>(name, static_cast<size_t>(dims)...);

        auto handle            = make_handle(*ptr, 0);
        handle.is_intermediate = true;
        auto id                = register_tensor(std::move(handle));

        add_alloc_node(id, name, ptr->size() * sizeof(T));
        return *ptr;
    }

    /**
     * @brief Create a zero-initialized tensor owned by the graph.
     *
     * Same as create_tensor() but fills the tensor with zeros after creation.
     *
     * @tparam T Element type.
     * @tparam Rank Number of dimensions.
     * @tparam Dims Dimension size types.
     * @param[in] name Human-readable name.
     * @param[in] dims Size of each dimension.
     * @return Reference to the zero-initialized tensor.
     */
    template <typename T, size_t Rank, typename... Dims>
    Tensor<T, Rank> &create_zero_tensor(std::string name, Dims... dims) {
        auto &t = create_tensor<T, Rank>(std::move(name), dims...);
        t.zero();
        return t;
    }

    /**
     * @brief Create a graph-owned runtime-rank tensor.
     *
     * Runtime-rank analog of create_tensor(). Allocates a RuntimeTensor<T, Alloc>
     * with rank determined by `dims.size()`, no rank-4 cap, no compile-time
     * rank in the type. Adds an Alloc node and marks the handle as intermediate.
     * Lives for the lifetime of the graph.
     *
     * @code
     * auto &tmp = graph.create_runtime_tensor<double>("tmp", {100, 100});
     * auto &big = graph.create_runtime_tensor<double>("big", {2, 3, 4, 5, 6});  // rank-5, fine
     * @endcode
     */
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("create_tensor", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("create_tensor", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("create_tensor", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("create_tensor", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc> &
    create_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate = true);

    /// Runtime-rank analog of create_zero_tensor().
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc> &
    create_zero_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate = true);

    /**
     * @brief Declare storage from a braced list of extents; see the note on why this overload exists.
     *
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name Human-readable name.
     * @param[in] dims One extent per axis.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @return What the @c std::vector overload returns, which is what this forwards to.
     *
     * @par Why this exists, since it looks redundant
     * It is what makes the promise on @ref SpaceDim, that a braced list of plain numbers keeps
     * selecting the dims overload, true rather than merely intended. Without it, ``{n}`` --
     * one integer -- is AMBIGUOUS under libstdc++: @c std::vector<SpaceDim> has an explicit
     * ``vector(size_type)`` constructor, that constructor is a candidate when the compiler
     * forms the conversion sequence for a braced list, and the two overloads then tie on
     * user-defined conversions. libc++ does not consider it, so the call compiles on macOS and
     * fails on GCC, which is the worst shape a portability trap can have.
     *
     * A parameter of type @c std::initializer_list<size_t> settles it by the standard's own
     * rule rather than by luck: the conversion sequence for a braced list matching it is the
     * WORST ELEMENT conversion, an identity here, and an identity beats the user-defined
     * sequence either vector needs. So a braced list of numbers lands here on every compiler,
     * a braced list of spaces cannot (no space converts to an integer) and still lands on the
     * @ref SpaceDim overload, and a mixed list is a compile error as it always was.
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    GeneralRuntimeTensor<T, Alloc> &create_zero_runtime_tensor(std::string name, std::initializer_list<std::size_t> dims,
                                                               bool intermediate = true);

    /**
     * @brief Create an eagerly allocated graph-owned tensor shaped in index spaces.
     *
     * The @ref create_zero_runtime_tensor counterpart of the space-shaped
     * @ref declare_zero_runtime_tensor, and deliberately only HALF of it: the axes are sized
     * from their spaces and annotated with them, and no dim symbols are written.
     *
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name Human-readable name.
     * @param[in] shape One entry per axis; see the deferred overload. @ref fixed for a literal.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @return Reference to the zeroed tensor.
     * @throws std::invalid_argument As the deferred overload, except that a space with no
     *         @ref IndexSpace::dim_symbol is fine here - nothing needs one.
     *
     * @par Why no dim symbols
     * This tensor is allocated when the call returns, and only DEFERRED intermediates are
     * resized at bind (a materialized one whose derived dims changed is an error). A symbol
     * here would promise a rebindability the storage cannot honour, so the annotation stops at
     * what is true: these axes mean occupied and virtual, and they are this big. New code that
     * wants the graph to be reusable should declare rather than create.
     *
     * @see declare_zero_runtime_tensor(std::string, std::vector<SpaceDim> const &, bool)
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor_over", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor_over", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor_over", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("create_zero_tensor_over", T = std::complex<double>, Alloc = std::allocator<std::complex<double>>)
    // clang-format on
    GeneralRuntimeTensor<T, Alloc> &create_zero_runtime_tensor(std::string name, std::vector<SpaceDim> const &shape,
                                                               bool intermediate = true);

    /**
     * @brief Declare a graph-owned runtime-rank tensor with DEFERRED allocation.
     *
     * The runtime-rank, pybind-exposed analog of declare_tensor(): a shell tensor
     * (valid metadata, no data) registered in THIS graph's tensor map with
     * AllocState::Deferred. No Alloc node is inserted, the MaterializationPass
     * inserts Materialize+Initialize at the right position, and MemoryPlanning /
     * FreeInsertion / InplaceOptimization can then plan, reuse, and free its
     * buffer (unlike create_*_tensor, which is allocated eagerly and so is opaque
     * to those passes). Use this for graph/loop-body scratch you want the memory
     * passes to manage.
     *
     * @param[in] name The tensor's name.
     * @param[in] dims Its extents.
     * @param[in] intermediate Whether nothing reads the tensor after ``execute()``. A tensor
     *            declared without it is a RESULT: the caller may read it once the graph has run,
     *            so it has to exist whole then, and ``AxisTiling`` leaves it whole however large,
     *            naming it in its report when it is over the memory budget. Declare every tensor
     *            the program builds only for its own use as an intermediate, so the graph may
     *            stream it in blocks and never hold it whole.
     * @param[in] backing Storage the tensor lives in, as @ref annotate_backing takes it. Passing it
     *            here is the same as annotating the declared tensor, except that a refused backing
     *            leaves nothing declared.
     * @return The declared tensor, owned by this graph.
     * @throws std::invalid_argument As @ref annotate_backing, when @p backing is refused.
     */
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc> &
    declare_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate = false,
                           std::optional<TensorBacking> backing = std::nullopt);

    /**
     * @brief Declare a deferred runtime-rank tensor from a braced list of extents.
     *
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name Human-readable name.
     * @param[in] dims One extent per axis.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @param[in] backing Storage the tensor lives in; see the @c std::vector overload.
     * @return What the @c std::vector overload returns, which is what this forwards to.
     *
     * @par Why this exists, since it looks redundant
     * For the reason the braced-list overload of ``create_zero_runtime_tensor`` gives: without it,
     * a braced list of one number is ambiguous under libstdc++.
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    GeneralRuntimeTensor<T, Alloc> &declare_runtime_tensor(std::string name, std::initializer_list<std::size_t> dims,
                                                           bool intermediate = false, std::optional<TensorBacking> backing = std::nullopt);

    /**
     * @brief Declare a deferred graph-owned tensor whose shape is stated in index spaces.
     *
     * The three statements a space-shaped scratch tensor needs today, collapsed into the one
     * that cannot disagree with itself:
     *
     * @code
     * // Today - three calls, three chances to drift apart:
     * auto &T = graph.declare_zero_runtime_tensor<double>("T", {4, 8});
     * graph.annotate_spaces(T, {occ, virt});
     * graph.annotate_dims(T, {"occ", "virt"});
     *
     * // Here:
     * auto &T = graph.declare_zero_runtime_tensor<double>("T", {occ, virt});
     * @endcode
     *
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name Human-readable name.
     * @param[in] shape One entry per axis: an index space, or a number for an axis that is
     *            genuinely a fixed size. @ref SpaceDim converts from both.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @param[in] backing A write backing; see the dims overload.
     * @return Reference to the deferred tensor.
     *
     * @throws std::invalid_argument If a named space has no extent this graph has learned (see
     *         @ref space_extent): either nothing annotated over it yet, in which case
     *         @ref pin_space_extent says so directly, or two annotated axes disagree, which is
     *         what a ragged family looks like and wants @ref annotate_ragged_dim instead.
     *
     * @par What the axes are annotated with
     * A space-typed axis is annotated with that space AND given a dim symbol, so the tensor is
     * rebindable at new extents without a second call. The symbol is the space's
     * @ref IndexSpace::dim_symbol, declared once at registration; a space registered without one
     * is refused here rather than having a name invented for it. A numeric axis is left literal
     * and unannotated, which is what a fixed size means.
     *
     * @see SpaceDim
     * @see annotate_dims
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor_over", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor_over", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor_over", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor_over", T = std::complex<double>, Alloc = std::allocator<std::complex<double>>)
    // clang-format on
    GeneralRuntimeTensor<T, Alloc> &declare_zero_runtime_tensor(std::string name, std::vector<SpaceDim> const &shape,
                                                                bool                         intermediate = false,
                                                                std::optional<TensorBacking> backing      = std::nullopt);

    /**
     * @brief The un-zeroed counterpart of the space-shaped @ref declare_zero_runtime_tensor.
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name Human-readable name.
     * @param[in] shape One entry per axis; see the zeroed overload.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @param[in] backing Storage the tensor lives in; see the dims overload.
     * @return Reference to the deferred tensor.
     * @throws std::invalid_argument As the zeroed overload, or as @ref annotate_backing.
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor_over", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor_over", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor_over", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor_over", T = std::complex<double>, Alloc = std::allocator<std::complex<double>>)
    // clang-format on
    GeneralRuntimeTensor<T, Alloc> &declare_runtime_tensor(std::string name, std::vector<SpaceDim> const &shape, bool intermediate = false,
                                                           std::optional<TensorBacking> backing = std::nullopt);

    /**
     * @brief Declare a deferred tensor shaped like the storage a read backing names.
     * @tparam T Element type, which has to be the one the storage holds.
     * @tparam Alloc Allocator.
     * @param[in] name The tensor's name.
     * @param[in] backing A read or update backing; the tensor takes its extents.
     * @param[in] intermediate Whether nothing reads the tensor after ``execute()``.
     * @return The declared tensor, owned by this graph and backed by @p backing.
     * @throws std::invalid_argument for a write backing, whose storage takes its shape from the
     *         tensor and so has none to give, or as @ref annotate_backing.
     *
     * In Python the element type is taken from the backing as well, so an input kept in a file is
     * declared from the file alone:
     *
     * @code
     * B = graph.declare_tensor("Bvv", backing=einsums.io.etn("ints.etn", "Bvv"))
     * @endcode
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_tensor", T = std::complex<double>, Alloc = std::allocator<std::complex<double>>)
    // clang-format on
    GeneralRuntimeTensor<T, Alloc> &declare_runtime_tensor(std::string name, TensorBacking backing, bool intermediate = false);

    /**
     * @brief Runtime-rank analog of declare_zero_tensor(): graph-owned, deferred, and zeroed when
     *        it is materialized.
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name The tensor's name.
     * @param[in] dims Its extents.
     * @param[in] intermediate Whether nothing reads the tensor after ``execute()``.
     * @param[in] backing A WRITE backing for a tensor the graph builds up from zero, as a residual
     *            whose terms each add into it is: it is zeroed before its first writer at every
     *            replay and stored after its last. A read backing is refused, since the storage and
     *            the zeros would both fill it.
     * @return The declared tensor, owned by this graph.
     * @throws std::invalid_argument As @ref annotate_backing, when @p backing is refused.
     */
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tensor", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc> &
    declare_zero_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate = false,
                                std::optional<TensorBacking> backing = std::nullopt);

    /**
     * @brief Declare a deferred, zeroed runtime-rank tensor from a braced list of extents.
     *
     * @tparam T Element type.
     * @tparam Alloc Allocator.
     * @param[in] name Human-readable name.
     * @param[in] dims One extent per axis.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @param[in] backing A write backing; see the @c std::vector overload.
     * @return What the @c std::vector overload returns, which is what this forwards to.
     *
     * @par Why this exists, since it looks redundant
     * For the reason the braced-list overload of ``create_zero_runtime_tensor`` gives: without it,
     * a braced list of one number is ambiguous under libstdc++.
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    GeneralRuntimeTensor<T, Alloc> &declare_zero_runtime_tensor(std::string name, std::initializer_list<std::size_t> dims,
                                                                bool                         intermediate = false,
                                                                std::optional<TensorBacking> backing      = std::nullopt);

    /// Tiled analog of declare_zero_runtime_tensor(): a graph-owned
    /// TiledRuntimeTensor shell over @p tile_sizes with DEFERRED lifecycle.
    ///
    /// The shell starts with no populated tiles - ops create tiles on demand
    /// (infer-and-create, zeroed) - so Materialize and Initialize are cheap,
    /// but registering the handle as Deferred puts the tensor under the same
    /// lifecycle machinery as dense scratch: Materialization hoists the pair
    /// to the loop's parent, and FreeInsertion can release the tile storage
    /// after the last consumer (release() keeps the sparsity pattern, so a
    /// later replay re-materializes into the same structure). MemoryPlanning
    /// leaves tiled scratch alone by construction: the arena requires
    /// materialize_into, and a tile-wise tensor has no single buffer to
    /// place. Scratch REUSE per replay is safe for the ops with the
    /// leftover-scale rule (einsum's c_pf, direct_division's and permute's
    /// beta apply to every stored tile, so stale tiles from a previous
    /// iteration are zeroed, not kept).
    ///
    /// Once TiledExpansion lowers the ops on it to per-tile nodes, each tile
    /// is deferred and zeroed on its own: allocated before its first writer,
    /// freed after its last reader or placed in MemoryPlanning's arena, and
    /// zeroed unless that writer overwrites it whole.
    template <typename T>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor", T = float)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor", T = double)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor", T = std::complex<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor", T = std::complex<double>) TiledRuntimeTensor<T> &
    declare_zero_tiled_tensor(std::string name, std::vector<std::vector<int>> tile_sizes, bool intermediate = false);

    /**
     * @brief Declare a deferred graph-owned TILED tensor whose shape is stated in index spaces.
     *
     * The tiled counterpart of the space-shaped @ref declare_zero_runtime_tensor. An axis names
     * the space it ranges over and, where it differs from that space's canonical partition, its
     * own tiling:
     *
     * @code
     * graph.pin_space_tiling(occ,  {2, 2});
     * graph.pin_space_tiling(virt, {4, 4});
     *
     * auto &T = graph.declare_zero_tiled_tensor<double>("T", {occ, virt});
     * auto &U = graph.declare_zero_tiled_tensor<double>("U", {{occ, {1, 3}}, virt});
     * @endcode
     *
     * @tparam T Element type.
     * @param[in] name Human-readable name.
     * @param[in] shape One entry per axis. @ref SpaceTiling converts from a bare @ref SpaceId
     *            (take the space's canonical tiling) and carries an explicit partition
     *            otherwise; @ref tiles is an axis with a partition and no space.
     * @param[in] intermediate Whether the tensor is graph-internal scratch.
     * @return Reference to the deferred tiled tensor.
     *
     * @throws std::invalid_argument If an axis names a space with no canonical tiling and
     *         supplies none of its own, or if an explicit partition sums to something other
     *         than what its space measures.
     *
     * @par What the axes are annotated with
     * The space, and its @ref IndexSpace::dim_symbol - a PLAIN symbol, not a ragged one.
     * A tiled axis's TOTAL is what the space fixes and what a bind moves; how it is cut up is a
     * layout choice that varies between tensors over one space without the space being ragged.
     *
     * @note @ref Pass_MemoryPlanning leaves tiled scratch alone by construction (the arena needs
     *       a single buffer and a tile-wise tensor has none), so this is annotation ergonomics
     *       for tiled tensors, not the memory-planning payoff the dense declaration gets.
     *
     * @see SpaceTiling
     * @see pin_space_tiling
     * @versionadded{2.0.0}
     */
    template <typename T>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor_over", T = float)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor_over", T = double)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor_over", T = std::complex<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_zero_tiled_tensor_over", T = std::complex<double>)
    // clang-format on
    TiledRuntimeTensor<T> &declare_zero_tiled_tensor(std::string name, std::vector<SpaceTiling> const &shape, bool intermediate = false);

    // ── Deferred tensor declaration ─────────────────────────────────────────

    /**
     * @brief Declare a graph-scoped tensor with deferred allocation.
     *
     * Creates a shell tensor (valid metadata, no data) owned by the graph.
     * Data is allocated by the MaterializationPass during apply().
     *
     * Marked as is_intermediate = FALSE, which is what separates this from
     * @ref create_tensor: a declared tensor is part of the graph's interface, so
     * @ref passes::DeadNodeElimination keeps its producer even when nothing inside the
     * graph reads it. That is what you want for a result a caller reads after
     * ``execute()``; use @ref create_tensor for scratch that dies inside the graph.
     *
     * The cost of being deferred is that it must be materialized before the graph runs.
     * ``execute()`` on an unmaterialized declared tensor throws and names it, so the
     * mistake is loud; @ref optimize (or any PassManager including Materialization)
     * satisfies it.
     *
     * @tparam T     Element type.
     * @tparam Rank  Number of dimensions.
     * @tparam Dims  Integral types of the dimensions.
     * @param  name  Human-readable tensor name.
     * @param  dims  Dimensions of each rank.
     * @return Reference to the shell tensor.
     */
    template <typename T, size_t Rank, std::integral... Dims>
        requires(sizeof...(Dims) == Rank)
    Tensor<T, Rank> &declare_tensor(std::string name, Dims... dims) {
        using TensorType = Tensor<T, Rank>;
        auto *ptr        = own_tensor<TensorType>(typename TensorType::DeferredAlloc{}, std::move(name), dims...);

        auto handle = make_deferred_handle(ptr);
        // Graph scope: user-visible, but scoped to this graph and not carried
        // between stages. This is the manifest's default and its most common case,
        // and is_intermediate stays false for the same reason: use create_tensor or
        // scratch for an intermediate.
        handle.ownership = TensorOwnership::Graph;
        handle.resizable = true;
        register_tensor(std::move(handle));

        // No Alloc node inserted, MaterializationPass will insert
        // Materialize + Initialize nodes at the right position.

        return *ptr;
    }

    /// Declare a graph-scoped tensor initialized to zero after materialization.
    ///
    /// The zeroing belongs to the storage the graph gives it: once a @ref rebind or @ref bind
    /// hands the slot to caller storage, the caller's contents are the tensor's value and are
    /// not zeroed.
    template <typename T, size_t Rank, std::integral... Dims>
        requires(sizeof...(Dims) == Rank)
    Tensor<T, Rank> &declare_zero_tensor(std::string name, Dims... dims) {
        auto &t = declare_tensor<T, Rank>(std::move(name), dims...);
        if (auto *handle = find_mutable_tensor(find_tensor_id_by_ptr(&t)); handle != nullptr) {
            handle->init_kind = InitKind::Zero;
        }
        return t;
    }

    /**
     * @brief Create graph-managed scratch: THE way to make an intermediate.
     *
     * One call replaces the create_tensor / declare_tensor / intermediate-flag
     * decision tree. A scratch tensor is:
     * - **deferred**: no allocation until execution reaches it (the
     *   Materialization pass, or the graph's own lifecycle nodes, allocate it
     *   at the right position - possibly resized to a local partition by
     *   DistributionPlanning first);
     * - **intermediate**: FreeInsertion reclaims it after its last consumer,
     *   InplaceOptimization may merge its storage into a dying input, and
     *   MemoryPlanning's arena may host it at a planned offset.
     *
     * Prefer this over create_tensor() (eager; allocated for the graph's whole
     * lifetime unless the memory passes intervene) for any tensor that only
     * exists to carry a value between nodes.
     *
     * @code
     * auto &tmp = graph.scratch<double, 2>("tmp", nocc, nvir);
     * auto &acc = graph.scratch_zero<double, 2>("acc", nocc, nvir);
     * @endcode
     */
    template <typename T, size_t Rank, std::integral... Dims>
        requires(sizeof...(Dims) == Rank)
    Tensor<T, Rank> &scratch(std::string name, Dims... dims) {
        auto &t = declare_tensor<T, Rank>(std::move(name), dims...);
        if (auto *handle = find_mutable_tensor(find_tensor_id_by_ptr(&t)); handle != nullptr) {
            handle->is_intermediate = true;
        }
        return t;
    }

    /// Zero-initialized scratch (zeroed at materialization, like
    /// declare_zero_tensor, and managed like scratch()).
    template <typename T, size_t Rank, std::integral... Dims>
        requires(sizeof...(Dims) == Rank)
    Tensor<T, Rank> &scratch_zero(std::string name, Dims... dims) {
        auto &t = declare_zero_tensor<T, Rank>(std::move(name), dims...);
        if (auto *handle = find_mutable_tensor(find_tensor_id_by_ptr(&t)); handle != nullptr) {
            handle->is_intermediate = true;
        }
        return t;
    }

    /**
     * @brief Declare a deferred intermediate on a caller's behalf.
     *
     * For a helper that adds tensors the caller never sees, such as the partial products of an
     * einsum over three or more operands. It is an ordinary declared intermediate to every pass,
     * so ``AxisTiling`` may build it a block at a time and ``Materialization`` gives it storage
     * or leaves it without any once nothing uses it. Unlike a tensor the caller declared, it does
     * not make a graph run without those passes fail: its first ``execute()`` gives it storage
     * when a node still reads or writes it and no Materialize node does.
     *
     * @param[in] name The tensor's name.
     * @param[in] dims Its extents.
     * @return The declared tensor, owned by this graph.
     * @versionadded{2.0.0}
     */
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("declare_internal_tensor", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_internal_tensor", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_internal_tensor", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("declare_internal_tensor", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc> &
    declare_internal_tensor(std::string name, std::vector<size_t> dims);

    /// Runtime-rank scratch (see scratch(); pybind-facing analog).
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("scratch", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("scratch", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("scratch", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("scratch", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc>                                                                            &
    scratch_runtime(std::string name, std::vector<size_t> dims);

    /// Runtime-rank zero-initialized scratch.
    template <typename T, typename Alloc = std::allocator<T>>
    APIARY_EXPOSE APIARY_INSTANTIATE_MEMBER_AS("scratch_zero", T = float, Alloc = std::allocator<float>)
    APIARY_INSTANTIATE_MEMBER_AS("scratch_zero", T = double, Alloc = std::allocator<double>)
    APIARY_INSTANTIATE_MEMBER_AS("scratch_zero", T = std::complex<float>, Alloc = std::allocator<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("scratch_zero", T = std::complex<double>,
                                 Alloc = std::allocator<std::complex<double>>) GeneralRuntimeTensor<T, Alloc> &
    scratch_zero_runtime(std::string name, std::vector<size_t> dims);

    /**
     * @brief Declare a tensor with a user-provided fill function.
     *
     * The fill lambda is called after materialization (and after distribution
     * metadata is set). The tensor supports `T.range(dim)` for the local
     * global-index range and `T.global(indices...)` for global-indexed access.
     *
     * Works identically for distributed and non-distributed tensors:
     * @code
     * auto &eri = graph.declare_tensor_filled<double, 4>("ERI", nao, nao, nao, nao,
     *     [&](auto& T) {
     *         auto [p0, p1] = T.range(0);
     *         auto [q0, q1] = T.range(1);
     *         for (size_t p = p0; p < p1; p++)
     *             for (size_t q = q0; q < q1; q++)
     *                 // ... compute and fill using T.global(p, q, r, s)
     *     });
     * @endcode
     *
     * The fill is code, which a saved graph cannot carry: a graph holding such a tensor is named in
     * @ref serializability_report and refused by ``save_graph``.
     *
     * @param name  Tensor name.
     * @param dims  Global dimensions.
     * @param fill  Lambda called with a reference to the materialized tensor.
     */
    template <typename T, size_t Rank, typename FillFn>
    Tensor<T, Rank> &declare_tensor_filled(std::string name, Dim<Rank> dims, FillFn &&fill) {
        auto &t = [&]<size_t... Is>(std::index_sequence<Is...>) -> Tensor<T, Rank> & {
            return declare_tensor<T, Rank>(std::move(name), dims[Is]...);
        }(std::make_index_sequence<Rank>{});
        auto *ptr     = &t;
        auto  fill_fn = std::forward<FillFn>(fill);
        if (auto *handle = find_mutable_tensor(find_tensor_id_by_ptr(ptr)); handle != nullptr) {
            handle->init_kind   = InitKind::Custom;
            handle->custom_init = [fill_fn](void *object) {
                auto *tensor = static_cast<Tensor<T, Rank> *>(object);
                tensor->materialize();
                fill_fn(*tensor);
            };
        }
        return t;
    }

    /**
     * @brief Create a zero-initialized tensor owned by the graph, using runtime type info.
     *
     * Unlike the templated create_tensor/create_zero_tensor, this accepts ScalarType
     * and a vector of dimensions at runtime. Used by optimization passes that need
     * to create intermediate tensors without compile-time type information.
     *
     * @param[in] name Human-readable name.
     * @param[in] dtype Element type (Float32, Float64, Complex64, Complex128).
     * @param[in] dims Size of each dimension.
     * @return TensorId of the newly created tensor, and a void* to the tensor object.
     *         Returns error if dtype is Unknown or dims is empty.
     */
    [[nodiscard]] expected<std::pair<TensorId, void *>, GraphError> create_tensor_dynamic(std::string name, packed_gemm::ScalarType dtype,
                                                                                          std::vector<size_t> const &dims);

    /**
     * @brief Create a zero-initialized **runtime** tensor (GeneralRuntimeTensor)
     *        of a dtype/shape known only at run time, returning its id + pointer.
     *
     * The runtime analog of @ref create_tensor_dynamic: where that produces a
     * statically-ranked Tensor<T,K> (consumed via static_cast in some passes),
     * this produces a GeneralRuntimeTensor<T>, matching the tensors that the
     * Python/capture surface uses, so passes that combine such operands can cast
     * uniformly to GeneralRuntimeTensor<T>. Supports any rank.
     *
     * @param[in] name  Human-readable name.
     * @param[in] dtype Element type (Float32, Float64, Complex64, Complex128).
     * @param[in] dims  Size of each dimension.
     * @return TensorId and void* of the new runtime tensor; error if dtype is Unknown.
     */
    [[nodiscard]] expected<std::pair<TensorId, void *>, GraphError>
    create_zero_runtime_tensor_dynamic(std::string name, packed_gemm::ScalarType dtype, std::vector<size_t> const &dims);

    /**
     * @brief Build a FIRST-CLASS einsum node for a pass that synthesizes a contraction.
     *
     * Returns a complete ``OpKind::Einsum`` node that behaves like a captured one:
     *
     * - a full @ref EinsumDescriptor, so every pass that reads the descriptor or
     *   the contraction spec (CSE, DeadNodeElimination, ScaleAbsorption,
     *   PermuteFusion, StreamContractionFusion, Reorder, the distribution and GPU
     *   passes) can see the node instead of stepping over an opaque blob;
     * - freshly allocated *shared* @ref EinsumParams and @ref EinsumIndices, with an
     *   executor that reads THROUGH those handles on every call. A pass that folds a
     *   scale into ``ab_prefactor`` or rewrites the index lists therefore takes
     *   effect on the next execute;
     * - operands resolved through the graph's slots at call time, so ``rebind()``,
     *   ``redirect_slot()`` and Materialization are honored, and the RMW input
     *   convention applied for you (the output is declared as an input when
     *   @p c_pf is nonzero).
     *
     * The executor itself comes from @ref build_executor, the same lowering
     * ``cg::einsum`` uses at capture, so a node this assembles is
     * indistinguishable from a captured one.
     *
     * @par Limits
     * One dtype across the three operands. Rank and static tensor type are NOT
     * restricted: each operand is re-viewed through its rank-erased
     * ``TensorImpl``, which carries data, dims and strides as runtime values, so a
     * statically typed ``Tensor<T, Rank>`` works alongside a runtime tensor and a
     * single dtype dispatch covers every rank with no static-rank cast. Tile-wise sparse tensors have no single impl
     * and are rejected; so is a dtype mismatch. Both throw, since a pass reaching
     * here without gating has a bug.
     *
     * A @ref GemmHint IS built when the shapes qualify (three rank-2 operands,
     * exactly one link index, strides agreeing with each declared layout), so
     * GEMMBatching can batch these nodes. It records each operand's @ref TensorId
     * and its leading dimension as DATA; resolution happens in the batched
     * executor, which follows ``rebind()`` and survives MemoryPlanning repointing
     * storage via ``materialize_into``. See @ref derive_gemm_hint.
     *
     * @param a_id  First operand.
     * @param b_id  Second operand. Must match @p spec.b_indices.
     * @param c_id  Output.
     * @param spec  Index lists for the contraction.
     * @param c_pf  Output prefactor. Nonzero means accumulate (read-modify-write).
     * @param ab_pf Product prefactor.
     * @param conj_a Conjugate the first operand.
     * @param conj_b Conjugate the second operand.
     * @param label Node label; a default is generated from the spec when empty.
     * @return A node ready to splice in, with a reserved id and inputs/outputs set.
     */
    Node make_einsum_node(TensorId a_id, TensorId b_id, TensorId c_id, ParsedEinsumSpec const &spec, PrefactorScalar c_pf,
                          PrefactorScalar ab_pf, bool conj_a = false, bool conj_b = false, std::string label = {});

    /**
     * @brief Build a ready-to-splice ``Y = alpha*X + beta*Y`` node.
     *
     * The counterpart to @ref make_einsum_node for the passes that assemble an
     * accumulator (DistributiveFactoring's summed operand, TiledExpansion's
     * per-tile axpy), so the descriptor and the executor cannot disagree about
     * what replay computes.
     *
     * The scalars live in the shared params the executor reads on every replay,
     * with the descriptor holding the same handle, so a later pass that folds a
     * scale into @p alpha reaches the replay rather than being silently ignored.
     * The executor comes from @ref build_executor, whose axpby keeps the BLAS
     * axpy fast path whenever beta is one.
     *
     * @param[in] x     Source operand.
     * @param[in] y     Destination, read when @p beta is nonzero and written always.
     * @param[in] alpha Scale applied to @p x.
     * @param[in] beta  Scale applied to @p y before accumulating.
     * @param[in] label Node label.
     * @return A node with a reserved id and its inputs/outputs set.
     *
     * @note @p y appears among the inputs unconditionally, which is the RMW
     *       convention the schedulers read (see @ref make_einsum_node). Callers
     *       building a pure overwrite (@p beta zero) should say so by leaving
     *       @p y out, which this helper does not express: no pass needs it yet.
     * @versionadded{2.0.0}
     */
    Node make_axpby_node(TensorId x, TensorId y, PrefactorScalar alpha, PrefactorScalar beta, std::string label);

    /**
     * @brief Build a ready-to-splice ``C = beta*C + alpha*permute(A)`` node.
     *
     * The counterpart to @ref make_einsum_node and @ref make_axpby_node for a
     * pass that emits a transposed accumulation, which is what lowering a
     * permutation operator produces. Assembling one by hand means reserving the
     * id, filling a @ref PermuteDescriptor, allocating the shared scalars and
     * calling @ref build_executor in agreement with all of it, and the failure
     * mode when they disagree is a replay that computes something the descriptor
     * does not describe.
     *
     * @p spec may itself carry operators, which the executor then expands; a
     * lowering pass clears them and emits one node per term instead.
     *
     * @param[in] a_id  Source operand.
     * @param[in] c_id  Destination, read when @p beta is nonzero and written always.
     * @param[in] spec  Output and input index lists, and any operators.
     * @param[in] alpha Scale applied to the permuted source.
     * @param[in] beta  Scale applied to the destination before accumulating.
     * @param[in] label Node label; a default is generated from the spec when empty.
     * @return A node with a reserved id and its inputs/outputs set.
     *
     * @note The inputs follow the destination rule of DestinationRead.hpp: the
     *       source, then the destination exactly when @p beta is nonzero.
     * @versionadded{2.0.0}
     */
    Node make_permute_node(TensorId a_id, TensorId c_id, ParsedPermuteSpec const &spec, PrefactorScalar alpha, PrefactorScalar beta,
                           std::string label = {});

    /**
     * @brief Build a ready-to-splice node whose executor comes from @ref build_executor.
     *
     * Reserves the id, attaches the descriptor, and derives the executor from the descriptor and the
     * operand ids, so the node saves, rebuilds and rewrites like a captured one. The executor's rank
     * is the first output's.
     *
     * @param[in] kind       The node's kind.
     * @param[in] dtype      The element type the executor runs in.
     * @param[in] descriptor The node's descriptor; the executor reads its live blocks.
     * @param[in] inputs     Operand ids read, in the order @ref build_executor expects for @p kind.
     * @param[in] outputs    Operand ids written; must not be empty.
     * @param[in] label      Node label.
     * @return A node with a reserved id, its operands, descriptor and executor set. Its inputs
     *         follow the destination rule of DestinationRead.hpp, so a node that reads its
     *         destination lists it last whether or not @p inputs did.
     * @versionadded{2.0.0}
     */
    Node make_node(OpKind kind, packed_gemm::ScalarType dtype, OpData descriptor, std::vector<TensorId> inputs,
                   std::vector<TensorId> outputs, std::string label);

    /// Give storage to every internal tensor (@ref declare_internal_tensor) here or below that a node
    /// still reads or writes and no Materialize node brings to life. Run before the first replay validates.
    void materialize_internal_tensors();

    /**
     * @brief Validate that all registered tensors are still alive.
     *
     * Asks each referenced tensor's handle whether its tensor still exists
     * (@ref TensorHandle::alive). If one does not, returns a descriptive error
     * suggesting create_tensor() for intermediates.
     *
     * Called automatically at the start of execute().
     *
     * @return Error if any tensor appears to have been destroyed.
     */
    [[nodiscard]] expected<void, GraphError> validate_tensors() const;

    /**
     * @brief Find a TensorSlot by TensorId.
     *
     * Returns nullptr if no slot exists for this TensorId.
     * Used by optimization passes to redirect captured lambdas to new tensors.
     */
    TensorSlot *find_slot(TensorId id);

    /**
     * @brief Redirect a tensor's executor slot to another tensor's buffer.
     *
     * Repoints the slot for @p from so that any executor lambda which captured
     * it resolves to @p to's tensor at the next execute(). This is the
     * execution-side companion to the TensorId metadata rewrite that
     * redirect-based passes (e.g. CSE) perform on Node::inputs.
     *
     * The distinction matters because executor lambdas resolve their operands
     * through the captured TensorSlot pointer, *not* through Node::inputs.
     * Rewriting Node::inputs alone keeps liveness analysis correct for
     * downstream passes (MemoryPlanning, FreeInsertion) but is invisible to a
     * lambda baked at capture time; without this slot redirect a consumer of
     * an eliminated duplicate would keep reading the duplicate's (now
     * never-written) buffer. See CSE.
     *
     * Both tensors must have a slot (@ref has_slot). A tensor without one still
     * has readers: a node a pass builds reads its operands without a slot, so a
     * redirect that quietly did nothing left those readers on a buffer nothing
     * wrote any more. A pass that cannot redirect has to decline instead. The
     * two tensors must hold the same element
     * type: an executor reads @p from's buffer as the type it was built for,
     * and its accessor recorded that type before the redirect, so after it
     * nothing downstream would notice the bytes are another type's.
     *
     * The redirect is durable, not a one-time pointer copy: it is recorded in
     * @ref _slot_redirects and re-applied whenever the target slot is
     * repointed later (see rebind()). Without that, a rebind of the surviving
     * tensor after CSE would leave consumers of the merged-away duplicate
     * reading the survivor's old buffer.
     *
     * @param[in] from TensorId whose slot should be repointed.
     * @param[in] to   TensorId whose buffer @p from should resolve to, now and
     *                 after future rebinds of @p to.
     * @throws std::logic_error if either tensor has no slot, or both tensors' element
     *         types are recorded and differ. A pass that asks for either has a bug.
     */
    void redirect_slot(TensorId from, TensorId to);

    /// @brief Whether @p id has a slot @ref redirect_slot can repoint.
    [[nodiscard]] bool has_slot(TensorId id) const noexcept { return _registry.slots().contains(id); }

    // ── Operand ownership ───────────────────────────────────────────────────

    /**
     * @brief The graph-owned stand-in for a captured operand.
     *
     * Returns a wrapper over @p tensor's storage that this graph keeps alive
     * for its own lifetime. Registration, slots and executor lambdas all bind
     * to the returned object rather than to the caller's, which is what lets a
     * captured operand's own wrapper go out of scope before ``execute()``:
     *
     * @code
     * cg::Graph g("x");
     * {
     *     cg::CaptureGuard guard(g);
     *     auto tmp = create_zero_tensor<double>("tmp", m, n);   // dies here
     *     cg::gemm(1.0, A, B, 0.0, &tmp);
     *     cg::gemm(1.0, tmp, D, 0.0, &E);
     * }
     * g.execute();                                              // still correct
     * @endcode
     *
     * The stand-in shares storage, so writes through it land in the caller's
     * buffer and the caller reads its results as before. One stand-in per
     * caller wrapper, so repeat captures of the same tensor stay one operand.
     *
     * Four kinds of operand are returned unchanged:
     *
     *  - tensors this graph already owns (``create_tensor`` / ``declare_tensor``),
     *    because their wrapper is graph-owned already;
     *  - **deferred** tensors, which have no storage yet. These are the ones
     *    the graph relocates: Materialization allocates them and MemoryPlanning
     *    re-seats them on an arena slice, both during execute, and a stand-in
     *    taken at capture time would still hold the pre-materialization
     *    pointer. They need no stand-in either, since whatever declared them
     *    (a Workspace, a Pipeline, this Graph) outlives the capture by
     *    construction;
     *  - views a graph's View node maintains, in this graph or any other. The
     *    node re-seats the view on every replay, so a copy taken at capture
     *    holds what its parent had then, which for a declared tensor is only a
     *    placeholder; the graph that made the view keeps it alive, so a loop
     *    body that names one binds the live object (Detail/MaintainedViews.hpp);
     *  - types with no ``shallow_alias()`` (tile-wise sparse tensors have no
     *    single storage block to share), which keep the older "operands must
     *    outlive the graph" contract.
     *
     * What is left is exactly the operands the graph reads and writes but never
     * moves, which is what makes one stand-in safe for a whole replay.
     *
     * @tparam TensorType The operand's type.
     * @param[in] tensor The caller's tensor.
     * @return An owning reference to the stand-in, or empty when the graph
     *         adopted nothing and the caller's own tensor is used directly.
     *         The caller stores it in the operand's TensorHandle and TensorSlot,
     *         so adoption costs one allocation and nothing per node afterwards.
     *
     * One stand-in per caller tensor: while one another graph adopted for @p tensor
     * lives, it is shared rather than a second one made, so every graph that names the
     * tensor agrees on its identity (@ref TensorHandle::tensor_ptr). Each stand-in is
     * recorded with what it stands in for for as long as it lives (Detail/StandIns.hpp),
     * which is how a pass that captures over it later, in this graph or in a loop body it
     * builds, reaches the same operand.
     */
    template <GraphCapturableTensor TensorType>
    std::shared_ptr<void> adopt_operand(TensorType const &tensor);

    /**
     * @brief The id this graph uses for @p tensor, registering it if it has never seen it.
     * @tparam TensorType The tensor type.
     * @param[in] tensor The caller's tensor.
     * @return The existing or newly assigned TensorId.
     *
     * The out-of-capture counterpart of ``CaptureContext::get_or_register``, and deliberately
     * the same registration: storage adopted into a graph-owned stand-in via
     * @ref adopt_operand, the handle's lambdas baked over that stand-in, and the handle filed
     * under the caller's own address too (@ref TensorHandle::caller_ptr) so a lookup by the
     * user-held tensor still finds it. Capture then finds this handle by pointer and reuses it
     * rather than registering a second one.
     *
     * For callers that need a handle to exist before any operation is captured. Metadata set on
     * a tensor (its index spaces) has to have somewhere to live, and the graph's handle is that
     * somewhere.
     *
     * The address cache is checked against the caller's liveness token, exactly as
     * ``CaptureContext::get_or_register`` checks it and for the same reason: an address does not
     * identify a tensor across a destruction. A tensor allocated on top of a dead one would
     * otherwise inherit its id, and metadata set here would land on the wrong handle.
     */
    template <GraphCapturableTensor TensorType>
    TensorId register_operand(TensorType const &tensor);

    // ── Rebind support ──────────────────────────────────────────────────────

    /**
     * @brief Create a TensorSlot for a tensor.
     *
     * Slots are used internally by operation wrappers during capture.
     * Returns a pointer to a stable TensorSlot owned by the graph.
     *
     * @tparam TensorType The tensor type.
     * @param[in] tensor The tensor to create a slot for.
     * @param[in] tensor_id The TensorId of this tensor.
     * @return Pointer to the slot (stable for the lifetime of the graph).
     */
    template <GraphCapturableTensor TensorType>
    TensorSlot *get_or_create_slot(TensorType const &tensor, TensorId tensor_id);

    /**
     * @brief Rebind a tensor slot to point to a different tensor.
     *
     * The new tensor must have the same rank, element type, and dimensions.
     * After rebinding, subsequent execute() calls will use the new tensor.
     *
     * @par A rebind redefines the tensor
     * The slot now holds @p new_tensor as it is, and its contents are the slot's value. The
     * graph's lifecycle for the slot lapses: a tensor declared with @ref declare_zero_tensor,
     * a fill function or a backing is no longer allocated, initialized or freed by the graph,
     * whether its Materialize, Initialize and Free nodes were built before the rebind or the
     * passes run after it. Initialization belongs to storage the graph owns, so an
     * accumulating write into a rebound accumulator adds to whatever the bound tensor holds.
     * The symmetry the graph knew from the previous tensor is replaced by what @p new_tensor
     * declares. What the graph's author said about the slot (its spaces, dim symbols and
     * provenance tag) stays. Rebinding a slot to the tensor it already holds changes nothing.
     * A binding belongs to this process, not to the graph: a graph saved after a rebind writes
     * the slot as it was declared, so the loaded graph allocates and initializes it again.
     *
     * @tparam TensorType The tensor type (must match the original).
     * @param[in] id The TensorId to rebind.
     * @param[in] new_tensor The new tensor to bind to.
     * @throws std::invalid_argument If rank or dimensions don't match.
     * @throws std::out_of_range If no slot exists for this TensorId.
     *
     * @note Refreshes the handle's @ref TensorHandle::dims, @ref TensorHandle::strides and
     *       @ref TensorHandle::data_ptr snapshots from @p new_tensor, and the slot's own
     *       @ref TensorSlot::dims with them. Leaving them stale was latent while dims could
     *       not change and pointer swaps rarely aliased differently; the alias relation is
     *       derived from @ref TensorHandle::data_ptr, so a handle still advertising the
     *       PREVIOUS buffer is how a rebind loses hazard edges. Moving either the address or
     *       the extents therefore also drops this handle's derived alias link, so the next
     *       @ref link_alias_storage re-derives it against what is there now.
     *
     * @note Bumps @ref analysis_version, which is what "rebind is a mutation-declaration
     *       point" means for the caches keyed on it. Deliberately does NOT bump
     *       @ref structure_version: the node set is untouched, and the two counters mean
     *       different things on purpose.
     */
    template <GraphCapturableTensor TensorType>
    void rebind(TensorId id, TensorType &new_tensor);

    /**
     * @brief Rebind a tensor by matching the old tensor's pointer.
     *
     * Finds the slot currently pointing to ``old_tensor`` and redirects it
     * to ``new_tensor``. The new tensor must have the same rank and dimensions.
     * The rebind redefines the tensor, as the ``rebind`` overload taking a TensorId describes.
     *
     * @tparam TensorType The tensor type (must match for both old and new).
     * @param[in] old_tensor The tensor currently bound in the graph.
     * @param[in] new_tensor The new tensor to bind.
     * @throws std::out_of_range If no slot points to old_tensor.
     * @throws std::invalid_argument If rank or dimensions don't match.
     *
     * @code
     * graph.rebind(A1, A2);  // Swap A1 for A2, one line
     * @endcode
     */
    template <GraphCapturableTensor TensorType>
    void rebind(TensorType const &old_tensor, TensorType &new_tensor);

    // ── Interface manifest and manifest-driven binding ──────────────────────

    /**
     * @brief This graph's named, typed, space-annotated, ownership-scoped interface.
     *
     * The formalization of the complement of @ref TensorHandle::is_intermediate. Every
     * handle that is NOT an intermediate and that at least one node reads or writes
     * becomes an entry; a handle nothing touches is not part of the interface and is
     * skipped, and an intermediate never appears at all.
     *
     * Reader and writer sets come from @ref usage, so control-flow subtree uses count: a
     * buffer the parent graph only hands to a ``Loop`` body is reported through
     * effective-IO expansion and is an entry here, which is right - a caller still has to
     * supply it. What does NOT appear is a buffer the body created for itself, because
     * effective-IO's orphan parent handle is a copy of the body's handle and carries the
     * body's ``is_intermediate``.
     *
     * Uses are attributed at BUFFER granularity: @ref UsageAnalysis resolves alias chains,
     * so a slot that is a view of another entry takes its direction from the buffer they
     * share. Conservative and never wrong about whether a caller must supply a slot.
     *
     * @return The manifest. @ref ManifestDirection::InOut entries appear in both
     *         @ref InterfaceManifest::inputs and @ref InterfaceManifest::outputs; both
     *         vectors are ordered by name, then by id.
     *
     * @throws std::invalid_argument If two entries carry the same name, naming both ids.
     *         Binding is by name, so an ambiguous name is an error here rather than a
     *         surprise at bind time.
     * @throws std::invalid_argument If a slot's @ref SpaceId does not resolve in
     *         @ref space_registry, naming the tensor. That is a corrupted annotation, not
     *         a policy question.
     *
     * @note Not const, and not by choice: @ref usage builds through
     *       @ref effective_io, which registers a stable parent handle for a buffer only a
     *       sub-graph touches, and @ref link_alias_storage (run here so
     *       @ref ManifestEntry::aliases_input is complete) mutates handles as well.
     *
     * @note TOP-LEVEL only; it never descends into a ``Loop`` body or a ``Conditional``
     *       branch. Those graphs hold deliberately fresh, default handles - see the
     *       MetadataBoundary contract - so they have no interface of their own, and
     *       nothing here propagates scope into one.
     *
     * @see bind
     * @see InterfaceManifest
     * @versionadded{2.0.0}
     */
    [[nodiscard]] InterfaceManifest manifest();

    /**
     * @brief Bind caller storage to manifest slots by name.
     *
     * Manifest-driven @ref rebind: takes ``(name, tensor)`` pairs, validates each against
     * the named @ref ManifestEntry, and delegates the actual repointing to @ref rebind so
     * slot pointers, impl accessors, and redirect chains are updated in exactly one place.
     * Each slot bound is redefined as the ``rebind`` overload taking a TensorId describes: the
     * caller's tensor, contents included, is the slot's value, and a declared tensor's
     * initialization does not apply to it.
     *
     * @tparam Args Alternating ``std::string``-convertible names and tensor lvalues.
     * @param[in] args The ``(name, tensor)`` pairs, applied left to right.
     *
     * @throws std::invalid_argument If a name is not a manifest entry (the message lists
     *         the names that are), if the dtype, rank, or any dimension disagrees with the
     *         entry, if the incoming tensor carries a graph-side space annotation that
     *         disagrees with the entry's, or if this bind makes two entries share storage
     *         that the manifest does not declare as aliases.
     *
     * @par Extents
     * An axis with no symbol must match the manifest EXACTLY, as @ref rebind requires. An
     * axis @ref annotate_dims gave a symbol is SOLVED instead: the bind reads the extent off
     * the tensor supplied for it, and every other axis in the graph naming that symbol must
     * agree. Two bound tensors disagreeing about one symbol is an error naming the symbol,
     * both slots and both extents. A ragged axis accepts whatever each instance carries.
     *
     * When the solution moves any extent, the bind then re-derives the graph's own
     * intermediates: an intermediate whose producing contraction ties its axes to solved
     * symbols takes new dims by letter propagation from the operands. Only DEFERRED
     * intermediates can be resized that way, which is the design's "bind ... only then
     * materializes intermediates whose dims are symbol expressions"; an already-materialized
     * intermediate whose derived dims moved is an error naming it and both extents. Finally
     * every node's operands are checked for agreement, so an under-annotated graph fails
     * loudly here instead of executing garbage.
     *
     * @par What a moved extent refuses
     * A graph whose GEMMs have already been batched (``BatchedGemm`` / ``GroupedBatchedGemm``
     * nodes) refuses an extent change outright. Batching is a resource decision over one set
     * of shapes, it is never saved, and the load path re-runs it; re-forming those nodes
     * under new extents is that phase's job rather than @ref bind's. Bind before
     * @ref apply, or re-run the batching passes afterwards.
     *
     * Spaces are checked only when the incoming tensor is already registered in this graph
     * and its handle carries an annotation. Annotations live on handles, not on tensors, so
     * a tensor the graph has never seen has nothing to check and is accepted in silence.
     *
     * The aliasing check compares BASE ADDRESSES only, which is sound (an identical base
     * address is provable overlap) and incomplete (two genuinely overlapping slices of one
     * parent are not caught). Structural alias reconstruction, which derives the relation
     * from ``View`` nodes and manifest declarations with no address consulted at all, is
     * what replaces this comparison; see @ref link_alias_structural.
     *
     * A partial bind is legal, exactly as a partial @ref rebind is: slots not named keep
     * whatever storage they already had. @ref unbound_manifest_entries reports what a
     * caller has not supplied; enforcing completeness is the loader's job and arrives with
     * ``load_graph``.
     *
     * @code
     * graph.bind("t2", T2, "fock", F);
     * graph.execute();
     * @endcode
     *
     * @see manifest
     * @see unbound_manifest_entries
     * @versionadded{2.0.0}
     */
    template <typename... Args>
    void bind(Args &&...args) {
        // The pack is walked ONCE, into the same type-erased slot list bind_add builds,
        // because the transaction below has to see every pair before it repoints any of
        // them and a pack cannot be walked twice without writing the walk twice.
        std::vector<PendingBind> slots;
        slots.reserve(sizeof...(Args) / 2);
        collect_bind_pairs(slots, args...);
        run_bind(slots);
    }

    /**
     * @brief Begin a multi-slot bind, to be finished by @ref bind_commit.
     *
     * @ref bind is variadic and cannot be bound to Python, and calling the one-pair spelling
     * once per slot is NOT the same operation: a dim symbol is a constraint ACROSS slots, so
     * a caller moving a problem's extents has to hand over every slot before any of them is
     * reconciled. Binding them one at a time solves each against a half-updated interface and
     * fails with operands that "describe two different problems".
     *
     * These three calls are that transaction, opened up so a caller without variadics can
     * drive it: @ref bind_begin, then @ref bind_add once per slot, then @ref bind_commit.
     * Nothing is repointed until the commit, so a refusal leaves the graph as it was.
     *
     * @note Each added tensor must outlive the commit; only a reference is kept.
     * @see bind_add
     * @see bind_commit
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void bind_begin() { _binding.begin_pending(); }

    /**
     * @brief Add one slot to the bind opened by @ref bind_begin.
     * @tparam TensorType The tensor type.
     * @param[in] name The manifest name of the slot.
     * @param[in] tensor The storage to bind. Must outlive the commit.
     * @throws std::logic_error When no bind is open.
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind_add", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    // clang-format on
    void bind_add(std::string const &name, TensorType &tensor);

    /**
     * @brief Finish the bind opened by @ref bind_begin, as one transaction.
     * @throws std::invalid_argument As @ref bind does, with nothing repointed.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void bind_commit();

    /**
     * @brief Bind ONE named slot, the spelling a binding can carry.
     *
     * @ref bind is variadic, which is right for a C++ caller and unbindable from
     * Python; this is the same operation with one pair, applied through the same
     * solver. Call it once per slot.
     *
     * @tparam TensorType The tensor type.
     * @param[in] name   The manifest name of the slot.
     * @param[in] tensor The storage to bind.
     * @see bind
     * @versionadded{2.0.0}
     */
    template <GraphCapturableTensor TensorType>
    // clang-format off
    APIARY_EXPOSE
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::GeneralRuntimeTensor<float, std::allocator<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::GeneralRuntimeTensor<double, std::allocator<double>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::RuntimeTensorView<float>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::RuntimeTensorView<double>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::RuntimeTensorView<std::complex<float>>)
    APIARY_INSTANTIATE_MEMBER_AS("bind", TensorType = einsums::RuntimeTensorView<std::complex<double>>)
    // clang-format on
    void bind_slot(std::string const &name, TensorType &tensor) {
        bind(name, tensor);
    }

    /**
     * @brief Every manifest binding key, in the manifest's own order.
     * @return The names.
     *
     * The whole @ref InterfaceManifest is a richer object than a binding needs;
     * this is the part a caller binds by, and it is what the Python surface
     * exposes so a driver can walk a loaded graph's interface without the
     * manifest type having to be bound too.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<std::string> manifest_names() { return manifest().names(); }

    /// @brief Every slot of @ref manifest once, in its order: what Python sees as ``manifest()``.
    /// @return The entries, an @c InOut slot once.
    /// @versionadded{2.0.0}
    APIARY_EXPOSE APIARY_RENAME("manifest") [[nodiscard]] std::vector<ManifestEntry> manifest_entries() { return manifest().entries(); }

    /**
     * @brief Bind caller storage to a RANK-0 manifest slot.
     *
     * @ref bind takes tensors, and a rank-0 slot is not one: ``cg::dot(&e, A, B)``
     * registers a bare ``double *`` as a rank-0 handle with no @c TensorImpl and
     * no slot, which is the shape @ref ScalarAccessor exists for. A loaded graph
     * owns a placeholder scalar for such a slot, so without this there would be
     * no way to read the number a replay computes - the one operand class a save
     * could not hand back.
     *
     * @tparam T The scalar type; must match the slot's declared dtype.
     * @param[in] name    The manifest name of the slot.
     * @param[in] storage Where the replay is to write. Must outlive the graph.
     *
     * @throws std::invalid_argument If @p name is not a manifest entry (the
     *         message lists the names that are), if the slot is not rank 0, or
     *         if @p T disagrees with the slot's dtype.
     *
     * Repointing works because @ref ScalarAccessor reads
     * @ref TensorHandle::tensor_ptr on every call rather than copying it when the
     * executor is built, which is exactly the property that file documents.
     * @see bind
     * @versionadded{2.0.0}
     */
    template <typename T>
    void bind_scalar(std::string const &name, T *storage) {
        bind_scalar_impl(name, static_cast<void *>(storage), packed_gemm::get_scalar_type<T>(), sizeof(T));
    }

    /**
     * @brief Supply the per-instance extents of one ragged axis.
     *
     * A ragged axis (see @ref annotate_ragged_dim) has no scalar extent to solve, so this is
     * what a caller hands the graph in place of one: the design's "``bind`` supplies a
     * per-instance extent table rather than a scalar".
     *
     * @param[in] name The manifest name of the slot.
     * @param[in] axis Which axis of that slot the table describes.
     * @param[in] extents One extent per instance of the axis's space, in instance order.
     *
     * @throws std::invalid_argument If @p name is not a manifest entry; if @p axis is past
     *         its rank or is not declared ragged; if @p extents is empty; or if another
     *         table already stored for the SAME space has a different length. The length is
     *         the instance count, which is a property of the space (how many pairs there
     *         are) and not of one operand, so two tables over one space disagreeing about it
     *         describes nothing.
     *
     * @note ACCEPTED and STORED, not yet consumed, and the task is larger than it first
     *       looked. The nodes that read such a table are the grouped/batched ones, and the
     *       original plan was that the resource phase re-forms them at load from the table.
     *       That assumes grouped nodes are a resource-phase PRODUCT. They are not:
     *       ``grouped_batched_gemm`` is a capture-time API and the workload that needs this
     *       (DLPNO) calls it directly, so there is no pre-resource algebraic form underneath
     *       to fall back to. Worse, a grouped batch partitions its members by SHAPE at
     *       capture and reorders the operand lists to match, so moving the extents changes
     *       the partition itself and not merely the numbers in it.
     *
     *       Consuming the table therefore waits on a decision recorded in the design doc:
     *       either capture the per-member algebraic form and add a pass that groups it, or
     *       keep the grouped form and teach it to re-derive its own partition. Until then a
     *       graph containing a grouped node refuses to save, saying so, and the table is
     *       available through @ref ragged_extent_tables and nothing else reads it.
     *
     * @see clear_bindings
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void bind_ragged_extents(std::string const &name, std::size_t axis, std::vector<std::size_t> extents);

    /**
     * @brief Re-derive every graph-owned intermediate's extents from what now writes it.
     *
     * A bind runs this because the tensors it supplies may be a different size; a PASS that
     * repoints an operand at a tensor of a different size has made the same change from the
     * other end, and the intermediates downstream of it describe a graph that no longer
     * exists. @ref passes::BasisTruncation is the case this is public for: it points the
     * algebra at tensors projected into a smaller space, and everything that contraction
     * chain writes on the way is then declared over the space that was replaced.
     *
     * Only storage the graph OWNS is reshaped. A caller's tensor that no longer fits is not
     * this graph's to resize, and the mismatch is reported against the node that reads it.
     *
     * @throws std::invalid_argument When a derived shape cannot be applied (an intermediate
     *         that is already materialized, or one this graph may not resize), or
     *         when a node's operands no longer agree on an extent.
     * @versionadded{2.0.0}
     */
    void rederive_intermediate_extents();

    /**
     * @brief Give one graph-owned intermediate a new shape, or say why it cannot have one.
     *
     * @param[in] id The intermediate.
     * @param[in] dims Its new extents, one per axis of its current rank.
     * @param[in] producer What is asking, named in any refusal so the mistake is findable.
     *
     * The single-tensor form of @ref rederive_intermediate_extents, for the intermediates no
     * derivation reaches. A derivation follows a node's index letters, so an intermediate an
     * OPAQUE node writes has no letters to follow and stays the size it was declared; an
     * energy denominator built by an outer sum is that case, and a caller who annotated its
     * axes with index spaces has already said which of them moved. Nothing but storage this
     * graph owns is reshaped, whichever form asks.
     *
     * @throws std::invalid_argument Under the conditions @ref rederive_intermediate_extents
     *         lists, for this one tensor.
     * @versionadded{2.0.0}
     */
    void resize_intermediate(TensorId id, std::vector<std::size_t> const &dims, std::string_view producer);

    /**
     * @brief Whether this graph decides @p id's extents.
     *
     * True for a tensor the graph made, by a declare or a create, whether or not the caller reads
     * it afterwards, and for any intermediate. A caller's own tensor keeps the extents the caller
     * gave it. A separate question from @c is_intermediate, which says whether the values outlive
     * a replay: a result the graph declared is the graph's to size and the caller's to read.
     *
     * @param[in] id A tensor of this graph.
     * @return The answer; false for an unknown id.
     */
    [[nodiscard]] bool decides_extents(TensorId id) const;

    /**
     * @brief Every ragged extent table @ref bind_ragged_extents has accepted.
     * @return The tables, in the order they were supplied.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::vector<RaggedExtentTable> const &ragged_extent_tables() const noexcept { return _binding.ragged_tables(); }

    /**
     * @brief The ragged extent table stored for one slot's axis.
     * @param[in] name The manifest name the table was supplied under.
     * @param[in] axis The axis it describes.
     * @return The table, or nullptr when none was supplied.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] RaggedExtentTable const *find_ragged_extents(std::string_view name, std::size_t axis) const noexcept;

    /**
     * @brief Manifest slots no @ref bind call has supplied storage for.
     *
     * @return The names, in the manifest's own order.
     *
     * A slot missing from this list has been bound at least once; a slot present in it
     * still holds whatever storage capture gave it, which is correct for a freshly
     * captured graph and is exactly what a loaded graph cannot rely on. A loader is the
     * component that must insist this comes back empty; @ref bind deliberately does not,
     * because partial rebinding is a supported thing to do to a live graph.
     *
     * @see bind
     * @versionadded{2.0.0}
     */
    [[nodiscard]] std::vector<std::string> unbound_manifest_entries();

    /**
     * @brief Forget which manifest slots have been bound.
     *
     * Clears the record @ref unbound_manifest_entries reports from, the storage
     * identities @ref bind checks aliasing against, and the ragged extent tables. For a
     * caller that re-binds a graph to a fresh problem and wants the undeclared-aliasing
     * check to start from nothing.
     *
     * @versionadded{2.0.0}
     */
    void clear_bindings() noexcept;

    /**
     * @brief Attach a scope table published by a declaring @ref Workspace or @ref Pipeline.
     *
     * A capturing graph builds its own handle for a tensor another scope declared, so
     * @ref TensorHandle::ownership would default to ``Graph`` and the manifest would call a
     * workspace tensor graph-scoped. The declaring scope publishes its table and this
     * attaches it, retroactively stamping handles that are already registered and stamping
     * later ones as they register. Attaching the same table twice is a no-op.
     *
     * @param[in] map The table, shared with the declaring scope so a declaration made after
     *            this graph was created still reaches it. Null is ignored.
     *
     * @see TensorScopeMap
     * @versionadded{2.0.0}
     */
    void add_scope_map(TensorScopeMapPtr map);

    /// The scope tables attached by @ref add_scope_map, in attachment order.
    [[nodiscard]] std::vector<TensorScopeMapPtr> const &scope_maps() const noexcept { return _registry.scope_maps(); }

    /**
     * @brief The ownership scope this graph holds for @p ptr, consulting attached tables.
     * @param[in] ptr A tensor object's address (@ref TensorHandle::tensor_ptr).
     * @return The declared scope, or @ref TensorOwnership::Graph when no table names it.
     * @versionadded{2.0.0}
     */
    [[nodiscard]] TensorOwnership scope_for_ptr(void const *ptr) const noexcept;

    /**
     * @brief Update scalar prefactors for an einsum node.
     *
     * Finds the node by NodeId and changes its prefactors through @ref edit, so the node gets an
     * executor built from them and lists C as an input exactly when the new C prefactor reads it.
     * A node whose executor its pass wrote keeps that executor, which does not see the change.
     *
     * @param[in] node_id The NodeId of the einsum node.
     * @param[in] c_pf New C prefactor.
     * @param[in] ab_pf New AB prefactor.
     */
    void update_prefactors(NodeId node_id, PrefactorScalar c_pf, PrefactorScalar ab_pf);

  private:
    /// Run the adopted cleanups and leave the registry: what the destructor does, and what move
    /// assignment does to the contents it replaces.
    void release() noexcept;

    /// Invalidate everything derived from the node list's positions: the dependency lists, the
    /// cached profiler payloads, the validated slot pointers and the position-keyed analyses, and
    /// mark the graph as not executed. The one place that says what a node edit makes stale, called
    /// by every function that adds, removes or reorders nodes.
    void note_node_edit() noexcept;

    /// Give @p node the executor its fields say: a no-op once folded, the one its pass wrote, or
    /// the builder's, with its pre-run hooks ahead of it, its asynchronous start phase wrapped
    /// the same way, and its CPU fallback, when @p placed, kept in step. Throws std::logic_error
    /// when the builder cannot make one and its pass gave none.
    void give_executor(Node &node, bool placed);

    /// Put back a node list taken from @ref nodes before a pass ran, and declare it a node-set
    /// change. Only PassManager's analyze mode does this, to undo a pass it ran to see what it
    /// would do; the caller sorts afterwards.
    friend class PassManager;
    void restore_nodes(std::vector<Node> saved);

    /// Writes the node list directly, for tests that build a state this API refuses so as to
    /// check that a guard catches it; defined only in the tests' own header.
    friend struct detail::GraphBackdoor;

    /// What @ref NodeRunner reaches: the replay state (which names the runner a friend), the
    /// no-bump residency write a CPU fallback makes from a worker thread, and the timings a
    /// replay records. Defined in ``NodeRunner.cpp``.
    friend struct detail::RunnerAccess;

    /// Restores a saved graph, including handle state no pass may set (whether an annotation was
    /// inferred, how a backed tensor starts), which the file recorded.
    friend struct graph_ir::LoaderAccess;

    /// Hands a pipeline's parameter table to the stage graphs it creates.
    friend struct detail::PipelineAccess;

    /// Reads alias links to resolve a view's geometry against its root.
    friend class alias_geometry::StructuralAliasResolver;

    /**
     * @brief Resolve a TensorId through its alias chain to the owning buffer.
     *
     * A view's ``TensorHandle::aliases`` points at its parent; this follows that
     * chain (bounded) and returns the underlying owner's id (or @p id unchanged
     * if it isn't a view). Any analysis that reasons about *which buffer* a node
     * reads/writes asks @ref buffer_of, which follows this and slot redirects
     * both; this alone misses a redirect. Private for that reason, so a pass
     * cannot ask it: the graph's own members, the structural alias resolver
     * and the tests' backdoor are the callers.
     */
    /// The owning tensor of @p id, following alias links to their root.
    ///
    /// **The bound is a cycle detector, not a depth budget, and overrunning it
    /// throws rather than returning.** That distinction is the whole of a bug
    /// this cost a day of: the previous version gave up after a fixed 32 hops
    /// and returned whatever mid-chain id it had reached, which is not a
    /// conservative failure but a silent wrong answer. Two accesses to one
    /// buffer resolve to different owners, the hazard scan finds no conflict
    /// between them, and a threading executor runs them concurrently.
    /// DLPNO-(T0) hit it with one scratch buffer shared by 40 triplets: the
    /// schedule's widest level came out at exactly (triplets - 32), and the
    /// energy came out somewhere different every run.
    ///
    /// Every writer of ``aliases`` imposes a strict order - a view names its
    /// parent, and ``link_alias_storage`` links only to a strictly larger (or
    /// equal-size, lower-id) container - so a cycle is not constructible today
    /// and this throw is unreachable. It is here because the failure it
    /// replaces was invisible, and a chain longer than the tensor count means
    /// one of those writers has stopped being ordered.
    ///
    /// Chains stay short in practice: ``link_alias_storage`` path-compresses
    /// to the root, so only genuinely nested views (a view of a view of a
    /// view) walk more than one hop.
    [[nodiscard]] TensorId resolve_alias(TensorId id) const;

    /// Place this graph in its pipeline, for the profiler hierarchy (Workspace > Pipeline > Graph):
    /// the pipeline and workspace it belongs to, its stage's name, whether the stage is a
    /// ``"graph"`` or a ``"loop"``, and the stage's position.
    void set_stage(std::string const &pipeline, std::string const &workspace, std::string const &stage, std::string const &type,
                   int index) {
        _pipeline_name  = pipeline;
        _workspace_name = workspace;
        _stage_name     = stage;
        _stage_type     = type;
        _stage_index    = index;
    }

    /// Use @p params as this graph's parameter table, and hand it to every graph this one
    /// contains. A node already captured keeps the table it captured, so this runs before
    /// anything is captured: as a stage or a body is created.
    void set_params_ptr(std::shared_ptr<ParamTable> params);

    /// Make @p child, and every graph under it, share this graph's run context. Called where a
    /// body is attached, so its lifecycle nodes and its replays count into the replay of the
    /// graph that holds it.
    void share_run_context(Graph &child);

    /// Record a run's per-node timings, under a single lock acquisition, as a replay ends.
    void record_node_timings(std::vector<NodeTimingSample> &&samples);

    /**
     * @brief Re-seat the cached data pointer of every slot this graph's nodes name on its tensor's current buffer.
     *
     * ``Graph::adopt_operand`` gives a graph a STAND-IN for an operand it does not own: a
     * wrapper that shares the caller's storage block so the caller's own wrapper may die
     * between capture and replay. The stand-in shares the block, not the cached address
     * inside it - ``TensorImpl`` holds its own copy of that - and a Free followed by the next
     * replay's Materialize relocates the block under it. From that replay on the stand-in
     * names memory the block has already freed, which is a read of freed storage for a
     * sub-graph body and, where the allocator has not reused the bytes, a silently correct
     * one.
     *
     * This is where @ref einsums::detail::StorageBase::generation is consumed. ``execute()``
     * runs it before the first node, and a sub-graph body runs it at its own ``execute()``,
     * which is after the parent's Materialize has placed the buffer the body is about to
     * read. A slot whose tensor has not moved costs one comparison.
     *
     * A stand-in is shared by every graph that adopted the same tensor, so every re-seat in the
     * process is serialized: two graphs, or two nodes of one, may reach one stand-in at once.
     *
     * A slot no node names is left alone. The node that replays a body is ordered against the
     * tensors the body's nodes touch, so a stand-in that outlived its readers (a hoisted node
     * took them) may belong to a tensor another thread is freeing.
     *
     * @see TensorSlot::resync_of
     */
    void resync_slot_storage();

    /**
     * @brief Re-seat the adopted stand-ins of @p ids only.
     *
     * For a node that runs outside this graph's own ``execute()`` but reaches its operands
     * through this graph's slots, as a node LoopInvariantHoisting lifts out of a body does. Its
     * dataflow edges order it after the Materialize and Free of the tensors it touches and of
     * no others, so it may read the storage of those alone: a re-seat of the whole graph would
     * read a block another thread is relocating and rewrite a stand-in another node is reading.
     * A redirected id is re-seated through the slot it redirects to.
     *
     * @param[in] ids Tensors of this graph, as the node names them.
     */
    void resync_slot_storage(std::span<TensorId const> ids);

    /**
     * @brief Give every intermediate this graph holds a scratch lease on its storage block.
     *
     * An intermediate is the graph's to free, reuse or hold a tile at a time, so its values mean
     * something only while the graph replays; the lease is what lets a read from outside a replay
     * say so instead of returning whatever the passes left (see @ref einsums::detail::ScratchLease).
     * Run at the start of every @ref execute; each handle is leased once, and a tensor that already
     * carries a lease keeps the one it has.
     */
    void lease_scratch();

    /// A value that moves whenever any graph below this one has a declared edit: each
    /// descendant's analysis version and node count, folded in walk order. A body edit moves the
    /// body's own counter and not this graph's, while this graph's control-flow entries in
    /// @ref usage come from that body, so the cache keys on this as well. Visits only the nodes
    /// that hold a sub-graph, whose positions are re-found when this graph's own version moves.
    [[nodiscard]] std::uint64_t subtree_stamp();

    /// A value that moves whenever the tensors of this graph or any graph below it can have
    /// changed: each graph's analysis version, node count, next tensor id and handle version,
    /// folded in walk order. What the run metrics key their cached scans on.
    [[nodiscard]] std::uint64_t tensor_tree_stamp() const;

    /// Everything a replay does once around @p executor's run: the thread plan, the run metrics
    /// and observer events, sorting, first-run validation, the profiler zone, and the runner the
    /// executor runs each node through.
    void replay(Executor &executor);

    /// A registered handle to change, for this graph's own members and friends. Everything else
    /// reads handles through @ref tensor and changes them through the named methods.
    /// @throws std::out_of_range If no tensor with the given ID exists.
    [[nodiscard]] TensorHandle &mutable_tensor(TensorId id);

    /// The non-throwing @ref mutable_tensor: null when no tensor with the given ID exists.
    [[nodiscard]] TensorHandle *find_mutable_tensor(TensorId id) noexcept;

    /// A change to the graph that can leave a cache describing the graph as it was.
    ///
    /// Each change site names what happened and @ref note decides which caches that makes stale,
    /// so the mapping from change to cache lives in one place. A cache's own rebuild (the sort,
    /// the replay, a memo) still marks itself current where it rebuilds.
    enum class Change : std::uint8_t {
        NodeAppended,          ///< A node was appended: the order is unknown.
        NodeSetChanged,        ///< Nodes were erased, inserted or replaced in an order a pass chose.
        NodeEdited,            ///< A node's fields changed through @ref edit.
        NodesReordered,        ///< The same nodes now sit at different positions.
        BufferIdentityChanged, ///< Which buffer some tensor resolves to may have changed.
        AliasLinksStale,       ///< The address-derived alias links need deriving again.
        AliasesRelinked,       ///< The alias links were just derived again.
        SlotsChanged,          ///< A slot was created or repointed.
        TensorRebound,         ///< A tensor's storage was rebound.
        HandleChanged,         ///< A field of a registered handle changed.
        TimingsRecorded,       ///< New timing samples arrived.
        PassesApplied,         ///< A pass manager ran over the graph.
    };

    /// Make stale every cache @p change can have invalidated.
    void note(Change change) noexcept;

    /// Whether the node order and the dependency lists describe the graph as it stands, bodies
    /// included: what the replay entry points check before deciding to sort.
    [[nodiscard]] bool deps_current();

    /// Reapply every @ref declare_alias declaration onto the handles. Run at the
    /// head of both linking passes, because a declaration is an INPUT to the
    /// derivation and has to survive a relink that starts from a cleared state.
    void apply_declared_aliases();

    /// Re-seat the stand-in behind @p id, through its redirect; the caller holds the re-seat lock.
    void resync_slot(TensorId id);

    // ── rebind() internals ──────────────────────────────────────────────────

    /**
     * @brief The one repointing path, with the exact-extent check under a flag.
     *
     * @param[in] id The slot to repoint.
     * @param[in] new_tensor The storage to repoint it at.
     * @param[in] allow_extent_change Skip the per-axis extent check. Reachable ONLY from
     *            manifest-driven @ref bind, and there only for an entry that declares
     *            symbolic axes, whose extents the bind solver has already checked against
     *            every other slot naming the same symbols (and whose LITERAL axes it
     *            checked exactly). Public @ref rebind always passes false, so the
     *            "dimension mismatch throws" contract every caller relies on is unchanged.
     * @param[in] descend Also repoint every slot in a ``Loop`` body or ``Conditional``
     *            branch that names the SAME tensor object. See @ref rebind_subgraphs;
     *            false only in the recursion, so one repoint is not applied twice.
     */
    template <GraphCapturableTensor TensorType>
    void rebind_impl(TensorId id, TensorType &new_tensor, bool allow_extent_change, bool descend = true);

    /**
     * @brief Repoint every sub-graph slot that names @p old_ptr at @p new_tensor.
     *
     * A ``Loop`` body and a ``Conditional`` branch are separate graphs with their
     * OWN handles and their own slots for the buffers the parent hands them (the
     * MetadataBoundary contract), so a repoint of the parent's slot leaves the
     * body reading the storage it was captured over. That was latent while the
     * only callers swapped one live tensor for another that the body had been
     * captured over too; it is fatal for a LOADED graph, whose bodies name the
     * loader's placeholder storage until a bind moves it.
     *
     * Identity is the tensor OBJECT's address, which is what "the same buffer"
     * means at this layer and is exactly what a body's slot shares with its
     * parent's.
     *
     * @param[in] old_ptr The object the parent's slot named before the repoint.
     * @param[in] new_tensor The storage to repoint at.
     * @param[in] allow_extent_change Passed through; a symbolic bind moves the
     *            extents of a body's slot exactly as it moves the parent's.
     */
    template <GraphCapturableTensor TensorType>
    // NOLINTNEXTLINE(misc-no-recursion): control-flow bodies nest, so the walk over them does too.
    void rebind_subgraphs(void *old_ptr, TensorType &new_tensor, bool allow_extent_change);

    /// Write the refreshed geometry onto @p handle and drop whatever the move
    /// invalidated: the derived alias link when the address or the extents moved,
    /// and the dependency lists with it. Not a template - it depends on nothing
    /// the operand's static type carries - so a rebind of another tensor type
    /// costs no second copy of the invalidation rule.
    void note_rebind_geometry(TensorHandle &handle, void *new_data, std::vector<std::size_t> const &new_dims,
                              std::vector<std::size_t> const &new_strides);

    // ── bind() internals ────────────────────────────────────────────────────
    //
    // Everything that does not depend on the operand's static type lives here
    // rather than in the templates below, so a bind of a fourth tensor type
    // costs no extra instantiation of the validation logic.

    /// The entry @p name selects, or a throw listing every name that exists.
    [[nodiscard]] ManifestEntry const &lookup_manifest_entry(InterfaceManifest const &contract, std::string const &name) const;

    /// Type-erased body of @ref bind_scalar; see that function for the contract.
    void bind_scalar_impl(std::string const &name, void *storage, packed_gemm::ScalarType dtype, std::size_t element_size);

    /// Check an incoming operand's dtype, rank, and extents against @p entry.
    /// Axes @ref ManifestEntry::dim_symbols marks symbolic or ragged are skipped here;
    /// the bind solver owns them.
    void validate_bind_shape(ManifestEntry const &entry, packed_gemm::ScalarType dtype, std::size_t rank,
                             std::vector<std::size_t> const &dims) const;

    /// Check an incoming operand's graph-side space annotation against @p entry.
    /// An empty @p incoming is "unannotated" and passes.
    void validate_bind_spaces(ManifestEntry const &entry, std::vector<SpaceId> const &incoming) const;

    /// Record @p entry as bound to the storage @p span covers, rejecting a bind that
    /// makes two entries share storage the manifest does not declare as aliases, and
    /// installing the alias link for a pair that DOES declare it.
    void note_bound_operand(InterfaceManifest const &contract, ManifestEntry const &entry, BoundSpan const &span);

    /// The byte span used for the undeclared-aliasing check, or an empty span when the
    /// operand has none to offer (a deferred shell, a tile-wise sparse tensor, a zero
    /// extent). Uses @ref detail::strided_byte_span, the same computation
    /// @ref link_alias_storage reasons about containment with.
    template <GraphCapturableTensor TensorType>
    [[nodiscard]] static BoundSpan bind_storage_span(TensorType const &tensor);

    /// Read @p entry's symbolic axes off @p dims into @p solution, checking each symbol
    /// against whatever an earlier slot in the same bind solved it at.
    void solve_bind_dims(DimSolution &solution, ManifestEntry const &entry, std::vector<std::size_t> const &dims) const;

    /// Refuse what a moved extent cannot be done to. Runs BETWEEN the two walks, so a
    /// refusal leaves the graph exactly as it was.
    void prepare_bind_solution(DimSolution const &solution) const;

    /// Re-derive intermediate extents and check every node's operands agree. A no-op
    /// unless @ref DimSolution::extents_changed.
    void finish_bind_solution(DimSolution const &solution);

    /// Record the ``(symbol, space)`` ties @p handle's two annotations imply, refusing a
    /// symbol already tied to a different space. Called from both writers, so the tie is
    /// caught whichever annotation arrives second.
    void record_symbol_space_ties(TensorHandle const &handle);

    /// Push solved extents through the graph, resizing every deferred intermediate whose
    /// producing node ties it to an axis that moved.
    void rederive_owned_extents();

    /// Give one graph-owned tensor its derived extents, or explain why it cannot have them.
    void resize_derived_extent(TensorId id, std::vector<std::size_t> const &derived, std::string_view producer);

    /// Check that every node's operands still agree about their shared extents, so an
    /// under-annotated graph fails here rather than at the kernel.
    void validate_node_extents() const;

    /// @brief The id this graph holds for @p tensor, refusing a tensor it has never seen.
    /// @param[in] tensor The caller's object, checked against its liveness token so a
    ///            recycled address does not answer for the tensor that used to live there.
    /// @param[in] what The metadata the caller was about to read; completes the message.
    /// @return The registered id, never 0.
    /// @throws std::out_of_range When the graph does not know the tensor.
    ///
    /// The shared prologue of the by-object metadata readers, which are const and register
    /// nothing: a tensor the graph has never seen has no handle to carry an annotation.
    template <GraphCapturableTensor TensorType>
    [[nodiscard]] TensorId registered_id_or_throw(TensorType const &tensor, std::string_view what) const;

    /// @brief Heap-allocate a tensor the graph owns and destroys.
    /// @tparam TensorType The tensor type to construct.
    /// @tparam Args Its constructor arguments.
    /// @param[in] args Forwarded to the constructor.
    /// @return The tensor, owned by this graph for the rest of its life.
    ///
    /// The three steps every graph-owned tensor needs - the allocation, the type-erased
    /// deleter that gives the graph the destruction back, and the address set that tells
    /// ``adopt_operand`` this buffer is already the graph's own - written once.
    ///
    /// Recorded as graph-owned (Detail/StandIns.hpp) for exactly its life, forgotten before the
    /// delete so no later allocation at the address is mistaken for it.
    /// Start the run metrics of an outermost replay: the context's high-water mark and the counts
    /// of every backing in the tree.
    void begin_run_metrics();

    /// Hand this graph's node times for the replay that just ran to the run context; @p outermost
    /// marks the root's own, recorded with a null graph.
    void contribute_run_samples(bool outermost);

    /// Finish the run metrics of the outermost replay, which took @p wall_ms.
    void end_run_metrics(double wall_ms);

    template <typename TensorType, typename... Args>
    TensorType *own_tensor(Args &&...args) {
        auto *ptr = new TensorType(std::forward<Args>(args)...);
        _registry.own(ptr, [](void *p) {
            detail::forget_graph_owned(p);
            delete static_cast<TensorType *>(p);
        });
        detail::note_graph_owned(ptr);
        return ptr;
    }

    /// @brief Drop the tensor @ref own_tensor made last, for a declaration refused after it.
    /// @param[in] ptr That tensor.
    void disown_last(void const *ptr) { _registry.disown_last(ptr); }

    /// @brief Check @p backing against @p handle and attach it, as @ref annotate_backing does.
    /// @param[in,out] handle The tensor's handle, registered or about to be.
    /// @param[in] backing The storage.
    /// @throws std::invalid_argument As @ref annotate_backing; @p handle is then unchanged.
    void attach_backing(TensorHandle &handle, TensorBacking backing);
    /// The part of @ref attach_backing for a tiled tensor: checks the storage's tiles against the
    /// tensor's, and makes the tensor hold exactly the stored tiles, each deferred.
    void attach_tiled_backing(TensorHandle &handle, TensorBacking backing, std::function<void(std::string const &)> const &refuse);

    /// @brief What every runtime-rank declaration does: own a deferred tensor, zeroed at
    ///        materialization when @p zero, attach @p backing, and register it.
    /// @tparam T Element type.
    /// @tparam Alloc Allocator.
    /// @param[in] name The tensor's name.
    /// @param[in] dims Its extents.
    /// @param[in] intermediate Whether nothing reads the tensor after ``execute()``.
    /// @param[in] zero Whether it starts at zero.
    /// @param[in] backing Its storage, if any; refused, nothing is declared.
    /// @return The declared tensor.
    template <typename T, typename Alloc>
    GeneralRuntimeTensor<T, Alloc> &declare_deferred_runtime(std::string name, std::vector<size_t> dims, bool intermediate, bool zero,
                                                             std::optional<TensorBacking> backing);

    /// @brief Append the Alloc node that marks an eagerly allocated tensor's lifetime start.
    /// @param[in] id The registered tensor.
    /// @param[in] name The tensor's name, which labels the node.
    /// @param[in] size_bytes The allocation, read by MemoryPlanning.
    ///
    /// The node executes nothing: the storage exists before the graph runs. It is a marker,
    /// and @ref free_tensor's is the matching one at the other end.
    void add_alloc_node(TensorId id, std::string const &name, size_t size_bytes);

    /// @brief Run one bind transaction over already type-erased slots.
    /// @param[in] pending The slots, applied left to right.
    ///
    /// Two walks over the same slots, because a symbol is a constraint ACROSS them: nothing
    /// may be repointed until every extent the caller supplied has been read and reconciled,
    /// or a bind that turns out inconsistent has already left half the graph pointing at the
    /// new problem. Both spellings of the operation are this - the variadic @ref bind, which
    /// type-erases its pack here, and the @ref bind_begin / @ref bind_add / @ref bind_commit
    /// transaction, whose list is already in this form.
    void run_bind(std::vector<PendingBind> const &pending);

    /// One ``(name, tensor)`` pair, type-erased into the two steps a bind runs over it.
    template <GraphCapturableTensor TensorType>
    [[nodiscard]] PendingBind make_pending_bind(std::string const &name, TensorType &tensor);

    /// Walk a @ref bind pack once, turning each ``(name, tensor)`` pair into a @ref PendingBind.
    template <GraphCapturableTensor TensorType, typename... Rest>
    void collect_bind_pairs(std::vector<PendingBind> &out, std::string const &name, TensorType &tensor, Rest &&...rest) {
        out.push_back(make_pending_bind(name, tensor));
        if constexpr (sizeof...(Rest) > 0) {
            collect_bind_pairs(out, std::forward<Rest>(rest)...);
        }
    }

    /// First walk: validate the shape of one pair and feed its symbols to the solver.
    template <GraphCapturableTensor TensorType>
    void bind_collect_one(InterfaceManifest const &contract, DimSolution &solution, std::string const &name, TensorType &tensor);

    /// Second walk: repoint one ``(name, tensor)`` pair. See @ref bind for the contract.
    template <GraphCapturableTensor TensorType>
    void bind_one(InterfaceManifest const &contract, DimSolution const &solution, std::string const &name, TensorType &tensor);

    /// One space-typed TILED shape, resolved against the space table's tilings.
    struct ResolvedTiledShape {
        std::vector<std::vector<int>> tile_sizes;
        std::vector<SpaceId>          spaces;
        std::vector<std::string>      symbols;
        bool                          any_space{false};
    };

    /// @brief Turn a space-typed tiled shape into tile sizes plus the annotations it implies.
    /// @param[in] shape The caller's shape.
    /// @param[in] name The tensor's name, for the error message.
    /// @return The resolved shape.
    /// @throws std::invalid_argument When an axis has neither a tiling of its own nor a space
    ///         with a canonical one, or when the two disagree about the total.
    [[nodiscard]] ResolvedTiledShape resolve_tiled_shape(std::vector<SpaceTiling> const &shape, std::string const &name) const;

    /// One space-typed shape, resolved against the space table's extents.
    struct ResolvedSpaceShape {
        std::vector<std::size_t> dims;
        std::vector<SpaceId>     spaces;
        std::vector<std::string> symbols;
        bool                     any_space{false};
    };

    /// @brief Turn a space-typed shape into dims plus the annotations it implies.
    /// @param[in] shape The caller's shape.
    /// @param[in] name The tensor's name, for the error message.
    /// @return The resolved shape.
    /// @throws std::invalid_argument When a space has no usable extent.
    [[nodiscard]] ResolvedSpaceShape resolve_space_shape(std::vector<SpaceDim> const &shape, std::string const &name,
                                                         bool need_symbols = true) const;

    /// @brief Apply the annotations a resolved shape implies to a freshly declared tensor.
    /// @param[in] id The tensor.
    /// @param[in] resolved What @ref resolve_space_shape produced.
    void apply_space_shape(TensorId id, ResolvedSpaceShape const &resolved);

    /// @brief Learn what @p handle's dims say about the spaces it is annotated with.
    /// @param[in] handle The freshly annotated handle.
    void learn_space_extents(TensorHandle const &handle);

    /// Run the width planner for @p threads threads. Shared by
    /// @ref plan_threads and the trial re-plan, neither of which may arm.
    bool run_thread_planner(unsigned threads);

    /// Run the trial's re-plan if a replay has recorded timings for it. Called
    /// at the start of a replay, before its wall clock starts, so the replay
    /// that times the re-planned widths does not also time the planner.
    /// @see plan_threads
    void begin_replay_thread_plan();

    /// Advance the thread-plan trial, if one is open. Called at the end of a
    /// completed replay with that replay's wall-clock time. @see plan_threads
    void finish_replay_thread_plan(double replay_ms);

    /// Rebuild _profile_strings for the current node list.
    void rebuild_profile_strings();

    /// Rebuild the position-keyed dependency lists for the current node order.
    void rebuild_deps(EffectiveIoCache &cache);

    /// Partition the current dependency lists into levels.
    /// Split out of rebuild_deps so topological_sort can reach it without
    /// repeating the hazard scan when the sort leaves the node order alone.
    void rebuild_levels();

    /// Walk the node list once and invoke @p emit(producer_pos, consumer_pos)
    /// for every RAW/WAW/WAR hazard edge, keyed by owner TensorId (alias-resolved)
    /// and subtree-aware (effective I/O). The single source of truth for the
    /// data-dependency scan shared by topological_sort (Kahn adjacency) and
    /// rebuild_deps (successor/predecessor lists); defined in Graph/Schedule.cpp
    /// because both instantiations live there.
    template <typename F>
    void for_each_hazard_edge(EffectiveIoCache &cache, F &&emit);
};

// Graph's tensor factories are defined outside the class for the same reason as its
// per-tensor-type members below: the library compiles them once for
// EINSUMS_CG_ELEMENT_TYPES with the default allocator, and any other element type
// or allocator instantiates them here.
template <typename T, typename Alloc>
auto Graph::create_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate) -> GeneralRuntimeTensor<T, Alloc> & {
    using TensorType = GeneralRuntimeTensor<T, Alloc>;
    auto *ptr        = own_tensor<TensorType>(name, std::move(dims));

    // ``intermediate`` controls DeadNodeElimination: a graph-owned
    // intermediate with no in-graph consumer is prunable, but a
    // user-visible result (one a caller holds a Python handle to and reads
    // after execute, e.g. the numpy-ergonomics operators' outputs) must
    // be kept even when nothing downstream in the graph reads it.
    auto handle            = make_handle(*ptr, 0);
    handle.is_intermediate = intermediate;
    auto id                = register_tensor(std::move(handle));

    add_alloc_node(id, name, ptr->size() * sizeof(T));
    return *ptr;
}
template <typename T, typename Alloc>
auto Graph::create_zero_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate) -> GeneralRuntimeTensor<T, Alloc> & {
    auto &t = create_runtime_tensor<T, Alloc>(std::move(name), std::move(dims), intermediate);
    t.zero();
    return t;
}
template <typename T, typename Alloc>
auto Graph::create_zero_runtime_tensor(std::string name, std::initializer_list<std::size_t> dims, bool intermediate)
    -> GeneralRuntimeTensor<T, Alloc> & {
    return create_zero_runtime_tensor<T, Alloc>(std::move(name), std::vector<std::size_t>(dims), intermediate);
}
template <typename T, typename Alloc>
auto Graph::create_zero_runtime_tensor(std::string name, std::vector<SpaceDim> const &shape, bool intermediate)
    -> GeneralRuntimeTensor<T, Alloc> & {
    auto  resolved = resolve_space_shape(shape, name, /*need_symbols=*/false);
    auto &t        = create_zero_runtime_tensor<T, Alloc>(std::move(name), resolved.dims, intermediate);
    resolved.symbols.clear();
    apply_space_shape(find_tensor_id_by_ptr(&t), resolved);
    return t;
}
template <typename T, typename Alloc>
auto Graph::declare_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate, std::optional<TensorBacking> backing)
    -> GeneralRuntimeTensor<T, Alloc> & {
    return declare_deferred_runtime<T, Alloc>(std::move(name), std::move(dims), intermediate, false, std::move(backing));
}
template <typename T, typename Alloc>
auto Graph::declare_runtime_tensor(std::string name, TensorBacking backing, bool intermediate) -> GeneralRuntimeTensor<T, Alloc> & {
    if (backing.write && !backing.update) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "Graph '{}': declare tensor '{}' from {}: a write backing takes its shape from the tensor, so give the "
                                "tensor's extents",
                                _name, name, backing.describe());
    }
    auto dims = backing.dims;
    return declare_deferred_runtime<T, Alloc>(std::move(name), std::move(dims), intermediate, false, std::move(backing));
}
template <typename T, typename Alloc>
auto Graph::declare_deferred_runtime(std::string name, std::vector<size_t> dims, bool intermediate, bool zero,
                                     std::optional<TensorBacking> backing) -> GeneralRuntimeTensor<T, Alloc> & {
    using TensorType = GeneralRuntimeTensor<T, Alloc>;
    auto *ptr        = own_tensor<TensorType>(typename TensorType::DeferredAlloc{}, name, std::move(dims));

    auto handle            = make_deferred_handle(ptr);
    handle.is_intermediate = intermediate;
    if (zero) {
        handle.init_kind = InitKind::Zero;
        ptr->set_pending_init(PendingInit::Zero);
    }
    // Without this a bind CANNOT move this tensor's extents, whatever its dim symbols
    // say: resize_derived_extent requires it as well as the deferred state, so a
    // runtime-rank intermediate without it was refused with a message blaming the
    // storage. The static-rank declare_tensor sets it too.
    handle.resizable = true;
    if (backing) {
        try {
            attach_backing(handle, std::move(*backing));
        } catch (...) {
            disown_last(ptr);
            throw;
        }
    }
    register_tensor(std::move(handle));
    // No Alloc node, MaterializationPass inserts Materialize + Initialize.
    return *ptr;
}
template <typename T, typename Alloc>
auto Graph::declare_runtime_tensor(std::string name, std::initializer_list<std::size_t> dims, bool intermediate,
                                   std::optional<TensorBacking> backing) -> GeneralRuntimeTensor<T, Alloc> & {
    return declare_runtime_tensor<T, Alloc>(std::move(name), std::vector<std::size_t>(dims), intermediate, std::move(backing));
}
template <typename T, typename Alloc>
auto Graph::declare_zero_runtime_tensor(std::string name, std::vector<SpaceDim> const &shape, bool intermediate,
                                        std::optional<TensorBacking> backing) -> GeneralRuntimeTensor<T, Alloc> & {
    auto const resolved = resolve_space_shape(shape, name);
    auto      &t        = declare_zero_runtime_tensor<T, Alloc>(std::move(name), resolved.dims, intermediate, std::move(backing));
    apply_space_shape(find_tensor_id_by_ptr(&t), resolved);
    return t;
}
template <typename T, typename Alloc>
auto Graph::declare_runtime_tensor(std::string name, std::vector<SpaceDim> const &shape, bool intermediate,
                                   std::optional<TensorBacking> backing) -> GeneralRuntimeTensor<T, Alloc> & {
    auto const resolved = resolve_space_shape(shape, name);
    auto      &t        = declare_runtime_tensor<T, Alloc>(std::move(name), resolved.dims, intermediate, std::move(backing));
    apply_space_shape(find_tensor_id_by_ptr(&t), resolved);
    return t;
}
template <typename T, typename Alloc>
auto Graph::declare_zero_runtime_tensor(std::string name, std::vector<size_t> dims, bool intermediate, std::optional<TensorBacking> backing)
    -> GeneralRuntimeTensor<T, Alloc> & {
    return declare_deferred_runtime<T, Alloc>(std::move(name), std::move(dims), intermediate, true, std::move(backing));
}
template <typename T, typename Alloc>
auto Graph::declare_zero_runtime_tensor(std::string name, std::initializer_list<std::size_t> dims, bool intermediate,
                                        std::optional<TensorBacking> backing) -> GeneralRuntimeTensor<T, Alloc> & {
    return declare_zero_runtime_tensor<T, Alloc>(std::move(name), std::vector<std::size_t>(dims), intermediate, std::move(backing));
}
template <typename T>
auto Graph::declare_zero_tiled_tensor(std::string name, std::vector<std::vector<int>> tile_sizes, bool intermediate)
    -> TiledRuntimeTensor<T> & {
    using TensorType = TiledRuntimeTensor<T>;
    auto *ptr        = own_tensor<TensorType>(std::move(name), std::move(tile_sizes));

    // An empty shell reads as vacuously materialized, which is one of the two things
    // make_deferred_handle is here to override.
    auto handle            = make_deferred_handle(ptr);
    handle.is_intermediate = intermediate;
    handle.init_kind       = InitKind::Zero;
    register_tensor(std::move(handle));
    // No Alloc node, MaterializationPass inserts Materialize + Initialize.
    return *ptr;
}
template <typename T>
auto Graph::declare_zero_tiled_tensor(std::string name, std::vector<SpaceTiling> const &shape, bool intermediate)
    -> TiledRuntimeTensor<T> & {
    auto const         resolved = resolve_tiled_shape(shape, name);
    auto              &t        = declare_zero_tiled_tensor<T>(std::move(name), resolved.tile_sizes, intermediate);
    ResolvedSpaceShape carried;
    carried.spaces    = resolved.spaces;
    carried.symbols   = resolved.symbols;
    carried.any_space = resolved.any_space;
    apply_space_shape(find_tensor_id_by_ptr(&t), carried);
    return t;
}
template <typename T, typename Alloc>
auto Graph::scratch_runtime(std::string name, std::vector<size_t> dims) -> GeneralRuntimeTensor<T, Alloc> & {
    return declare_runtime_tensor<T, Alloc>(std::move(name), std::move(dims), /*intermediate=*/true);
}
template <typename T, typename Alloc>
auto Graph::scratch_zero_runtime(std::string name, std::vector<size_t> dims) -> GeneralRuntimeTensor<T, Alloc> & {
    return declare_zero_runtime_tensor<T, Alloc>(std::move(name), std::move(dims), /*intermediate=*/true);
}
template <typename T, typename Alloc>
auto Graph::declare_internal_tensor(std::string name, std::vector<size_t> dims) -> GeneralRuntimeTensor<T, Alloc> & {
    auto &t = declare_runtime_tensor<T, Alloc>(std::move(name), std::move(dims), /*intermediate=*/true);
    if (auto *handle = find_mutable_tensor(find_tensor_id_by_ptr(&t)); handle != nullptr) {
        handle->materialize_on_execute = true;
    }
    return t;
}

#define EINSUMS_GRAPH_ELEMENT_MEMBERS(PREFIX, T)                                                                                           \
    PREFIX auto Graph::create_runtime_tensor<T, std::allocator<T>>(std::string name, std::vector<size_t> dims, bool intermediate)          \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::create_zero_runtime_tensor<T, std::allocator<T>>(std::string name, std::vector<size_t> dims, bool intermediate)     \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::create_zero_runtime_tensor<T, std::allocator<T>>(                                                                   \
        std::string name, std::initializer_list<std::size_t> dims, bool intermediate) -> GeneralRuntimeTensor<T, std::allocator<T>> &;     \
    PREFIX auto Graph::create_zero_runtime_tensor<T, std::allocator<T>>(                                                                   \
        std::string name, std::vector<SpaceDim> const &shape, bool intermediate) -> GeneralRuntimeTensor<T, std::allocator<T>> &;          \
    PREFIX auto Graph::declare_runtime_tensor<T, std::allocator<T>>(std::string name, std::vector<size_t> dims, bool intermediate,         \
                                                                    std::optional<TensorBacking> backing)                                  \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_runtime_tensor<T, std::allocator<T>>(std::string name, std::initializer_list<std::size_t> dims,             \
                                                                    bool intermediate, std::optional<TensorBacking> backing)               \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_zero_runtime_tensor<T, std::allocator<T>>(std::string name, std::vector<SpaceDim> const &shape,             \
                                                                         bool intermediate, std::optional<TensorBacking> backing)          \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_runtime_tensor<T, std::allocator<T>>(std::string name, TensorBacking backing, bool intermediate)            \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_runtime_tensor<T, std::allocator<T>>(std::string name, std::vector<SpaceDim> const &shape,                  \
                                                                    bool intermediate, std::optional<TensorBacking> backing)               \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_zero_runtime_tensor<T, std::allocator<T>>(std::string name, std::vector<size_t> dims, bool intermediate,    \
                                                                         std::optional<TensorBacking> backing)                             \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_zero_runtime_tensor<T, std::allocator<T>>(std::string name, std::initializer_list<std::size_t> dims,        \
                                                                         bool intermediate, std::optional<TensorBacking> backing)          \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_deferred_runtime<T, std::allocator<T>>(std::string name, std::vector<size_t> dims, bool intermediate,       \
                                                                      bool zero, std::optional<TensorBacking> backing)                     \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_zero_tiled_tensor<T>(std::string name, std::vector<std::vector<int>> tile_sizes, bool intermediate)         \
        -> TiledRuntimeTensor<T> &;                                                                                                        \
    PREFIX auto Graph::declare_zero_tiled_tensor<T>(std::string name, std::vector<SpaceTiling> const &shape, bool intermediate)            \
        -> TiledRuntimeTensor<T> &;                                                                                                        \
    PREFIX auto Graph::scratch_runtime<T, std::allocator<T>>(std::string name, std::vector<size_t> dims)                                   \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::scratch_zero_runtime<T, std::allocator<T>>(std::string name, std::vector<size_t> dims)                              \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;                                                                                   \
    PREFIX auto Graph::declare_internal_tensor<T, std::allocator<T>>(std::string name, std::vector<size_t> dims)                           \
        -> GeneralRuntimeTensor<T, std::allocator<T>> &;
#define EINSUMS_EXTERN_GRAPH_ELEMENT_MEMBERS(T) EINSUMS_GRAPH_ELEMENT_MEMBERS(extern template EINSUMS_EXPORT, T)
EINSUMS_CG_ELEMENT_TYPES(EINSUMS_EXTERN_GRAPH_ELEMENT_MEMBERS)
#undef EINSUMS_EXTERN_GRAPH_ELEMENT_MEMBERS

// Graph's per-tensor-type members are defined outside the class, so they are not
// implicitly inline and an explicit instantiation declaration can suppress them:
// the library compiles them once for EINSUMS_CG_COMMON_TENSOR_TYPES, and any other
// tensor type instantiates them here.
template <GraphCapturableTensor TensorType>
auto Graph::annotate_spaces(TensorType const &tensor, std::vector<SpaceId> spaces) -> void {
    annotate_spaces(register_operand(tensor), std::move(spaces));
}
template <GraphCapturableTensor TensorType>
auto Graph::tensor_spaces(TensorType const &tensor) const -> std::vector<SpaceId> const & {
    return tensor_spaces(registered_id_or_throw(tensor, "index spaces"));
}
template <GraphCapturableTensor TensorType>
auto Graph::annotate_tag(TensorType const &tensor, ProvenanceTag tag) -> void {
    annotate_tag(register_operand(tensor), std::move(tag));
}
template <GraphCapturableTensor TensorType>
auto Graph::tensor_tag(TensorType const &tensor) const -> ProvenanceTag const & {
    return tensor_tag(registered_id_or_throw(tensor, "provenance tag"));
}
template <GraphCapturableTensor TensorType>
auto Graph::annotate_backing(TensorType const &tensor, TensorBacking backing) -> void {
    annotate_backing(register_operand(tensor), std::move(backing));
}
template <GraphCapturableTensor TensorType>
auto Graph::tensor_backing(TensorType const &tensor) const -> std::optional<TensorBacking> {
    return tensor_backing(registered_id_or_throw(tensor, "backing"));
}
template <GraphCapturableTensor TensorType>
auto Graph::annotate_dims(TensorType const &tensor, std::vector<std::string> symbols) -> void {
    annotate_dims(register_operand(tensor), std::move(symbols));
}
template <GraphCapturableTensor TensorType>
auto Graph::annotate_ragged_dim(TensorType const &tensor, std::size_t axis, std::string_view space_name) -> void {
    annotate_ragged_dim(register_operand(tensor), axis, space_name);
}
template <GraphCapturableTensor TensorType>
auto Graph::tensor_dim_symbols(TensorType const &tensor) const -> std::vector<std::string> const & {
    return tensor_dim_symbols(registered_id_or_throw(tensor, "dim symbols"));
}
template <GraphCapturableTensor TensorType>
auto Graph::adopt_operand(TensorType const &tensor) -> std::shared_ptr<void> {
    using Clean = std::remove_cvref_t<TensorType>;

    if constexpr (!requires(Clean const &t) { t.shallow_alias(); }) {
        return {};
    } else {
        if (_registry.owns(static_cast<void const *>(&tensor))) {
            return {};
        }
        if (detail::is_maintained_view(static_cast<void const *>(&tensor))) {
            return {};
        }
        if constexpr (requires(Clean const &t) { t.is_materialized(); }) {
            if (!tensor.is_materialized()) {
                return {};
            }
        }
        std::weak_ptr<void> const token = detail::liveness_token_of(tensor);
        if (auto shared = detail::stand_in_for(static_cast<void const *>(&tensor), token)) {
            return shared;
        }
        // make_shared, not shared_ptr(new ...): one allocation for the
        // object, its record and the control block rather than several.
        // Capture allocates one of these per distinct operand, so the
        // difference shows up in BenchmarkGraphOverhead.
        //
        // Built through the tagged constructor, never from the prvalue
        // shallow_alias() returns: these types have no move constructor, so
        // the block would bind that prvalue to the COPY constructor and
        // hold a deep copy that shares nothing. See
        // einsums::detail::SharedStorageTag. Views own no storage, so their
        // plain copy already aliases.
        std::shared_ptr<detail::AdoptedOperand<Clean>> block;
        if constexpr (requires { Clean(::einsums::detail::SharedStorageTag{}, tensor); }) {
            block = std::make_shared<detail::AdoptedOperand<Clean>>(::einsums::detail::SharedStorageTag{}, tensor);
        } else {
            block = std::make_shared<detail::AdoptedOperand<Clean>>(tensor);
        }
        std::shared_ptr<void> stand_in(block, &block->tensor);
        // The caller's address stays the identity only where it cannot be reused while a handle
        // names it: a tensor some graph owns, or one whose type cannot tell a reuse apart anyway.
        auto *const caller = const_cast<Clean *>(&tensor);
        void *const identity =
            detail::untracked(token) || detail::is_graph_owned(caller) ? static_cast<void *>(caller) : static_cast<void *>(&block->tensor);
        block->mark.mark(&block->tensor, identity, caller, token, stand_in);
        return stand_in;
    }
}
template <GraphCapturableTensor TensorType>
auto Graph::register_operand(TensorType const &tensor) -> TensorId {
    void *ptr = const_cast<void *>(static_cast<void const *>(&tensor));

    std::weak_ptr<void> const token = detail::liveness_token_of(tensor);

    if (TensorId const existing = live_tensor_id_by_ptr(ptr, token); existing != 0) {
        return existing;
    }

    // An operand adopted here gets a stand-in, shared with every other graph that adopted the same
    // tensor, and an operand that already IS a stand-in (a pass captures over the stand-in, since
    // the caller's tensor may be gone) is that stand-in's operand. Either way the record says what
    // the handle is identified by and what the caller knew it as.
    std::shared_ptr<void>          owner;
    std::optional<detail::StandIn> adopted = detail::stand_in_of(ptr);
    if (adopted) {
        owner = adopted->owner;
    } else if ((owner = adopt_operand(tensor))) {
        adopted = detail::stand_in_of(owner.get());
    }

    void               *identity     = ptr;
    void               *caller       = nullptr;
    std::weak_ptr<void> caller_token = token;
    if (adopted) {
        identity     = adopted->identity;
        caller       = adopted->caller != identity ? adopted->caller : nullptr;
        caller_token = adopted->caller_token;
        // Registered here already under that identity, through the caller's object or another
        // capture over the stand-in. Only a handle that provably IS this operand: the address may
        // be the caller's, and a tensor allocated there since registers with an untracked token,
        // which the ordinary by-address match would take for this one.
        if (TensorId const existing = find_tensor_id_by_ptr(identity); existing != 0) {
            TensorHandle const *held = find_tensor(existing);
            if (held != nullptr && (held->owner == owner || (!detail::untracked(held->caller_token) && !detail::untracked(caller_token) &&
                                                             detail::same_tensor(held->caller_token, caller_token)))) {
                return existing;
            }
        }
    }

    using Clean = std::remove_cvref_t<TensorType>;
    auto &bound = owner ? *static_cast<Clean *>(owner.get()) : const_cast<Clean &>(tensor);

    auto handle         = make_handle(bound, 0, identity);
    handle.owner        = std::move(owner);
    handle.caller_ptr   = caller;
    handle.caller_token = std::move(caller_token);
    return register_tensor(std::move(handle));
}
template <GraphCapturableTensor TensorType>
auto Graph::get_or_create_slot(TensorType const &tensor, TensorId tensor_id) -> TensorSlot * {
    auto it = _registry.slots().find(tensor_id);
    if (it != _registry.slots().end()) {
        return it->second.get();
    }
    auto slot          = std::make_unique<TensorSlot>();
    slot->ptr          = const_cast<void *>(static_cast<void const *>(&tensor));
    slot->impl_of      = slot_impl_accessor<TensorType>();
    slot->resync_of    = slot_resync_accessor<TensorType>();
    slot->tensor_id    = tensor_id;
    slot->name         = tensor.name();
    slot->rank         = detail::tensor_rank(tensor);
    slot->element_size = sizeof(typename std::remove_cvref_t<TensorType>::ValueType);
    slot->dims         = detail::tensor_dims(tensor);
    // If capture adopted a stand-in for this operand, the handle owns it and
    // the slot must point at it and share that ownership: the slot outlives
    // the caller's wrapper, and pointing at a wrapper that may be destroyed
    // is exactly what operand adoption exists to avoid.
    if (auto const *handle = find_tensor(tensor_id); handle != nullptr && handle->owner) {
        slot->ptr   = handle->owner.get();
        slot->owner = handle->owner;
    }

    auto *raw                    = slot.get();
    _registry.slots()[tensor_id] = std::move(slot);
    note(Change::SlotsChanged);
    return raw;
}
template <GraphCapturableTensor TensorType>
auto Graph::rebind(TensorId id, TensorType &new_tensor) -> void {
    rebind_impl(id, new_tensor, /*allow_extent_change=*/false);
}
template <GraphCapturableTensor TensorType>
auto Graph::rebind(TensorType const &old_tensor, TensorType &new_tensor) -> void {
    void *old_ptr = const_cast<void *>(static_cast<void const *>(&old_tensor));

    // Find the slot and TensorId for old_tensor. After a pass redirect
    // (CSE, PermuteFusion) several slots share one pointer; prefer the
    // surviving tensor's id so redirected followers propagate, rather
    // than whichever duplicate the map yields first.
    bool     have_fallback = false;
    TensorId fallback{};
    for (auto &[id, slot] : _registry.slots()) {
        if (slot->ptr == old_ptr) {
            if (!_registry.redirects().contains(id)) {
                rebind(id, new_tensor);
                return;
            }
            if (!have_fallback) {
                fallback      = id;
                have_fallback = true;
            }
        }
    }
    if (have_fallback) {
        rebind(fallback, new_tensor);
        return;
    }

    // Also check the tensor table in case no slot exists yet (tensor registered but never
    // captured via slot).
    if (TensorId const id = find_tensor_id_by_ptr(old_ptr); id != 0) {
        // Create a slot for this tensor so rebind(TensorId, ...) works
        get_or_create_slot(old_tensor, id);
        rebind(id, new_tensor);
        return;
    }

    EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': no tensor matching '{}' found for rebind", _name, old_tensor.name());
}
template <GraphCapturableTensor TensorType>
auto Graph::bind_add(std::string const &name, TensorType &tensor) -> void {
    _binding.add_pending(make_pending_bind(name, tensor));
}
template <GraphCapturableTensor TensorType>
auto Graph::rebind_impl(TensorId id, TensorType &new_tensor, bool allow_extent_change, bool descend) -> void {
    auto it = _registry.slots().find(id);
    if (it == _registry.slots().end()) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': no slot for tensor id {}", _name, id);
    }
    auto *slot = it->second.get();
    // What this slot named BEFORE the repoint, which is how a sub-graph's slot for the
    // same operand is recognised.
    //
    // The HANDLE's identity, not the slot's pointer: the identity is what a parent and every
    // body that names the operand agree on, and the slot points at the object it reads, which
    // for an adopted tensor some graph owns is the stand-in rather than the identity.
    void *const old_ptr = [&]() -> void * {
        TensorHandle const *handle = find_tensor(id);
        return handle != nullptr && handle->tensor_ptr != nullptr ? handle->tensor_ptr : slot->ptr;
    }();

    // Validate rank, read from the type when it carries ::Rank,
    // otherwise from the live runtime-rank tensor. Rank is never relaxed:
    // a symbol renames an extent, it does not add or remove an axis.
    std::size_t const new_rank = detail::tensor_rank(new_tensor);
    if (new_rank != slot->rank) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph '{}': rebind tensor '{}': rank mismatch ({} vs {})", _name, slot->name,
                                new_rank, slot->rank);
    }

    std::vector<std::size_t> const new_dims    = detail::tensor_dims(new_tensor);
    std::vector<std::size_t> const new_strides = detail::tensor_strides(new_tensor);

    // Validate dimensions
    if (!allow_extent_change) {
        for (size_t d = 0; d < slot->rank; d++) {
            if (new_dims[d] != slot->dims[d]) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "Graph '{}': rebind tensor '{}': dim {} mismatch ({} vs {})", _name,
                                        slot->name, d, new_dims[d], slot->dims[d]);
            }
        }
    }

    slot->ptr       = const_cast<void *>(static_cast<void const *>(&new_tensor));
    slot->impl_of   = slot_impl_accessor<TensorType>();
    slot->resync_of = slot_resync_accessor<TensorType>();
    slot->name      = new_tensor.name();
    slot->dims      = new_dims;

    // Tensor names feed the cached profiler annotations, a fresh pointer has not been through the
    // slot check yet, and rebinding is a mutation-declaration point (see analysis_version).
    note(Change::TensorRebound);

    // An explicit rebind of a merged-away tensor overrides its pass
    // redirect; otherwise a later rebind of the survivor would stomp it.
    _registry.redirects().erase(id);

    // Slots that a pass redirected to this tensor (CSE duplicates,
    // fused permute outputs) must follow the new buffer.
    for (auto const &[f, t] : _registry.redirects()) {
        if (t == id) {
            if (auto *fs = find_slot(f)) {
                fs->ptr       = slot->ptr;
                fs->impl_of   = slot->impl_of;
                fs->resync_of = slot->resync_of;
            }
        }
    }

    // Update the TensorHandle too
    auto th_it = _registry.handles().find(id);
    if (th_it != _registry.handles().end()) {
        // Binding a slot to the object it already reads is no redefinition: the tensor keeps the
        // lifecycle it has, and a declared tensor bound to itself is still the graph's to allocate.
        bool const redefines = th_it->second.live_ptr() != static_cast<void const *>(&new_tensor);
        // The pointer index is keyed on ``tensor_ptr``, so a repoint has to move this
        // handle's entry with it: leaving it behind makes the index answer about the
        // storage the graph was captured over and report the storage it was just
        // rebound to as unregistered, and every by-address lookup on this class reads
        // that index. The old key is dropped only while it still names THIS id -
        // register_tensor's last-registration-wins rule (see TensorRegistry) means an
        // address freed during a capture may already have been reassigned to another
        // tensor, and that later registration is the one that must survive.
        //
        // Every key the handle was filed under goes, its caller's address and its stand-in's
        // included: the handle names the new tensor from here on, under the new tensor's address
        // alone. Its stand-in stays alive through the slot for whatever was built over it.
        for (void const *const previous :
             {static_cast<void const *>(th_it->second.tensor_ptr), static_cast<void const *>(th_it->second.caller_ptr),
              static_cast<void const *>(th_it->second.owner.get())}) {
            if (previous == nullptr) {
                continue;
            }
            _registry.unindex(id, previous);
        }
        th_it->second.caller_ptr = nullptr;
        th_it->second.owner.reset();
        th_it->second.tensor_ptr = slot->ptr;
        if (th_it->second.tensor_ptr != nullptr) {
            _registry.index(th_it->second.tensor_ptr, id);
        }
        // The token is the LIFETIME of whatever ``tensor_ptr`` names, so it moves with
        // the pointer or the pair describes a tensor that never existed: the new
        // object's address paired with the previous object's lifetime. Every by-object
        // lookup checks the two together (see live_tensor_id_by_ptr), so a handle left
        // holding the old token disowns the tensor it was just rebound to.
        th_it->second.caller_token = detail::liveness_token_of(new_tensor);
        th_it->second.ops          = &tensor_ops_for<TensorType>;
        // A rebind redefines the tensor: the bound tensor's contents are its value. What the graph
        // knew from the tensor it replaced goes with it (how to initialize it, whether it still
        // needs storage, the symmetry it declared); what the graph's author said about the slot
        // (spaces, dim symbols, tag) stays. Without this, a bind made before the passes run, as
        // bind's documentation recommends, had Materialization give the caller's tensor an
        // Initialize that zeroed its contents on every replay.
        if (redefines) {
            if (!th_it->second.caller_bound) {
                th_it->second.declared = {th_it->second.alloc_state, th_it->second.init_kind};
            }
            th_it->second.caller_bound = true;
            th_it->second.init_kind    = InitKind::None;
            th_it->second.custom_init  = nullptr;
            if constexpr (requires { new_tensor.is_materialized(); }) {
                th_it->second.alloc_state = new_tensor.is_materialized() ? AllocState::Materialized : AllocState::Deferred;
            } else {
                th_it->second.alloc_state = AllocState::Materialized;
            }
            th_it->second.symmetry_hint =
                th_it->second.ops->declared_symmetry != nullptr ? th_it->second.ops->declared_symmetry(th_it->second.live_ptr()) : nullptr;
        }
        th_it->second.name       = new_tensor.name();
        th_it->second.name_hash  = std::hash<std::string>{}(new_tensor.name());
        th_it->second.live_token = detail::liveness_token_of(new_tensor);

        // Geometry snapshots. The alias relation, the manifest, and every
        // extent check read these, and nothing else refreshed them.
        void *new_data = nullptr;
        if constexpr (requires { new_tensor.is_materialized(); }) {
            if (new_tensor.is_materialized()) {
                new_data = const_cast<void *>(static_cast<void const *>(new_tensor.data()));
            }
        } else {
            new_data = const_cast<void *>(static_cast<void const *>(new_tensor.data()));
        }
        note_rebind_geometry(th_it->second, new_data, new_dims, new_strides);
    }

    if (descend) {
        rebind_subgraphs(old_ptr, new_tensor, allow_extent_change);
        // Repointing a slot changes what a setup body would read, so whatever it
        // computed is about the previous problem. Placed on the top-level arm only
        // (`descend` is false in the recursion) so one rebind invalidates once, and
        // here rather than in `bind` so a plain `rebind` is covered by the same rule:
        // the graph cannot tell which entry point moved the storage, and neither can
        // the factors that were computed from it.
        invalidate_setup();
    }
}
template <GraphCapturableTensor TensorType>
auto Graph::rebind_subgraphs(void *old_ptr, TensorType &new_tensor, bool allow_extent_change) -> void {
    if (old_ptr == nullptr || old_ptr == static_cast<void const *>(&new_tensor)) {
        return;
    }
    // NOLINTNEXTLINE(misc-no-recursion): see above.
    for_each_subgraph([&](Graph &sub) {
        std::vector<TensorId> matches;
        for (auto const &[id, slot] : sub._registry.slots()) {
            if (slot == nullptr) {
                continue;
            }
            // Identity is the handle's; see the note in rebind_impl for why the slot's own
            // pointer is the wrong thing to compare.
            TensorHandle const *handle = sub.find_tensor(id);
            void const         *ident  = handle != nullptr && handle->tensor_ptr != nullptr ? handle->tensor_ptr : slot->ptr;
            if (ident == old_ptr) {
                matches.push_back(id);
            }
        }
        for (auto const id : matches) {
            sub.rebind_impl(id, new_tensor, allow_extent_change, /*descend=*/false);
        }
        sub.rebind_subgraphs(old_ptr, new_tensor, allow_extent_change);
    });
}
template <GraphCapturableTensor TensorType>
auto Graph::bind_storage_span(TensorType const &tensor) -> BoundSpan {
    if constexpr (requires { tensor.is_materialized(); }) {
        if (!tensor.is_materialized()) {
            return {};
        }
    }
    if constexpr (requires { tensor.is_tiled_tensor(); }) {
        if (tensor.is_tiled_tensor()) {
            return {}; // no single buffer to span
        }
    }
    BoundSpan span;
    if (!detail::strided_byte_span(static_cast<void const *>(tensor.data()), detail::tensor_dims(tensor), detail::tensor_strides(tensor),
                                   sizeof(typename std::remove_cvref_t<TensorType>::ValueType), span.lo, span.hi)) {
        return {};
    }
    return span;
}
template <GraphCapturableTensor TensorType>
auto Graph::registered_id_or_throw(TensorType const &tensor, std::string_view what) const -> TensorId {
    TensorId const id = live_tensor_id_by_ptr(static_cast<void const *>(&tensor), detail::liveness_token_of(tensor));
    if (id == 0) {
        EINSUMS_THROW_EXCEPTION(std::out_of_range, "Graph '{}': tensor '{}' is not registered, so it carries no {}", _name, tensor.name(),
                                what);
    }
    return id;
}
template <GraphCapturableTensor TensorType>
auto Graph::make_pending_bind(std::string const &name, TensorType &tensor) -> PendingBind {
    return PendingBind{.name    = name,
                       .collect = [name, &tensor](Graph &graph, InterfaceManifest const &contract,
                                                  DimSolution &solution) { graph.bind_collect_one(contract, solution, name, tensor); },
                       .apply   = [name, &tensor](Graph &graph, InterfaceManifest const &contract,
                                                  DimSolution const &solution) { graph.bind_one(contract, solution, name, tensor); }};
}
template <GraphCapturableTensor TensorType>
auto Graph::bind_collect_one(InterfaceManifest const &contract, DimSolution &solution, std::string const &name, TensorType &tensor)
    -> void {
    using Clean = std::remove_cvref_t<TensorType>;

    ManifestEntry const &entry = lookup_manifest_entry(contract, name);

    // A bare scalar slot is written through a T*, so a tensor object bound there would have its
    // own bytes overwritten by the first run. Refused here, before the transaction repoints anything.
    if (TensorHandle const *handle = find_tensor(entry.id); handle != nullptr && handle->raw_scalar) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "Graph '{}': bind '{}': the slot holds a bare scalar that its writer fills through a pointer, and a tensor "
                                "cannot stand in for one; hand it a scalar with bind_scalar",
                                _name, name);
    }

    std::size_t const              incoming_rank = detail::tensor_rank(tensor);
    std::vector<std::size_t> const incoming_dims = detail::tensor_dims(tensor);
    validate_bind_shape(entry, packed_gemm::get_scalar_type<typename Clean::ValueType>(), incoming_rank, incoming_dims);
    solve_bind_dims(solution, entry, incoming_dims);

    // Space annotations live on handles, so only a tensor this graph already
    // knows can carry one; anything else is unannotated and skipped.
    if (TensorId const incoming_id = live_tensor_id_by_ptr(static_cast<void const *>(&tensor), detail::liveness_token_of(tensor));
        incoming_id != 0) {
        validate_bind_spaces(entry, tensor_spaces(incoming_id));
    }
}
template <GraphCapturableTensor TensorType>
auto Graph::bind_one(InterfaceManifest const &contract, DimSolution const &solution, std::string const &name, TensorType &tensor) -> void {
    ManifestEntry const &entry = lookup_manifest_entry(contract, name);

    note_bound_operand(contract, entry, bind_storage_span(tensor));

    // A manifest entry that capture never gave a slot (registered as an operand
    // but never reached by an op that builds one) still has to be rebindable;
    // mint the slot from the incoming tensor, whose shape this already validated.
    if (find_slot(entry.id) == nullptr) {
        get_or_create_slot(tensor, entry.id);
    }
    // The controlled relaxation, and its whole reach: an entry that declares no
    // symbol is repointed under exactly the public rebind's exact-extent rule.
    bool const relax = solution.extents_changed && !entry.dim_symbols.empty();
    rebind_impl(entry.id, tensor, relax);
    // Every handle the slot folded, repointed with it. One name is one slot even when more
    // than one capture identity stands behind it, and a fit whose handle was left pointing
    // at the tensor the graph was captured with would read last problem's numbers while
    // everything else read this one's. See ManifestEntry::also for what is folded and what
    // is still refused.
    for (TensorId const other : entry.also) {
        // A folded handle is often one effective-IO minted for a body's buffer and never
        // gave a slot, exactly as an entry capture never reached; mint it the same way.
        if (find_slot(other) == nullptr) {
            get_or_create_slot(tensor, other);
        }
        rebind_impl(other, tensor, relax);
        _binding.pin_interface_name(other, entry.name);
    }
}

#define EINSUMS_GRAPH_TENSOR_MEMBERS(PREFIX, ...)                                                                                          \
    PREFIX auto Graph::annotate_spaces<__VA_ARGS__>(__VA_ARGS__ const &tensor, std::vector<SpaceId> spaces) -> void;                       \
    PREFIX auto Graph::tensor_spaces<__VA_ARGS__>(__VA_ARGS__ const &tensor) const -> std::vector<SpaceId> const &;                        \
    PREFIX auto Graph::annotate_tag<__VA_ARGS__>(__VA_ARGS__ const &tensor, ProvenanceTag tag) -> void;                                    \
    PREFIX auto Graph::tensor_tag<__VA_ARGS__>(__VA_ARGS__ const &tensor) const -> ProvenanceTag const &;                                  \
    PREFIX auto Graph::annotate_dims<__VA_ARGS__>(__VA_ARGS__ const &tensor, std::vector<std::string> symbols) -> void;                    \
    PREFIX auto Graph::annotate_ragged_dim<__VA_ARGS__>(__VA_ARGS__ const &tensor, std::size_t axis, std::string_view space_name) -> void; \
    PREFIX auto Graph::tensor_dim_symbols<__VA_ARGS__>(__VA_ARGS__ const &tensor) const -> std::vector<std::string> const &;               \
    PREFIX auto Graph::adopt_operand<__VA_ARGS__>(__VA_ARGS__ const &tensor) -> std::shared_ptr<void>;                                     \
    PREFIX auto Graph::register_operand<__VA_ARGS__>(__VA_ARGS__ const &tensor) -> TensorId;                                               \
    PREFIX auto Graph::get_or_create_slot<__VA_ARGS__>(__VA_ARGS__ const &tensor, TensorId tensor_id) -> TensorSlot *;                     \
    PREFIX auto Graph::rebind<__VA_ARGS__>(TensorId id, __VA_ARGS__ & new_tensor) -> void;                                                 \
    PREFIX auto Graph::rebind<__VA_ARGS__>(__VA_ARGS__ const &old_tensor, __VA_ARGS__ &new_tensor) -> void;                                \
    PREFIX auto Graph::bind_add<__VA_ARGS__>(std::string const &name, __VA_ARGS__ &tensor) -> void;                                        \
    PREFIX auto Graph::rebind_impl<__VA_ARGS__>(TensorId id, __VA_ARGS__ & new_tensor, bool allow_extent_change, bool descend) -> void;    \
    PREFIX auto Graph::rebind_subgraphs<__VA_ARGS__>(void *old_ptr, __VA_ARGS__ &new_tensor, bool allow_extent_change) -> void;            \
    PREFIX auto Graph::bind_storage_span<__VA_ARGS__>(__VA_ARGS__ const &tensor) -> BoundSpan;                                             \
    PREFIX auto Graph::registered_id_or_throw<__VA_ARGS__>(__VA_ARGS__ const &tensor, std::string_view what) const -> TensorId;            \
    PREFIX auto Graph::make_pending_bind<__VA_ARGS__>(std::string const &name, __VA_ARGS__ &tensor) -> PendingBind;                        \
    PREFIX auto Graph::bind_collect_one<__VA_ARGS__>(InterfaceManifest const &contract, DimSolution &solution, std::string const &name,    \
                                                     __VA_ARGS__ &tensor) -> void;                                                         \
    PREFIX auto Graph::bind_one<__VA_ARGS__>(InterfaceManifest const &contract, DimSolution const &solution, std::string const &name,      \
                                             __VA_ARGS__ &tensor) -> void;
#define EINSUMS_EXTERN_GRAPH_TENSOR_MEMBERS(...) EINSUMS_GRAPH_TENSOR_MEMBERS(extern template EINSUMS_EXPORT, __VA_ARGS__)
EINSUMS_CG_COMMON_TENSOR_TYPES(EINSUMS_EXTERN_GRAPH_TENSOR_MEMBERS)
#undef EINSUMS_EXTERN_GRAPH_TENSOR_MEMBERS

namespace detail {

/**
 * @brief Bind one contraction's index letters to the spaces annotated on its operands' slots.
 * @param[in,out] graph The graph holding the operands. The output handle may be annotated.
 * @param[in] a_id First input.
 * @param[in] b_id Second input.
 * @param[in] c_id Output.
 * @param[in] a_indices Index letters of the first input, in slot order.
 * @param[in] b_indices Index letters of the second input.
 * @param[in] c_indices Index letters of the output.
 * @param[in] context Caller name for a conflict diagnostic, e.g. ``"cg::einsum"``.
 * @return The letter-to-space bindings for this node, empty when no operand is annotated.
 * @throws std::invalid_argument when one letter binds two different spaces.
 *
 * The single derivation shared by every site that builds an @ref EinsumDescriptor, so a node a
 * pass rebuilds carries the same map a captured one would.
 *
 * When the OUTPUT is a graph-owned intermediate that carries no annotation of its own and every
 * one of its letters resolved, its handle is annotated from the map: the slot takes the space of
 * the letter that produced it. That keeps annotation effort proportional to a program's INPUTS
 * rather than to its node count, and it is sound here in a way a general inference is not,
 * because at capture the intermediate is being written for the first time by this very node. A
 * caller-owned output is left alone whatever its letters say; writing back to a tensor the user
 * declared is the propagation pass's decision to make, not capture's.
 *
 * Such a write is marked @ref TensorHandle::spaces_inferred, so a later declaration replaces it and
 * a validation pass can tell a derived annotation from one the user stands behind.
 */
[[nodiscard]] EINSUMS_EXPORT std::vector<std::pair<std::string, SpaceId>>
bind_einsum_spaces(Graph &graph, TensorId a_id, TensorId b_id, TensorId c_id, std::vector<std::string> const &a_indices,
                   std::vector<std::string> const &b_indices, std::vector<std::string> const &c_indices, std::string_view context);

/**
 * @brief The letter-to-space bindings @ref bind_einsum_spaces derives, without annotating the output.
 *
 * @param[in] graph The graph the operands belong to.
 * @param[in] a_id, b_id, c_id The operands, as for @ref bind_einsum_spaces.
 * @param[in] a_indices, b_indices, c_indices Their index letters.
 * @param[in] context Caller name for a conflict diagnostic.
 * @return The bindings, empty when no operand is annotated.
 * @throws std::invalid_argument when one letter binds two different spaces.
 */
[[nodiscard]] EINSUMS_EXPORT std::vector<std::pair<std::string, SpaceId>>
einsum_letter_spaces(Graph const &graph, TensorId a_id, TensorId b_id, TensorId c_id, std::vector<std::string> const &a_indices,
                     std::vector<std::string> const &b_indices, std::vector<std::string> const &c_indices, std::string_view context);

/**
 * @brief The space each letter of an einsum node stands for, as the graph stands now.
 *
 * A node's @c letter_spaces is what capture could see. Annotations made after capture, which is
 * the surface a Python caller has, are not in it, while a node a pass builds from the same
 * operands binds them (@ref bind_einsum_spaces). Anything that compares a captured node with one
 * built from it, such as a cost a rewrite reports against the nodes it emits, has to read both the
 * same way: from the operands' current annotations, as SpacePropagation does, with the
 * capture-time map filling the letters no operand annotates.
 *
 * @param[in] graph The graph @p node belongs to.
 * @param[in] node An einsum node; any other kind gives an empty list.
 * @return The bindings.
 */
[[nodiscard]] EINSUMS_EXPORT std::vector<std::pair<std::string, SpaceId>> current_letter_spaces(Graph const &graph, Node const &node);

} // namespace detail

// ── Global graph registry for profiler integration ─────────────────────────

/**
 * @brief Register a graph for profiler visibility.
 *
 * Called automatically by Graph::execute() on the first execution of each
 * graph. The profiler viewer can then request and display the graph's
 * structure via the "get_compute_graphs" server handler.
 *
 * Graphs are stored by name; re-registering with the same name replaces
 * the old entry. Normally not needed by user code, graphs auto-register.
 *
 * @param[in] graph Pointer to the graph. Must remain valid until unregistered.
 */
void register_graph(Graph *graph);

/**
 * @brief Unregister a graph from the profiler.
 *
 * Called automatically by ~Graph() and by move assignment. Normally not
 * needed by user code.
 *
 * @param[in] graph Pointer previously passed to register_graph().
 */
void unregister_graph(Graph *graph);

/**
 * @brief Point the registry entry for @p from at @p to, for a graph that moved.
 *
 * Unlike an unregister followed by a register, nothing is cached for @p from, whose contents
 * now live in @p to, and a graph captured but never executed stays listed. A no-op when @p from
 * is not registered.
 *
 * @param[in] from The graph's address before the move.
 * @param[in] to   Its address after.
 */
void transfer_graph_registration(Graph const *from, Graph *to);

/**
 * @brief Get JSON describing all registered compute graphs.
 *
 * Returns a JSON object with key "graphs" containing an array of graph JSON objects.
 * Used by the profiler server's "get_compute_graphs" handler.
 */
EINSUMS_EXPORT std::string registered_graphs_json();

EINSUMS_NAMESPACE_END(compute_graph)
