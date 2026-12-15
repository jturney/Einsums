//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The width PLAN, not the wall clock. Every case here asserts what the planner
// decided - which nodes were widened, which were vetoed, what the area came to -
// because a timing assertion on a shared machine tests the machine. The two
// cases that do replay assert the answer rather than speed, which is the one
// run-time property the plan is supposed to guarantee: bit-identity where the
// widths are the same on both sides, and a last-place bound where they are not.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Moldability.hpp>
#include <Einsums/ComputeGraph/Passes/ThreadPlanning.hpp>
#include <Einsums/Hardware/CpuInfo.hpp>
#include <Einsums/TaskPool/WidthBudget.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// The machine the budget rations, which is the `P` a plan is made for.
unsigned machine_threads() {
    auto &budget = task_pool::WidthBudget::get_singleton();
    budget.sync_machine_width();
    return std::max(1U, budget.total());
}

/// A square deferred tensor of @p extent, and its id. Deferred means metadata
/// and no storage, which is exactly what a planner reads and is what lets these
/// cases declare working sets of hundreds of megabytes for free. Nothing here
/// ever materializes or executes them.
cg::TensorId shell(cg::Graph &graph, std::string const &name, size_t extent) {
    auto &tensor = graph.declare_runtime_tensor<double>(name, {extent, extent});
    return graph.find_tensor_id_by_ptr(&tensor);
}

/// A node that reads one buffer and writes another, and does nothing.
cg::Node work_node(std::string label, cg::TensorId in, cg::TensorId out, cg::OpKind kind = cg::OpKind::Custom) {
    cg::Node node;
    node.kind    = kind;
    node.label   = std::move(label);
    node.inputs  = {in};
    node.outputs = {out};
    node.execute = []() {};
    return node;
}

/// Extent whose square, at 8 bytes an element and two buffers a node, is far
/// past any plausible serial floor: 2 x 4096^2 x 8 B is 256 MB, which is
/// milliseconds at any memory bandwidth a CPU has.
constexpr size_t kFatExtent = 4096;

/// ...and one that is L1-resident, so it is under the floor at any bandwidth
/// AND has an efficiency curve of exactly 1/w, which is the second reason it
/// can never be widened.
constexpr size_t kThinExtent = 24;

/// The width of node @p position, as the plan left it.
unsigned width_of(cg::Graph const &graph, size_t position) {
    return graph.nodes()[position].thread_width;
}

using einsums::testing::bytes_of;

/// The values, for a comparison that spans two different widths.
std::vector<double> values_of(Tensor<double, 2> const &tensor) {
    return {tensor.data(), tensor.data() + tensor.size()};
}

/// The worst elementwise difference between two replays, relative to the
/// element but never divided by less than one.
///
/// Widths are not a rounding-neutral choice: VendorWidthFence presents a width
/// of one to the vendor from inside a moldable scope, so a node that is planned
/// wide reaches an OpenMP-threaded OpenBLAS single-threaded while the same node
/// unplanned reaches it at the machine width. Those two accumulate a dot
/// product in different orders. The difference that leaves is a last-digit one;
/// the corruption these suites exist to catch is not, which is why a bound
/// still separates them.
///
/// The floor of one is the part worth explaining. These buffers are GEMMs of
/// random data, so among a hundred thousand outputs some land near zero through
/// cancellation, and dividing a last-bit difference by such an element reports a
/// large relative error for an answer that is not wrong. Every comparison in
/// this suite family measures the same way for the same reason - see `compare`
/// in MixedWidthDifferential and MixedWidthVendorSafety.
double worst_difference(std::vector<double> const &lhs, std::vector<double> const &rhs) {
    REQUIRE(lhs.size() == rhs.size());
    double worst = 0.0;
    for (size_t i = 0; i < lhs.size(); i++) {
        worst = std::max(worst, std::abs(lhs[i] - rhs[i]) / std::max(1.0, std::abs(lhs[i])));
    }
    return worst;
}

/// Two fat contractions plus enough thin ones to keep the graph honest, with
/// real storage so it can be replayed.
struct FatGraph {
    Tensor<double, 2> a{create_random_tensor<double>("a", 384, 384)};
    Tensor<double, 2> b{create_random_tensor<double>("b", 384, 384)};
    Tensor<double, 2> c1{create_zero_tensor<double>("c1", 384, 384)};
    Tensor<double, 2> c2{create_zero_tensor<double>("c2", 384, 384)};
    Tensor<double, 2> small{create_random_tensor<double>("small", 16, 16)};
    Tensor<double, 2> s1{create_zero_tensor<double>("s1", 16, 16)};
    Tensor<double, 2> s2{create_zero_tensor<double>("s2", 16, 16)};

    void capture(cg::Graph &graph) {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &c1, a, b);
        cg::einsum("ik;kj->ij", &c2, b, a);
        cg::einsum("ik;kj->ij", &s1, small, small);
        cg::einsum("ik;kj->ij", &s2, small, small);
    }
};

} // namespace

TEST_CASE("ThreadPlanning - fat nodes are widened and thin ones are not", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        // Below four threads two fat nodes already saturate the machine, and
        // the correct plan is the one this case is asserting is wrong.
        SKIP("plan needs at least four threads to have anything to divide");
    }

    cg::Graph graph("two_fat_many_thin");
    for (int i = 0; i < 2; i++) {
        auto const in  = shell(graph, fmt::format("fat_in_{}", i), kFatExtent);
        auto const out = shell(graph, fmt::format("fat_out_{}", i), kFatExtent);
        graph.add_node(work_node(fmt::format("fat_{}", i), in, out));
    }
    for (int i = 0; i < 8; i++) {
        auto const in  = shell(graph, fmt::format("thin_in_{}", i), kThinExtent);
        auto const out = shell(graph, fmt::format("thin_out_{}", i), kThinExtent);
        graph.add_node(work_node(fmt::format("thin_{}", i), in, out));
    }

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    REQUIRE(planner.num_widened() == 2);
    REQUIRE(planner.max_width() > 1);
    REQUIRE(planner.makespan_after_us() < planner.makespan_before_us());

    // The plan, node by node. Positions survive because nothing here creates a
    // hazard between two nodes, so the topological sort is the identity.
    for (auto const &node : graph.nodes()) {
        unsigned const width = node.thread_width;
        if (node.label.rfind("fat_", 0) == 0) {
            REQUIRE(width > 1);
            REQUIRE(width <= p);
        } else {
            REQUIRE(width == 1);
        }
        // Every planned node carries an admission priority, which is what tells
        // the executor to use the plan's ordering instead of hop counts.
        REQUIRE(node.admission_priority > 0);
    }

    REQUIRE(graph.planned_thread_count() == p);
}

TEST_CASE("ThreadPlanning - a node under the serial floor stays at width 1", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 2) {
        SKIP("a one-thread machine plans nothing");
    }

    // Alone on its level, with the whole machine free, and still width 1: the
    // floor is not a scheduling decision, it is a statement that a fork costs
    // more than this node contains.
    cg::Graph  graph("under_the_floor");
    auto const in  = shell(graph, "in", kThinExtent);
    auto const out = shell(graph, "out", kThinExtent);
    graph.add_node(work_node("thin", in, out));

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    REQUIRE(planner.num_widened() == 0);
    REQUIRE(width_of(graph, 0) == 1);
    REQUIRE(planner.makespan_before_us() < cg::passes::ThreadPlanning::serial_floor_us());
}

TEST_CASE("ThreadPlanning - the grouped scalar ops are width 1 by contract", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    // One graph per kind, all three the same shape and the same size, so the
    // only thing that differs between the vetoed ones and the control is the
    // kind. Sharing one graph would not prove anything: a vetoed node sits on
    // the critical path at full width and holds the makespan up, so the control
    // beside it would be left narrow on the merits.
    auto plan_one = [p](cg::OpKind kind) {
        cg::Graph  graph(fmt::format("kind_{}", static_cast<int>(kind)));
        auto const in  = shell(graph, "in", kFatExtent);
        auto const out = shell(graph, "out", kFatExtent);
        graph.add_node(work_node("node", in, out, kind));

        cg::passes::ThreadPlanning planner(p);
        planner.run(graph);
        return width_of(graph, 0);
    };

    REQUIRE(plan_one(cg::OpKind::GroupedDot) == 1);
    REQUIRE(plan_one(cg::OpKind::GroupedAxpby) == 1);
    // The control proves the size, not the kind, is what the others were
    // rejected for.
    REQUIRE(plan_one(cg::OpKind::Custom) > 1);
}

TEST_CASE("ThreadPlanning - a grouped gather-rotate is priced from its descriptor", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();

    // The node's OPERANDS are thin, because they are index lists and small
    // transforms - the work is in the selection they describe, which only the
    // descriptor knows. Priced as the bytes its operands hold, this node is
    // nothing; priced as the run it is, it is the phase's dominant kernel. That
    // gap is the one the batched kinds already fell into once, so what is
    // asserted here is the SERIAL PRICE rather than the width the curve then
    // buys with it.
    auto price_one = [p](bool with_descriptor) {
        cg::Graph  graph(fmt::format("gather_rotate_{}", with_descriptor));
        auto const in   = shell(graph, "in", kThinExtent);
        auto const out  = shell(graph, "out", kThinExtent);
        auto       node = work_node("node", in, out, cg::OpKind::GroupedGatherRotate);
        if (with_descriptor) {
            cg::GroupedGatherRotateDescriptor d;
            d.total      = 8;
            d.elem_bytes = static_cast<std::int64_t>(sizeof(double));
            for (int i = 0; i < d.total; i++) {
                d.nq.push_back(400);
                d.nu.push_back(120);
                d.nt.push_back(40);
            }
            node.op_data = std::move(d);
        }
        graph.add_node(std::move(node));

        cg::passes::ThreadPlanning planner(p);
        planner.run(graph);
        return planner.makespan_before_us();
    };

    REQUIRE(price_one(true) > cg::passes::ThreadPlanning::serial_floor_us());
    // Without one the model has nothing to read, and the planner declines to
    // guess rather than pricing the run as its operand bytes.
    REQUIRE(price_one(false) < cg::passes::ThreadPlanning::serial_floor_us());

    // And the kernel is einsums-threaded, so a width above 1 is one it would
    // actually see.
    {
        cg::Graph  graph("moldable");
        auto const in  = shell(graph, "in", kThinExtent);
        auto const out = shell(graph, "out", kThinExtent);
        graph.add_node(work_node("node", in, out, cg::OpKind::GroupedGatherRotate));
        REQUIRE(cg::kernel_moldability(graph.nodes()[0]));
    }
}

TEST_CASE("ThreadPlanning - a BLAS route follows the vendor's moldability", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    cg::Graph  graph("blas_route");
    auto const in  = shell(graph, "in", kFatExtent);
    auto const out = shell(graph, "out", kFatExtent);
    graph.add_node(work_node("gemm", in, out, cg::OpKind::Gemm));

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    if (cg::blas_route_is_moldable()) {
        REQUIRE(width_of(graph, 0) > 1);
    } else {
        // Accelerate and reference BLAS: the width would be a number nothing
        // honors. An OpenMP-built OpenBLAS would honor it but cannot take
        // concurrent callers at different widths without corrupting, so it
        // lands here too. Either way the planner does not write one.
        REQUIRE(width_of(graph, 0) == 1);
    }
}

TEST_CASE("ThreadPlanning - a container is width 1 and its body is planned", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    cg::Graph  graph("loop_body");
    cg::Graph &body = graph.add_loop("loop", 4, [](size_t iter) { return iter < 3; });
    {
        auto const in  = shell(body, "body_in", kFatExtent);
        auto const out = shell(body, "body_out", kFatExtent);
        body.add_node(work_node("body_fat", in, out));
    }

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    REQUIRE(graph.num_nodes() == 1);
    REQUIRE(width_of(graph, 0) == 1); // the Loop itself holds no width
    REQUIRE(width_of(body, 0) > 1);   // its body was planned on its own
    REQUIRE(body.planned_thread_count() == p);
    // The container is priced by what it runs, so it is not mistaken for a
    // no-op when it sits on a critical path.
    REQUIRE(graph.nodes()[0].admission_priority > 1);
}

// The planner reached loop bodies and branches but not setup bodies, so a setup body replayed by
// the dataflow executor ran unplanned: every independent node at once, each at the machine's full
// vendor width.
TEST_CASE("ThreadPlanning - a setup body is planned on its own", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    cg::Graph  graph("setup_body");
    cg::Graph &setup = graph.add_setup("fit");
    {
        auto const in  = shell(setup, "setup_in", kFatExtent);
        auto const out = shell(setup, "setup_out", kFatExtent);
        setup.add_node(work_node("setup_fat", in, out));
    }

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    REQUIRE(graph.num_nodes() == 1);
    REQUIRE(width_of(graph, 0) == 1); // the Setup itself holds no width
    REQUIRE(width_of(setup, 0) > 1);  // its body was planned on its own
    REQUIRE(setup.planned_thread_count() == p);
}

TEST_CASE("ThreadPlanning - the area never exceeds the makespan estimate", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    // A chain of stages, each a handful of independent nodes of assorted sizes
    // feeding the next stage, so the graph has both a real critical path and
    // real width. Sizes are a fixed pattern rather than random: a planner test
    // that fails one run in twenty is worse than no test.
    static constexpr size_t kExtents[] = {4096, 24, 2048, 64, 3072, 32, 1024, 48};

    cg::Graph    graph("mixed");
    cg::TensorId previous = shell(graph, "seed", 512);
    for (int stage = 0; stage < 4; stage++) {
        std::vector<cg::TensorId> produced;
        for (int lane = 0; lane < 4; lane++) {
            size_t const extent = kExtents[(stage * 4 + lane) % 8];
            auto const   out    = shell(graph, fmt::format("s{}_l{}", stage, lane), extent);
            graph.add_node(work_node(fmt::format("n_s{}_l{}", stage, lane), previous, out));
            produced.push_back(out);
        }
        previous = produced.front();
    }

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    double const tolerance = 1e-6 * std::max(1.0, planner.makespan_after_us());
    REQUIRE(planner.area_after_us() <= planner.makespan_after_us() + tolerance);
    REQUIRE(planner.makespan_after_us() >= planner.critical_path_after_us() - tolerance);
    REQUIRE(planner.makespan_after_us() <= planner.makespan_before_us() + tolerance);

    for (auto const &node : graph.nodes()) {
        REQUIRE(node.thread_width >= 1);
        REQUIRE(node.thread_width <= p);
    }
}

// A grouped node's parallelism is its members: OpenMP hands each to one thread, so past that many
// threads the rest wait. Priced from a curve swept over 64 members, a grouped permute of two was
// credited the eight-thread speedup and widened to eight. Its speedup now stops at its member count,
// and the same curve still widens a group large enough to use the machine.
TEST_CASE("ThreadPlanning - a grouped node is not widened past its members", "[ComputeGraph][ThreadPlanning]") {
    auto const plan = [](int members) {
        cg::CostModel model                 = cg::CostModel::built_in();
        model.cpu.max_threads               = 8;
        model.cpu.kernel_launch_overhead_us = 0.0;
        model.cpu.thread_efficiency         = {
            cg::EfficiencyCurve{.family = cg::KernelFamily::GroupedPermute, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.9, 3.6, 6.5}},
            // Flat, so a grouped permute priced as one tensor's permute is not widened at all.
            cg::EfficiencyCurve{.family = cg::KernelFamily::Permute, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.0, 1.0, 1.0}}};

        cg::Graph  graph("one_grouped_permute");
        auto const in   = shell(graph, "in", kFatExtent);
        auto const out  = shell(graph, "out", kFatExtent);
        cg::Node   node = work_node("grouped", in, out, cg::OpKind::GroupedPermute);
        node.op_data    = cg::GroupedElementwiseDescriptor{.total = members};
        graph.add_node(std::move(node));

        cg::passes::ThreadPlanning planner(model, 8);
        planner.run(graph);
        return width_of(graph, 0);
    };

    CHECK(plan(2) == 2);
    CHECK(plan(64) == 8);
}

// A batched GEMM's curve is the one swept at its own member extent. Priced from a single cell of
// 73-cubed members, where the vendor GEMM gains almost nothing from concurrent callers, the DLPNO
// (T0) projection batch of 1860 members of about 20 x 18 x 18 read 1.08x at width 4 where it ran
// 2.28x. Two extent-keyed curves, rising at 12 and flat at 48, must give batches of those members
// different plans.
TEST_CASE("ThreadPlanning - a batched GEMM is priced from its own member extent", "[ComputeGraph][ThreadPlanning]") {
    auto const plan = [](int extent) {
        cg::CostModel model                 = cg::CostModel::built_in();
        model.cpu.max_threads               = 8;
        model.cpu.kernel_launch_overhead_us = 0.0;
        model.cpu.thread_efficiency         = {
            cg::EfficiencyCurve{
                .family = cg::KernelFamily::BatchedGemm, .member_extent = 12, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.9, 3.6, 6.5}},
            cg::EfficiencyCurve{
                .family = cg::KernelFamily::BatchedGemm, .member_extent = 48, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.0, 1.0, 1.0}}};

        int constexpr kMembers = 100000;
        cg::Graph  graph("one_grouped_batched_gemm");
        auto const in   = shell(graph, "in", kFatExtent);
        auto const out  = shell(graph, "out", kFatExtent);
        cg::Node   node = work_node("batched", in, out, cg::OpKind::GroupedBatchedGemm);
        node.op_data    = cg::GroupedBatchedGemmDescriptor{
            .groups = {cg::GemmGroup{
                .m = extent, .n = extent, .k = extent, .lda = extent, .ldb = extent, .ldc = extent, .count = kMembers}},
            .total  = kMembers};
        graph.add_node(std::move(node));

        cg::passes::ThreadPlanning planner(model, 8);
        planner.run(graph);
        return width_of(graph, 0);
    };

    CHECK(plan(12) == 8);
    CHECK(plan(48) == 1);
}

// The batched curves are net of the region's fork, which a plan pays once per call. A batch whose
// curve rises still stays narrow when the fork costs more than the width saves: 64 members of
// 20-cubed are a 26 us call on an M-series laptop, the fork at width 4 is 10 us, and the batch
// ran no faster there than at width 1.
TEST_CASE("ThreadPlanning - a batch too short to pay back its region's fork stays narrow", "[ComputeGraph][ThreadPlanning]") {
    auto const plan = [](double fee_us) {
        cg::CostModel model                 = cg::CostModel::built_in();
        model.cpu.max_threads               = 8;
        model.cpu.kernel_launch_overhead_us = 0.0;
        model.cpu.thread_efficiency         = {cg::EfficiencyCurve{
            .family = cg::KernelFamily::BatchedGemm, .member_extent = 20, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.9, 3.6, 6.5}}};
        model.cpu.region_fee                = cg::RegionFee{.widths = {2, 4, 8}, .us = {fee_us, fee_us, fee_us}};

        int constexpr kMembers = 100000;
        cg::Graph  graph("one_grouped_batched_gemm");
        auto const in   = shell(graph, "in", kFatExtent);
        auto const out  = shell(graph, "out", kFatExtent);
        cg::Node   node = work_node("batched", in, out, cg::OpKind::GroupedBatchedGemm);
        node.op_data    = cg::GroupedBatchedGemmDescriptor{
            .groups = {cg::GemmGroup{.m = 20, .n = 20, .k = 20, .lda = 20, .ldb = 20, .ldc = 20, .count = kMembers}}, .total = kMembers};
        graph.add_node(std::move(node));

        cg::passes::ThreadPlanning planner(model, 8);
        planner.run(graph);
        return width_of(graph, 0);
    };

    CHECK(plan(0.0) == 8);
    // A fee no batch this size could pay back: longer than the whole serial call.
    CHECK(plan(1e12) == 1);
}

// A gather-rotate node is a grouped batched GEMM by kind, but it runs the grouped member loop with
// members of hundreds of microseconds, not gemm_batch_grouped: priced from a batched curve, the
// DLPNO (T0) gather was moved from width 8 to 4 and ran 21% slower. With the batched
// curves flat and its own rising, it must take its own.
TEST_CASE("ThreadPlanning - a gather-rotate is priced from the member loop it runs", "[ComputeGraph][ThreadPlanning]") {
    cg::CostModel model                 = cg::CostModel::built_in();
    model.cpu.max_threads               = 8;
    model.cpu.kernel_launch_overhead_us = 0.0;
    model.cpu.thread_efficiency         = {
        cg::EfficiencyCurve{
            .family = cg::KernelFamily::BatchedGemm, .member_extent = 20, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.3, 1.3, 0.8}},
        cg::EfficiencyCurve{.family = cg::KernelFamily::GroupedRotate, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.9, 3.4, 4.2}}};

    int constexpr kMembers = 88;
    cg::Graph  graph("one_gather_rotate");
    auto const in   = shell(graph, "in", kFatExtent);
    auto const out  = shell(graph, "out", kFatExtent);
    cg::Node   node = work_node("gather_rotate", in, out, cg::OpKind::GroupedGatherRotate);
    node.op_data    = cg::GroupedGatherRotateDescriptor{.total      = kMembers,
                                                        .nq         = std::vector<std::int64_t>(kMembers, 200),
                                                        .nu         = std::vector<std::int64_t>(kMembers, 60),
                                                        .nt         = std::vector<std::int64_t>(kMembers, 20),
                                                        .elem_bytes = 8};
    graph.add_node(std::move(node));

    cg::passes::ThreadPlanning planner(model, 8);
    planner.run(graph);
    CHECK(width_of(graph, 0) == 8);
}

// A sandwich runs the same member loop as a gather-rotate, but its members are small GEMMs: priced
// from the gather-rotate curve, the DLPNO iteration's sandwich went from width 2 to 4 and the
// iteration ran 3-4% slower. It reads the batched curve for the extent of its own GEMMs, so a
// rising gather-rotate curve must not widen it.
TEST_CASE("ThreadPlanning - a sandwich is priced from the batched curve, not the gather-rotate one", "[ComputeGraph][ThreadPlanning]") {
    cg::CostModel model                 = cg::CostModel::built_in();
    model.cpu.max_threads               = 8;
    model.cpu.kernel_launch_overhead_us = 0.0;
    model.cpu.thread_efficiency         = {
        cg::EfficiencyCurve{
            .family = cg::KernelFamily::BatchedGemm, .member_extent = 20, .widths = {1, 2, 4, 8}, .speedup = {1.0, 0.95, 0.9, 0.8}},
        cg::EfficiencyCurve{.family = cg::KernelFamily::GroupedRotate, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.9, 3.4, 4.2}}};

    int constexpr kMembers = 88;
    cg::Graph  graph("one_sandwich");
    auto const in   = shell(graph, "in", kFatExtent);
    auto const out  = shell(graph, "out", kFatExtent);
    cg::Node   node = work_node("sandwich", in, out, cg::OpKind::GroupedSandwich);
    node.op_data    = cg::GroupedSandwichDescriptor{.total = kMembers,
                                                    .nq    = std::vector<std::int64_t>(kMembers, 200),
                                                    .nk    = std::vector<std::int64_t>(kMembers, 10),
                                                    .na    = std::vector<std::int64_t>(kMembers, 20)};
    graph.add_node(std::move(node));

    cg::passes::ThreadPlanning planner(model, 8);
    planner.run(graph);
    CHECK(width_of(graph, 0) == 1);
}

// The width search used to judge a step by max(critical path, area / P), which cannot see that
// wide nodes on parallel branches cannot overlap. Three equal independent nodes on four threads,
// each 1.8x faster at width 2: widening all three to 2 halves the critical path and leaves the
// area under the old makespan, so the bound called it an improvement, but only two width-2 nodes
// fit in four threads and the third waits for them, which is slower than running all three
// narrow side by side. The DLPNO pair bodies lost 23% to this. Judged by the schedule the
// executor's admission makes, the plan leaves them at width 1.
TEST_CASE("ThreadPlanning - widths that cannot run side by side are not taken", "[ComputeGraph][ThreadPlanning]") {
    cg::CostModel model                 = cg::CostModel::built_in();
    model.cpu.max_threads               = 4;
    model.cpu.kernel_launch_overhead_us = 0.0;
    model.cpu.thread_efficiency         = {
        cg::EfficiencyCurve{.family = cg::KernelFamily::Elementwise, .widths = {1, 2, 4}, .speedup = {1.0, 1.8, 2.5}}};

    cg::Graph graph("three_lanes");
    for (int lane = 0; lane < 3; lane++) {
        auto const in  = shell(graph, fmt::format("in{}", lane), kFatExtent);
        auto const out = shell(graph, fmt::format("out{}", lane), kFatExtent);
        graph.add_node(work_node(fmt::format("lane{}", lane), in, out));
    }

    cg::passes::ThreadPlanning planner(model, 4);
    planner.run(graph);

    for (size_t i = 0; i < graph.nodes().size(); i++) {
        INFO("node " << i);
        CHECK(width_of(graph, i) == 1);
    }
    CHECK(planner.num_widened() == 0);
    // All three run at once at width 1, so the schedule is one node long.
    CHECK(planner.makespan_after_us() == Catch::Approx(planner.critical_path_after_us()));
}

// A contraction the planner may widen is pinned to the packed loops, so its speedup is the packed
// loops' and never the vendor GEMM's. On Accelerate the two disagree completely: the vendor ignores
// the thread count and its curve is flat, while the packed loops fork from the node width. Priced
// from the vendor curve, every contraction looked unable to use the machine and none was widened.
TEST_CASE("ThreadPlanning - a contraction is priced from the packed loops' curve", "[ComputeGraph][ThreadPlanning]") {
    auto const curve = [](cg::CurveRoute route, std::vector<double> speedup) {
        return cg::EfficiencyCurve{.family     = cg::KernelFamily::GemmLarge,
                                   .size_class = cg::SizeClass::Streaming,
                                   .route      = route,
                                   .widths     = {1, 2, 4},
                                   .speedup    = std::move(speedup)};
    };
    auto const plan = [](cg::CostModel const &model) {
        Tensor<double, 2> a = create_random_tensor<double>("a", 384, 384);
        Tensor<double, 2> b = create_random_tensor<double>("b", 384, 384);
        Tensor<double, 2> c = create_zero_tensor<double>("c", 384, 384);
        cg::Graph         graph("one_contraction");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ik;kj->ij", &c, a, b);
        }
        REQUIRE(graph.nodes().size() == 1);
        REQUIRE(graph.nodes()[0].kind == cg::OpKind::Einsum);
        cg::passes::ThreadPlanning planner(model, 4);
        planner.run(graph);
        return width_of(graph, 0);
    };

    cg::CostModel model                 = cg::CostModel::built_in();
    model.cpu.max_threads               = 4;
    model.cpu.kernel_launch_overhead_us = 0.0;

    SECTION("packed loops scale, vendor flat: widened") {
        model.cpu.thread_efficiency = {curve(cg::CurveRoute::Einsums, {1.0, 1.9, 3.6}), curve(cg::CurveRoute::Vendor, {1.0, 1.0, 1.0})};
        CHECK(plan(model) > 1);
    }
    SECTION("packed loops flat, vendor scales: left at width 1") {
        model.cpu.thread_efficiency = {curve(cg::CurveRoute::Einsums, {1.0, 1.0, 1.0}), curve(cg::CurveRoute::Vendor, {1.0, 1.9, 3.6})};
        CHECK(plan(model) == 1);
    }
}

TEST_CASE("ThreadPlanning - a cold plan runs a measured trial, then freezes", "[ComputeGraph][ThreadPlanning]") {
    FatGraph  fixture;
    cg::Graph graph("cold_then_warm");
    fixture.capture(graph);

    graph.plan_threads();
    // Nothing has replayed, so the plan came from the model and the measured
    // trial is owed to the first real timings.
    REQUIRE(graph.thread_replan_armed());

    auto widths = [&]() {
        std::vector<unsigned> w;
        for (auto const &node : graph.nodes()) {
            w.push_back(node.thread_width);
        }
        return w;
    };

    cg::DataflowExecutor df;

    // Replay 1 records timings and replay 2 starts by computing the candidate
    // plan from them. If the candidate's widths agree with the cold plan's the
    // trial closes there; otherwise replay 2 times the candidate and replay 3 the incumbent, so
    // the trial closes within three more replays either way. Every plan the
    // trial held is snapshotted, because the final plan must be one the trial
    // actually timed, not a third thing.
    std::vector<std::vector<unsigned>> seen;
    graph.execute(df);
    seen.push_back(widths());
    for (int replay = 0; graph.thread_replan_armed() && replay < 3; replay++) {
        graph.execute(df);
        seen.push_back(widths());
    }
    REQUIRE_FALSE(graph.thread_replan_armed());

    std::vector<unsigned> const final_widths = widths();
    REQUIRE(std::find(seen.begin(), seen.end(), final_widths) != seen.end());

    graph.execute(df);
    auto const first = bytes_of(fixture.c1);
    graph.execute(df);
    auto const second = bytes_of(fixture.c1);

    // Widths frozen once the trial closes, and with them the bits.
    for (size_t i = 0; i < graph.nodes().size(); i++) {
        REQUIRE(graph.nodes()[i].thread_width == final_widths[i]);
    }
    REQUIRE(first == second);
}

// A width set by hand is how a plan is measured: a node is replayed at each width in turn. It has
// to stay where it was put, so setting one ends the trial a cold plan opened, and no later replay
// re-plans over it.
TEST_CASE("ThreadPlanning - a width set by hand ends the trial and survives replays", "[ComputeGraph][ThreadPlanning]") {
    FatGraph  fixture;
    cg::Graph graph("hand_set");
    fixture.capture(graph);

    graph.plan_threads();
    REQUIRE(graph.thread_replan_armed());

    cg::NodeId const id = graph.nodes().front().id;
    graph.set_thread_width(id, 2);
    REQUIRE_FALSE(graph.thread_replan_armed());
    REQUIRE(graph.nodes().front().thread_width == 2);

    std::vector<unsigned> set;
    for (auto const &node : graph.nodes()) {
        set.push_back(node.thread_width);
    }
    cg::DataflowExecutor df;
    for (int replay = 0; replay < 3; replay++) {
        graph.execute(df);
        REQUIRE_FALSE(graph.thread_replan_armed());
        for (size_t i = 0; i < graph.nodes().size(); i++) {
            REQUIRE(graph.nodes()[i].thread_width == set[i]);
        }
    }

    // Zero clears it; an id the graph does not hold and a width a node cannot carry are refused.
    graph.set_thread_width(id, 0);
    REQUIRE(graph.nodes().front().thread_width == 0);
    REQUIRE_THROWS_AS(graph.set_thread_width(cg::unassigned_node_id, 2), std::out_of_range);
    REQUIRE_THROWS_AS(graph.set_thread_width(id, 1U << 20), std::invalid_argument);
}

TEST_CASE("ThreadPlanning - freeze never re-plans", "[ComputeGraph][ThreadPlanning]") {
    FatGraph  fixture;
    cg::Graph graph("frozen");
    fixture.capture(graph);

    graph.plan_threads(/*freeze=*/true);
    REQUIRE_FALSE(graph.thread_replan_armed());

    std::vector<unsigned> planned;
    for (auto const &node : graph.nodes()) {
        planned.push_back(node.thread_width);
    }

    cg::DataflowExecutor df;
    graph.execute(df);
    REQUIRE_FALSE(graph.thread_replan_armed());
    auto const first = bytes_of(fixture.c1);

    graph.execute(df);
    auto const second = bytes_of(fixture.c1);

    for (size_t i = 0; i < graph.nodes().size(); i++) {
        REQUIRE(graph.nodes()[i].thread_width == planned[i]);
    }
    REQUIRE(first == second);
}

// The trial's re-plan is a full planner run. It used to fire at the end of the
// first replay, so a graph built and executed once - one per chunk of a sweep,
// as the DLPNO (T0) triples are - paid for a plan it could never use, and on
// those graphs the re-plan took longer than the graph's own work. It now runs
// when the second replay starts. A re-plan always rewrites the admission
// priorities from measured times, so a cold plan left untouched by one execute
// is the sign that none ran.
TEST_CASE("ThreadPlanning - a graph executed once runs no re-plan", "[ComputeGraph][ThreadPlanning]") {
    FatGraph  fixture;
    cg::Graph graph("executed_once");
    fixture.capture(graph);

    graph.plan_threads();
    REQUIRE(graph.thread_replan_armed());

    auto const snapshot = [&]() {
        std::vector<std::pair<unsigned, std::int64_t>> s;
        for (auto const &node : graph.nodes()) {
            s.emplace_back(node.thread_width, node.admission_priority);
        }
        return s;
    };
    auto const cold = snapshot();

    cg::DataflowExecutor df;
    graph.execute(df);
    CHECK(snapshot() == cold);
    // Still owed: the re-plan waits for a second replay. That it then runs, and the trial closes,
    // is the measured-trial case above.
    CHECK(graph.thread_replan_armed());
}

// A plan prices each contraction layout once and reuses the price for every node with that layout
// (a graph built per chunk of a sweep repeats a few layouts across thousands of nodes). Two
// contractions with the same letters and dims but an operand at a different stride are different
// layouts and must be priced apart: the second is chained on the first, so the plan's critical path
// is the sum of their two prices, each taken alone.
TEST_CASE("ThreadPlanning - a reused contraction price is keyed on strides too", "[ComputeGraph][ThreadPlanning]") {
    constexpr size_t  n   = 96;
    Tensor<double, 2> a   = create_random_tensor<double>("a", n, n);
    Tensor<double, 2> b   = create_random_tensor<double>("b", n, n);
    Tensor<double, 3> big = create_random_tensor<double>("big", 2, n, n);
    Tensor<double, 2> c1  = create_zero_tensor<double>("c1", n, n);
    Tensor<double, 2> c2  = create_zero_tensor<double>("c2", n, n);
    auto              bv  = big(0, All, All); // n x n at strides (2, 2n): no element of it is next to another

    cg::CostModel const model = cg::CostModel::built_in();
    auto const          path  = [&](auto &&emit) {
        cg::Graph graph("priced");
        {
            cg::CaptureGuard const guard(graph);
            emit();
        }
        cg::passes::ThreadPlanning planner(model, 1);
        planner.run(graph);
        return planner.critical_path_after_us();
    };

    double const plain   = path([&] { cg::einsum("ik;kj->ij", &c1, a, b); });
    double const strided = path([&] { cg::einsum("ik;kj->ij", &c2, c1, bv); });
    REQUIRE(plain != strided); // otherwise the case cannot tell a reused price from a fresh one

    double const chained = path([&] {
        cg::einsum("ik;kj->ij", &c1, a, b);
        cg::einsum("ik;kj->ij", &c2, c1, bv);
    });
    CHECK(chained == strided + plain);

    // And a repeated layout is the same price twice.
    double const repeated = path([&] {
        cg::einsum("ik;kj->ij", &c1, a, b);
        cg::einsum("ik;kj->ij", &c2, c1, b);
    });
    double const second   = path([&] { cg::einsum("ik;kj->ij", &c2, c1, b); });
    CHECK(repeated == second + plain);
}

TEST_CASE("ThreadPlanning - a plan for another machine is not run", "[ComputeGraph][ThreadPlanning]") {
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    FatGraph  fixture;
    cg::Graph graph("stale_plan");
    fixture.capture(graph);
    graph.plan_threads(/*freeze=*/true);

    bool any_wide = false;
    for (auto const &node : graph.nodes()) {
        any_wide = any_wide || node.thread_width > 1;
    }
    if (!any_wide) {
        SKIP("the cost model gave this graph no width, so there is no stale plan to reject");
    }

    // The widths are unchanged; only the machine they claim to be for moves.
    graph.set_planned_thread_count(p + 1);

    cg::reset_stale_thread_plan_fallbacks();
    cg::DataflowExecutor df;
    graph.execute(df);

    REQUIRE(cg::stale_thread_plan_fallbacks() == 1);
    // Still correct, just narrow: the fallback is today's unplanned behavior.
    auto const stale = values_of(fixture.c1);

    graph.set_planned_thread_count(p);
    graph.execute(df);
    REQUIRE(cg::stale_thread_plan_fallbacks() == 1);
    // Not bit-for-bit: this replay honors widths and the rejected one did not,
    // and the vendor fence makes that a different summation order rather than
    // the same one. What must hold is that rejecting a plan cost accuracy
    // nothing.
    auto const honored = worst_difference(values_of(fixture.c1), stale);
    INFO("stale-plan replay against the honored one, worst difference " << honored);
    REQUIRE(honored < 1e-12);
}

TEST_CASE("ThreadPlanning - a planned replay is deterministic at fixed P", "[ComputeGraph][ThreadPlanning]") {
    FatGraph  fixture;
    cg::Graph graph("determinism");
    fixture.capture(graph);
    graph.plan_threads(/*freeze=*/true);

    cg::DataflowExecutor df;
    graph.execute(df);
    auto const first_c1 = bytes_of(fixture.c1);
    auto const first_c2 = bytes_of(fixture.c2);

    graph.execute(df);
    REQUIRE(bytes_of(fixture.c1) == first_c1);
    REQUIRE(bytes_of(fixture.c2) == first_c2);
}

TEST_CASE("ThreadPlanning - the triples contractions are widened", "[ComputeGraph][ThreadPlanning]") {
    // The shape the moldable plan exists for: a rank-3 contraction against a
    // rank-2 factor, accumulated through a permute, six permutations deep. Both
    // kinds are einsums-threaded now - the contraction because PackedGemm keeps
    // it in its own packed loops under a width the wrappers would clamp - so
    // both must come back above 1 on a machine with threads to divide.
    unsigned const p = machine_threads();
    if (p < 4) {
        SKIP("plan needs at least four threads to have anything to divide");
    }

    constexpr size_t n = 220;

    cg::Graph  graph("triples_shaped");
    auto      &scratch    = graph.declare_runtime_tensor<double>("scratch", {n, n, n});
    auto      &w          = graph.declare_runtime_tensor<double>("W", {n, n, n});
    auto      &k          = graph.declare_runtime_tensor<double>("K_xvvv", {n, n, n});
    auto      &t          = graph.declare_runtime_tensor<double>("t_kj", {n, n});
    auto const scratch_id = graph.find_tensor_id_by_ptr(&scratch);
    auto const w_id       = graph.find_tensor_id_by_ptr(&w);
    auto const k_id       = graph.find_tensor_id_by_ptr(&k);
    auto const t_id       = graph.find_tensor_id_by_ptr(&t);

    for (int perm = 0; perm < 6; perm++) {
        cg::Node contract;
        contract.kind    = cg::OpKind::Einsum;
        contract.label   = fmt::format("abc <- abd ; cd [{}]", perm);
        contract.inputs  = {k_id, t_id};
        contract.outputs = {scratch_id};
        contract.execute = []() {};
        graph.add_node(std::move(contract));

        cg::Node accumulate;
        accumulate.kind    = cg::OpKind::Permute;
        accumulate.label   = fmt::format("W <- scratch [{}]", perm);
        accumulate.inputs  = {scratch_id};
        accumulate.outputs = {w_id};
        accumulate.execute = []() {};
        graph.add_node(std::move(accumulate));
    }

    cg::passes::ThreadPlanning planner(p);
    planner.run(graph);

    std::vector<std::string> widths;
    unsigned                 wide_contractions = 0;
    unsigned                 wide_permutes     = 0;
    for (auto const &node : graph.nodes()) {
        widths.push_back(fmt::format("{} = {}", node.label, node.thread_width));
        if (node.kind == cg::OpKind::Einsum && node.thread_width > 1) {
            wide_contractions++;
        }
        if (node.kind == cg::OpKind::Permute && node.thread_width > 1) {
            wide_permutes++;
        }
    }
    INFO(fmt::format("planned widths on {} threads: {}", p, fmt::join(widths, ", ")));
    REQUIRE(wide_contractions > 0);
    REQUIRE(wide_permutes > 0);
}

// Many similar nodes tied on the critical path, on a machine their count already
// fills. The search turned each of them down in its own round, and every round
// re-priced the whole graph and simulated its whole schedule, so planning was
// quadratic in the node count. Each of these steps adds area to a schedule that is
// already as long as its area, so the area bound must turn every one of them down
// without a simulation, and the plan must still be all width 1.
TEST_CASE("ThreadPlanning - tied lanes that fill the machine are turned down without simulating", "[ComputeGraph][ThreadPlanning]") {
    cg::CostModel model                 = cg::CostModel::built_in();
    model.cpu.max_threads               = 8;
    model.cpu.kernel_launch_overhead_us = 0.0;
    model.cpu.thread_efficiency         = {
        cg::EfficiencyCurve{.family = cg::KernelFamily::Elementwise, .widths = {1, 2, 4, 8}, .speedup = {1.0, 1.8, 3.0, 4.5}}};

    constexpr int kLanes  = 32;
    constexpr int kLength = 8;
    cg::Graph     graph("tied_lanes");
    for (int lane = 0; lane < kLanes; lane++) {
        auto prev = shell(graph, fmt::format("in{}", lane), 2048);
        for (int step = 0; step < kLength; step++) {
            auto const out = shell(graph, fmt::format("r{}_{}", lane, step), 2048);
            graph.add_node(work_node(fmt::format("n{}_{}", lane, step), prev, out));
            prev = out;
        }
    }

    cg::passes::ThreadPlanning planner(model, 8);
    planner.run(graph);

    CHECK(planner.num_widened() == 0);
    CHECK(planner.num_rounds_kept() == 0);
    // Every node was a candidate and every one was turned down...
    CHECK(planner.num_rounds_undone() == kLanes * kLength);
    // ...and not one of them cost a simulation.
    CHECK(planner.num_rounds_bounded() == planner.num_rounds_undone());
    for (auto const &node : graph.nodes()) {
        CHECK(node.thread_width == 1);
    }
}

// Each undone step costs the search a full simulation of the schedule, and on a large graph
// nearly every step is undone, so the search stops after kRejectionLimit undone in a row. The
// steps it gives up come after the ones that carry the gain, so a stopped search keeps the plan
// it had: never worse than where it started, never better than the full search. This six-node
// graph on 16 threads keeps 16 steps and then undoes 4 by simulation in its last pass, which keeps
// nothing, so stopping anywhere in that run costs the plan nothing.
TEST_CASE("ThreadPlanning - the search stops after a run of undone steps", "[ComputeGraph][ThreadPlanning]") {
    cg::CostModel model                 = cg::CostModel::built_in();
    model.cpu.max_threads               = 24;
    model.cpu.kernel_launch_overhead_us = 0.0;
    model.cpu.thread_efficiency         = {cg::EfficiencyCurve{
        .family = cg::KernelFamily::Elementwise, .widths = {1, 2, 4, 8, 16, 24}, .speedup = {1.0, 1.8, 3.0, 4.5, 6.0, 6.5}}};

    struct Spec {
        size_t           extent;
        std::vector<int> reads; // earlier nodes whose outputs this one reads
    };
    std::vector<Spec> const specs = {{4096, {}}, {2048, {0}}, {512, {1, 1}}, {4096, {}}, {1024, {3, 0}}, {3072, {4, 4}}};

    auto const plan = [&](std::size_t limit) {
        cg::Graph                 graph("six_nodes");
        std::vector<cg::TensorId> outs;
        for (size_t i = 0; i < specs.size(); i++) {
            cg::Node node = work_node(fmt::format("n{}", i), shell(graph, fmt::format("in{}", i), specs[i].extent),
                                      shell(graph, fmt::format("out{}", i), specs[i].extent));
            for (int const read : specs[i].reads) {
                node.inputs.push_back(outs[static_cast<size_t>(read)]);
            }
            outs.push_back(node.outputs[0]);
            graph.add_node(std::move(node));
        }
        cg::passes::ThreadPlanning planner(model, 16);
        planner.set_rejection_limit(limit);
        planner.run(graph);
        return planner;
    };

    CHECK(cg::passes::ThreadPlanning(model, 16).rejection_limit() == cg::passes::ThreadPlanning::kRejectionLimit);

    auto const full = plan(0);
    REQUIRE(full.num_searches_stopped() == 0);
    REQUIRE(full.num_rounds_kept() == 16);
    REQUIRE(full.num_rounds_undone() - full.num_rounds_bounded() == 4);

    auto const stopped = plan(1);
    CHECK(stopped.num_searches_stopped() == 1);
    CHECK(stopped.num_rounds_undone() - stopped.num_rounds_bounded() == 1);
    CHECK(stopped.num_rounds_kept() == full.num_rounds_kept());
    CHECK(stopped.makespan_after_us() == full.makespan_after_us());

    // The run is exactly four long: a limit of four stops on its last step, and five never stops.
    auto const at_four = plan(4);
    CHECK(at_four.num_searches_stopped() == 1);
    CHECK(at_four.num_rounds_undone() - at_four.num_rounds_bounded() == 4);
    auto const roomy = plan(5);
    CHECK(roomy.num_searches_stopped() == 0);
    CHECK(roomy.makespan_after_us() == full.makespan_after_us());
}
