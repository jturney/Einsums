//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file DirectApplyRecursion.cpp
/// @brief Every pass that opts into sub-graph recursion, applied directly with
///        ``Graph::apply<P>()`` to a graph whose work lives in a loop body and a conditional.
///
/// ``Graph::apply<P>()`` reaches loop bodies and branches through the same driver as
/// ``PassManager`` (``run_pass_tree``). RecursionPlumbing.cpp pins that the driver visits the
/// sub-graphs and which passes opt in; nothing there checks that a pass is CORRECT on what it
/// finds inside one. Here the top level holds only a Loop node and a Conditional node, so any
/// rewrite a pass makes happens inside a sub-graph, and the executed numbers are checked
/// against brute-force references (``reference_einsum`` / ``reference_permute``) applied once
/// per iteration.
///
/// The same program is also captured flat, at the top level of a second graph. A pass that
/// rewrites the flat program must rewrite each sub-graph copy the same way: that is what
/// shows the pass reached the body rather than silently stopping at the loop header.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetrizerExpansion.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetrizerFolding.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetrizerLinearity.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetryDetection.hpp>
#include <Einsums/ComputeGraph/Passes/AntisymmetryInference.hpp>
#include <Einsums/ComputeGraph/Passes/FactorizationPass.hpp>
#include <Einsums/ComputeGraph/Passes/LaplaceTransform.hpp>
#include <Einsums/ComputeGraph/Passes/TiledExpansion.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using einsums::testing::reference_einsum;
using einsums::testing::reference_permute;

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

constexpr std::size_t kI          = 4;
constexpr std::size_t kK          = 3;
constexpr std::size_t kJ          = 5;
constexpr std::size_t kIterations = 3;

using RT = RuntimeTensor<double>;

using Ref = einsums::testing::ReferenceResult<double>;

template <typename... Dims>
RT random(char const *name, Dims... dims) {
    return RT(create_random_tensor<double>(name, dims...));
}

/// Every tensor the program touches, held as @p X: RT for the operands a graph runs on, Ref for
/// the expected state. Inputs and outputs alike are compared after execution, so a pass that
/// writes into a caller's input is caught as well.
template <typename X>
struct OperandsState {
    X A, B1, B2, S, M, X_, Y, R, G1, G2, Z, v, W3, O, TEI, Dm, J, K;

    static constexpr std::array names = {"A", "B1", "B2", "S", "M", "X", "Y", "R", "G1", "G2", "Z", "v", "W3", "O", "TEI", "Dm", "J", "K"};
    auto                        members() const { return std::tie(A, B1, B2, S, M, X_, Y, R, G1, G2, Z, v, W3, O, TEI, Dm, J, K); }
};

/// Capture the mixed program into @p graph. One statement per pattern a pass exists to rewrite:
///   - a scale followed by an einsum accumulating into the same tensor (ScaleAbsorption),
///   - two einsums sharing operand A and accumulating into R (DistributiveFactoring),
///   - a permute whose only reader is an einsum (PermuteFusion),
///   - two independent GEMM-shaped einsums of one shape (GEMMBatching),
///   - two axpby updates of one pair (ElementWiseFusion),
///   - a two-step chain through a graph-owned intermediate (ContractionPlanning, InplaceOptimization),
///   - the 2J - K transpose pair over one operand (LinearCombinationContractionFolding),
///   - J and K contracted from one four-index stream (StreamContractionFusion).
struct Operands : OperandsState<RT> {
    Operands()
        : OperandsState<RT>{random("A", kI, kK),      random("B1", kK, kJ), random("B2", kK, kJ),          random("S", kK, kI),
                            random("M", kK, kK),      random("X", kI, kJ),  random("Y", kI, kJ),           random("R", kI, kJ),
                            random("G1", kI, kJ),     random("G2", kI, kJ), random("Z", kI, kJ),           random("v", kK),
                            random("W3", kK, kI, kI), random("O", kI, kI),  random("TEI", kK, kK, kK, kK), random("Dm", kK, kK),
                            random("J", kK, kK),      random("K", kK, kK)} {}

    void capture(cg::Graph &graph) {
        auto &P = graph.create_zero_runtime_tensor<double>("P", std::vector<std::size_t>{kI, kK});
        auto &T = graph.create_zero_runtime_tensor<double>("T", std::vector<std::size_t>{kI, kK});

        cg::CaptureGuard const guard(graph);
        cg::scale(3.0, &R);
        cg::einsum("ij <- ik ; kj", 1.0, &R, 1.0, A, B1);
        cg::einsum("ij <- ik ; kj", 1.0, &R, 1.0, A, B2);

        cg::permute("ik <- ki", 0.0, &P, 1.0, S);
        cg::einsum("ij <- ik ; kj", 0.0, &G1, 1.0, P, B1);
        cg::einsum("ij <- ik ; kj", 0.0, &G2, 1.0, A, B2);

        cg::axpby(0.5, X_, 2.0, &Y);
        cg::axpby(1.0, X_, 0.5, &Y);

        cg::einsum("ik <- il ; lk", 0.0, &T, 1.0, A, M);
        cg::einsum("ij <- ik ; kj", 0.0, &Z, 1.0, T, B1);

        cg::einsum("i,j <- k ; k,i,j", 0.0, &O, 2.0, v, W3);
        cg::einsum("i,j <- k ; k,j,i", 1.0, &O, -1.0, v, W3);

        cg::einsum("i,j <- i,j,k,l ; k,l", 0.0, &J, 2.0, TEI, Dm);
        cg::einsum("i,j <- i,k,j,l ; k,l", 0.0, &K, -1.0, TEI, Dm);
    }

    /// One execution of the program by the brute-force reference, extending @p o.
    static void reference(OperandsState<Ref> &o) {
        o.R = reference_permute("ij <- ij", 0.0, o.R, 3.0, o.R);
        o.R = reference_einsum("ij <- ik ; kj", 1.0, o.R, 1.0, o.A, o.B1);
        o.R = reference_einsum("ij <- ik ; kj", 1.0, o.R, 1.0, o.A, o.B2);

        auto const P = reference_permute("ik <- ki", o.S);
        o.G1         = reference_einsum("ij <- ik ; kj", P, o.B1);
        o.G2         = reference_einsum("ij <- ik ; kj", o.A, o.B2);

        auto const once = reference_permute("ij <- ij", 2.0, o.Y, 0.5, o.X_);
        o.Y             = reference_permute("ij <- ij", 0.5, once, 1.0, o.X_);

        o.Z = reference_einsum("ij <- ik ; kj", reference_einsum("ik <- il ; lk", o.A, o.M), o.B1);

        auto const two_j = reference_einsum("ij <- k ; kij", 2.0, o.v, o.W3);
        o.O              = reference_einsum("ij <- k ; kji", 1.0, two_j, -1.0, o.v, o.W3);

        o.J = reference_einsum("ij <- ijkl ; kl", 2.0, o.TEI, o.Dm);
        o.K = reference_einsum("ij <- ikjl ; kl", -1.0, o.TEI, o.Dm);
    }
};

/// ``T1 = A B`` then ``out = T1 C`` with a 100x1 * 1x100 * 100x1 shape, whose cheap
/// parenthesization is the other one, through a graph-owned interior.
template <typename X>
struct ChainState {
    X A, B, C, out;

    static constexpr std::array names = {"A", "B", "C", "out"};
    auto                        members() const { return std::tie(A, B, C, out); }
};

struct ChainProgram : ChainState<RT> {
    ChainProgram() : ChainState<RT>{random("A", 100, 1), random("B", 1, 100), random("C", 100, 1), random("out", 100, 1)} {}

    void capture(cg::Graph &graph) {
        auto                  &T1 = graph.create_zero_runtime_tensor<double>("T1", std::vector<std::size_t>{100, 100});
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", 0.0, &T1, 1.0, A, B);
        cg::einsum("ik;kj->ij", 0.0, &out, 1.0, T1, C);
    }
    static void reference(ChainState<Ref> &s) {
        s.out = reference_einsum("ij <- ik ; kj", reference_einsum("ij <- ik ; kj", s.A, s.B), s.C);
    }
};

/// ``R += A B1`` and ``R += A B2``, the two-term sum over a shared operand. Accumulating,
/// so every iteration of the loop shows in the answer.
template <typename X>
struct FactorState {
    X A, B1, B2, R;

    static constexpr std::array names = {"A", "B1", "B2", "R"};
    auto                        members() const { return std::tie(A, B1, B2, R); }
};

struct FactorProgram : FactorState<RT> {
    FactorProgram() : FactorState<RT>{random("A", kI, kK), random("B1", kK, kJ), random("B2", kK, kJ), random("R", kI, kJ)} {}

    void capture(cg::Graph &graph) {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", 1.0, &R, 1.0, A, B1);
        cg::einsum("ik;kj->ij", 1.0, &R, 1.0, A, B2);
    }
    static void reference(FactorState<Ref> &s) {
        s.R = reference_einsum("ij <- ik ; kj", 1.0, s.R, 1.0, s.A, s.B1);
        s.R = reference_einsum("ij <- ik ; kj", 1.0, s.R, 1.0, s.A, s.B2);
    }
};

/// J and K from one four-index operand large enough to clear the stream threshold.
template <typename X>
struct StreamState {
    X TEI, D, J, K;

    static constexpr std::array names = {"TEI", "D", "J", "K"};
    auto                        members() const { return std::tie(TEI, D, J, K); }
};

struct StreamProgram : StreamState<RT> {
    static constexpr std::size_t kN = 40;

    StreamProgram() : StreamState<RT>{random("TEI", kN, kN, kN, kN), random("D", kN, kN), random("J", kN, kN), random("K", kN, kN)} {}

    void capture(cg::Graph &graph) {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,j,k,l ; k,l", 0.0, &J, 2.0, TEI, D);
        cg::einsum("i,j <- i,k,j,l ; k,l", 0.0, &K, -1.0, TEI, D);
    }
    static void reference(StreamState<Ref> &s) {
        s.J = reference_einsum("ij <- ijkl ; kl", 2.0, s.TEI, s.D);
        s.K = reference_einsum("ij <- ikjl ; kl", -1.0, s.TEI, s.D);
    }
};

/// Two independent GEMMs of one shape and one set of prefactors.
template <typename X>
struct BatchState {
    X A1, B1, A2, B2, C1, C2;

    static constexpr std::array names = {"A1", "B1", "A2", "B2", "C1", "C2"};
    auto                        members() const { return std::tie(A1, B1, A2, B2, C1, C2); }
};

struct BatchProgram : BatchState<RT> {
    BatchProgram()
        : BatchState<RT>{random("A1", 8, 6), random("B1", 6, 7), random("A2", 8, 6),
                         random("B2", 6, 7), random("C1", 8, 7), random("C2", 8, 7)} {}

    void capture(cg::Graph &graph) {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", 0.0, &C1, 1.0, A1, B1);
        cg::einsum("ik;kj->ij", 0.0, &C2, 1.0, A2, B2);
    }
    static void reference(BatchState<Ref> &s) {
        s.C1 = reference_einsum("ij <- ik ; kj", s.A1, s.B1);
        s.C2 = reference_einsum("ij <- ik ; kj", s.A2, s.B2);
    }
};

/// ``X = A B``, ``Y = 2 (X * B)`` elementwise, ``out = Y A``: X dies at the elementwise
/// product whose output is aligned with it, so Y can take X's storage.
template <typename X>
struct InplaceState {
    X A, B, out;

    static constexpr std::array names = {"A", "B", "out"};
    auto                        members() const { return std::tie(A, B, out); }
};

struct InplaceProgram : InplaceState<RT> {
    InplaceProgram() : InplaceState<RT>{random("A", 6, 6), random("B", 6, 6), random("out", 6, 6)} {}

    void capture(cg::Graph &graph) {
        auto                  &X = graph.create_zero_runtime_tensor<double>("X", std::vector<std::size_t>{6, 6});
        auto                  &Y = graph.create_zero_runtime_tensor<double>("Y", std::vector<std::size_t>{6, 6});
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", 0.0, &X, 1.0, A, B);
        cg::direct_product(2.0, X, B, 0.0, &Y);
        cg::einsum("ik;kj->ij", 0.0, &out, 1.0, Y, A);
    }
    static void reference(InplaceState<Ref> &s) {
        auto const X = reference_einsum("ij <- ik ; kj", s.A, s.B);
        auto const Y = reference_einsum("ij <- ij ; ij", 2.0, X, s.B);
        s.out        = reference_einsum("ij <- ik ; kj", Y, s.A);
    }
};

/// The expected state of @p ops before anything runs: each tensor's own values, exactly.
template <template <typename> class State>
State<Ref> reference_state(State<RT> const &ops) {
    return std::apply([](auto const &...m) { return State<Ref>{einsums::testing::reference_of(m)...}; }, ops.members());
}

/// A fast CPU whose GEMM time is dominated by FLOP count, so ContractionPlanning prefers the
/// cheap parenthesization on any machine.
cg::CostModel skewed_model() {
    cg::CostModel model;
    model.cpu.peak_gflops_fp64          = 100.0;
    model.cpu.mem_bandwidth_gbps        = 40.0;
    model.cpu.kernel_launch_overhead_us = 0.1;
    model.cpu.name                      = "TestCPU";
    return model;
}

/// Contractions ruinously slow and memory traffic free, so DistributiveFactoring factors.
cg::CostModel favors_factoring() {
    cg::CostModel model;
    model.cpu.peak_gflops_fp64          = 1e-3;
    model.cpu.mem_bandwidth_gbps        = 1e6;
    model.cpu.kernel_launch_overhead_us = 0.0;
    model.cpu.alloc_overhead_us         = 0.0;
    model.cpu.gemm_efficiency.clear();
    return model;
}

/// Every tensor of @p got within the reference's bound of the same tensor of @p want.
template <template <typename> class State>
void require_close(State<RT> const &got, State<Ref> const &want, std::string_view where) {
    auto const one = [&](char const *name, RT const &g, Ref const &w) {
        INFO(where << ": operand " << name);
        einsums::testing::require_tensors_close(g, w);
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (one(State<RT>::names[I], std::get<I>(got.members()), std::get<I>(want.members())), ...);
    }(std::make_index_sequence<State<RT>::names.size()>{});
}

void require_well_formed(cg::Graph const &graph) {
    auto const problems = graph.verify();
    INFO(fmt::format("{}", fmt::join(problems, "\n")));
    REQUIRE(problems.empty());
}

/// The statistic a pass keeps for the rewrites it made, when it keeps one that counts per
/// site. A running total over the whole sub-graph tree within one apply.
template <typename P>
std::optional<std::size_t> rewrite_count(P const &pass) {
    namespace ps = cg::passes;
    if constexpr (std::is_same_v<P, ps::ScaleAbsorption>) {
        return pass.num_absorbed();
    } else if constexpr (std::is_same_v<P, ps::ElementWiseFusion>) {
        return pass.num_fused();
    } else if constexpr (std::is_same_v<P, ps::PermuteFusion>) {
        return pass.num_rewrites();
    } else if constexpr (std::is_same_v<P, ps::GEMMBatching>) {
        return pass.num_batches();
    } else if constexpr (std::is_same_v<P, ps::InplaceOptimization>) {
        return pass.num_merged();
    } else if constexpr (std::is_same_v<P, ps::DistributiveFactoring>) {
        return pass.num_groups();
    } else if constexpr (std::is_same_v<P, ps::LinearCombinationContractionFolding>) {
        return pass.num_groups();
    } else if constexpr (std::is_same_v<P, ps::ContractionPlanning>) {
        return pass.chains_restructured();
    } else if constexpr (std::is_same_v<P, ps::StreamContractionFusion>) {
        return pass.num_groups();
    } else if constexpr (std::is_same_v<P, ps::ConstantFolding>) {
        return pass.num_folded();
    } else if constexpr (std::is_same_v<P, ps::LayoutAssignment>) {
        return pass.num_relaid_out();
    } else {
        return std::nullopt;
    }
}

/// What the pass did to the program captured flat.
struct FlatOutcome {
    bool                       modified{false};
    std::optional<std::size_t> count;
};

/// Apply @p Pass (constructed from @p args) to @p Program captured flat and to the same
/// program captured in a loop body and both branches of a conditional, then execute both and
/// compare against the brute-force reference. Returns what the pass did to the flat capture,
/// so a caller can require that the comparison was not vacuous.
template <typename Program, typename Pass, typename... Args>
FlatOutcome check_direct_apply(Args const &...args) {
    // The flat program: what this pass does when nothing hides the program from it.
    Program   flat_ops;
    auto      flat_ref = reference_state(flat_ops);
    cg::Graph flat("direct_apply_flat");
    flat_ops.capture(flat);
    auto [flat_modified, flat_pass] = flat.template apply<Pass>(args...);
    require_well_formed(flat);
    std::size_t const flat_nodes = flat.num_nodes();
    flat.execute();
    Program::reference(flat_ref);
    require_close(flat_ops, flat_ref, "flat");

    // The nested program: the same statements, once in a loop body and once in each branch.
    Program loop_ops, then_ops, else_ops;
    auto    loop_ref = reference_state(loop_ops);
    auto    then_ref = reference_state(then_ops);
    auto    else_ref = reference_state(else_ops);

    cg::Graph graph("direct_apply_nested");
    auto     &body = graph.add_loop("iters", kIterations + 2, [](std::size_t iter) { return iter + 1 < kIterations; });
    loop_ops.capture(body);
    auto [then_g, else_g] = graph.add_conditional("branch", [] { return true; });
    then_ops.capture(then_g);
    else_ops.capture(else_g);

    auto [modified, pass] = graph.template apply<Pass>(args...);
    require_well_formed(graph);

    // The pass reached every copy, and did to each what it did to the flat program.
    std::vector<cg::Graph const *> subs;
    std::as_const(graph).for_each_subgraph([&subs](cg::Graph const &sub) { subs.push_back(&sub); });
    REQUIRE(subs.size() == 3);
    for (cg::Graph const *sub : subs) {
        INFO("sub-graph " << sub->name());
        CHECK(sub->num_nodes() == flat_nodes);
    }
    CHECK(modified == flat_modified);
    auto const flat_count = rewrite_count(flat_pass);
    if (flat_count.has_value()) {
        // Three copies and nothing at the top level, so a counter kept across the whole tree
        // reads three times the flat count. A driver that stopped at the loop header reads zero,
        // and a counter reset per sub-graph reads one copy's worth.
        INFO("flat count " << *flat_count);
        CHECK(*rewrite_count(pass) == 3 * *flat_count);
    }

    graph.execute();
    for (std::size_t iter = 0; iter < kIterations; ++iter) {
        Program::reference(loop_ref);
    }
    Program::reference(then_ref);
    require_close(loop_ops, loop_ref, "loop body");
    require_close(then_ops, then_ref, "taken branch");
    require_close(else_ops, else_ref, "untaken branch");

    // A replay runs the rewritten bodies again from the state the first run left.
    graph.execute();
    for (std::size_t iter = 0; iter < kIterations; ++iter) {
        Program::reference(loop_ref);
    }
    Program::reference(then_ref);
    require_close(loop_ops, loop_ref, "loop body, replay");
    require_close(then_ops, then_ref, "taken branch, replay");
    require_close(else_ops, else_ref, "untaken branch, replay");

    return {.modified = flat_modified, .count = flat_count};
}

/// The passes whose default instance rewrites the mixed program, so the sweep is not vacuous
/// for them. The others either need a tuned instance (the targeted cases below) or have
/// nothing in a dense double program to act on, where the sweep still pins that they leave a
/// body correct.
template <typename P>
constexpr bool kRewritesMixedProgram =
    std::is_same_v<P, cg::passes::ScaleAbsorption> || std::is_same_v<P, cg::passes::ElementWiseFusion> ||
    std::is_same_v<P, cg::passes::PermuteFusion> || std::is_same_v<P, cg::passes::LinearCombinationContractionFolding> ||
    std::is_same_v<P, cg::passes::Reorder> || std::is_same_v<P, cg::passes::RegionIdentity>;

} // namespace

// Defends: Graph::apply<P>() driving an opt-in pass into a loop body and both branches of a
// conditional, the path a caller takes when applying one pass by hand. Each pass must leave
// every sub-graph well formed, compute the same numbers as the program run by brute force
// (three loop iterations, the taken branch once, the untaken branch not at all), and treat
// each sub-graph copy of the program the way it treats the program captured flat. The list
// is every pass whose recurse_into_subgraphs() is true, plus two that walk the tree themselves; the
// first REQUIRE fails if one stops reaching the bodies.
TEMPLATE_TEST_CASE("Direct apply - an opt-in pass is correct inside a loop body and a conditional",
                   "[ComputeGraph][Recursion][DirectApply]", cg::passes::AntisymmetrizerExpansion, cg::passes::AntisymmetrizerFolding,
                   cg::passes::AntisymmetrizerLinearity, cg::passes::AntisymmetryDetection, cg::passes::AntisymmetryInference,
                   cg::passes::ConstantFolding, cg::passes::ContractionPlanning, cg::passes::CrossSpaceValidation,
                   cg::passes::DeltaElimination, cg::passes::DistributiveFactoring, cg::passes::ElementWiseFusion,
                   cg::passes::FactorizationPass, cg::passes::GEMMBatching, cg::passes::InplaceOptimization, cg::passes::LaplaceTransform,
                   cg::passes::LayoutAssignment, cg::passes::LinearCombinationContractionFolding, cg::passes::MultiTermFactorization,
                   cg::passes::PermuteFusion, cg::passes::ProvenancePropagation, cg::passes::RegionIdentity, cg::passes::Reorder,
                   cg::passes::ScaleAbsorption, cg::passes::ScalingAnalysis, cg::passes::SpacePropagation, cg::passes::StreamAssignment,
                   cg::passes::StreamContractionFusion, cg::passes::SymmetrizedAccumulation, cg::passes::SymmetryPropagation,
                   cg::passes::TiledExpansion, cg::passes::TransferElimination, cg::passes::TransferInsertion) {
    using Pass = TestType;
    // A pass that walks the sub-graph tree inside run() reaches the bodies without the driver.
    constexpr bool descends_itself =
        std::is_same_v<Pass, cg::passes::SymmetrizedAccumulation> || std::is_same_v<Pass, cg::passes::TiledExpansion>;
    REQUIRE((Pass{}.recurse_into_subgraphs() || descends_itself));

    FlatOutcome const outcome = check_direct_apply<Operands, Pass>();
    if constexpr (kRewritesMixedProgram<Pass>) {
        CHECK(outcome.modified);
        CHECK(outcome.count.value_or(1) > 0);
    }
}

// Defends: ContractionPlanning restructuring a chain inside a loop body when applied directly.
// The mixed program's chain is too small for the default cost model to reorder, so a tuned
// model is passed through apply's forwarded constructor arguments.
TEST_CASE("Direct apply - ContractionPlanning restructures a chain inside a loop body", "[ComputeGraph][Recursion][DirectApply]") {
    FlatOutcome const outcome = check_direct_apply<ChainProgram, cg::passes::ContractionPlanning>(skewed_model());
    CHECK(outcome.count.value_or(0) == 1);
}

// Defends: DistributiveFactoring rewriting a shared-operand sum inside a loop body when
// applied directly. The sum accumulates, so a rewrite that ran the body the wrong number of
// times, or dropped a term, shows in the answer.
TEST_CASE("Direct apply - DistributiveFactoring factors a sum inside a loop body", "[ComputeGraph][Recursion][DirectApply]") {
    FlatOutcome const outcome = check_direct_apply<FactorProgram, cg::passes::DistributiveFactoring>(favors_factoring());
    CHECK(outcome.count.value_or(0) == 1);
}

// Defends: StreamContractionFusion fusing two contractions over one stream inside a loop
// body. Its fused node is an opaque executor, so the numbers are the only thing that shows it
// read the right operands.
TEST_CASE("Direct apply - StreamContractionFusion fuses a stream inside a loop body", "[ComputeGraph][Recursion][DirectApply]") {
    FlatOutcome const outcome = check_direct_apply<StreamProgram, cg::passes::StreamContractionFusion>();
    CHECK(outcome.count.value_or(0) == 1);
}

// Defends: GEMMBatching forming a batch inside a loop body when applied directly.
TEST_CASE("Direct apply - GEMMBatching batches GEMMs inside a loop body", "[ComputeGraph][Recursion][DirectApply]") {
    FlatOutcome const outcome = check_direct_apply<BatchProgram, cg::passes::GEMMBatching>();
    CHECK(outcome.count.value_or(0) == 1);
}

// Defends: InplaceOptimization merging a body intermediate onto a dying one when applied
// directly. A merge that aliased the wrong buffer, or one that outlived the iteration, would
// corrupt the next iteration's product.
TEST_CASE("Direct apply - InplaceOptimization merges storage inside a loop body", "[ComputeGraph][Recursion][DirectApply]") {
    FlatOutcome const outcome = check_direct_apply<InplaceProgram, cg::passes::InplaceOptimization>();
    CHECK(outcome.count.value_or(0) == 1);
}
