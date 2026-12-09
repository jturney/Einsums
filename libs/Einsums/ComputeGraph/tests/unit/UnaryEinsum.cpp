//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The one-operand einsum: diagonals, traces, partial traces and axis sums of one tensor.
//
// Expected values come from testing::reference_einsum, which takes two operands. A one-operand
// einsum "c <- a" equals the two-operand "c <- a ; c" against a tensor of ones over C's letters
// (multiplying by one is exact), so that is the oracle: the reference's brute-force loop, sharing
// no code with the kernel under test. A scalar C has no letters, so the ones then span A's first.
// Each case runs eagerly and captured, and a captured graph replays twice, so an
// accumulate-instead-of-assign bug shows as a wrong second answer.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/GraphIR.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>

#include <algorithm>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// The letters of a comma-separated index list; empty for a blank one.
std::vector<std::string> letters_of(std::string_view list) {
    std::vector<std::string> out;
    std::string              current;
    for (char const ch : list) {
        if (ch == ',') {
            out.push_back(current);
            current.clear();
        } else if (ch != ' ') {
            current += ch;
        }
    }
    if (!current.empty()) {
        out.push_back(current);
    }
    return out;
}

std::string join(std::vector<std::string> const &letters) {
    std::string out;
    for (std::size_t i = 0; i < letters.size(); ++i) {
        out += (i == 0 ? "" : ",") + letters[i];
    }
    return out;
}

/// The ones operand and the two-operand spec that make the reference compute "c <- a".
template <typename T, typename AType>
std::pair<RuntimeTensor<T>, std::string> ones_operand(std::string_view c, std::string_view a, AType const &A) {
    auto const a_letters = letters_of(a);
    auto       b_letters = letters_of(c);
    if (b_letters.empty()) {
        b_letters.push_back(a_letters.front());
    }
    std::vector<std::size_t> dims;
    for (auto const &letter : b_letters) {
        auto const axis = static_cast<std::size_t>(std::ranges::find(a_letters, letter) - a_letters.begin());
        dims.push_back(A.dim(axis));
    }
    RuntimeTensor<T> ones("ones", dims);
    for (std::size_t i = 0; i < ones.size(); ++i) {
        ones.data()[i] = T{1};
    }
    return {std::move(ones), std::string{c} + " <- " + std::string{a} + " ; " + join(b_letters)};
}

/// A tensor of @p dims whose values are random and nonzero.
template <typename T>
RuntimeTensor<T> random_runtime(std::string const &name, std::vector<std::size_t> const &dims) {
    RuntimeTensor<T> t(name, dims);
    auto const       flat = create_random_tensor<T>("flat", std::max<std::size_t>(1, t.size()));
    for (std::size_t i = 0; i < t.size(); ++i) {
        t.data()[i] = flat.data()[i];
    }
    return t;
}

template <typename Body>
void run(bool captured, Body body) {
    if (!captured) {
        body();
        return;
    }
    cg::Graph graph("unary_einsum");
    {
        cg::CaptureGuard const guard(graph);
        body();
    }
    graph.execute();
    graph.execute();
}

/// A one-operand spec, as the F12 work and the edge cases spell them.
struct Case {
    std::string_view c;    ///< Output letters.
    std::string_view a;    ///< Operand letters.
    std::string_view what; ///< What it computes.
};

constexpr std::array kCases{
    Case{"i,j", "i,j,i,j", "pair diagonal X(ij,ij), numpy ijij->ij"},
    Case{"i,j", "i,j,j,i", "exchanged pair diagonal X(ij,ji), numpy ijji->ij"},
    Case{"p,q", "p,i,q,i", "partial trace over one letter, numpy piqi->pq"},
    Case{"", "i,i", "full trace into a scalar"},
    Case{"i", "i,i,i", "a letter three times"},
    Case{"i", "i,j,k", "two summed letters"},
    Case{"j,i", "i,j", "a pure relabeling"},
    Case{"k,i", "i,j,k,j", "a diagonal, a sum and a transpose at once"},
};

/// The operand extent of each letter in the cases: i and p 3, j and q 4, k 2.
std::size_t extent_of(std::string const &letter) {
    if (letter == "j" || letter == "q") {
        return 4;
    }
    if (letter == "k") {
        return 2;
    }
    return 3;
}

std::vector<std::size_t> dims_for(std::string_view letters) {
    std::vector<std::size_t> dims;
    for (auto const &letter : letters_of(letters)) {
        dims.push_back(extent_of(letter));
    }
    return dims;
}

/// Prefactors with an imaginary part for a complex type, so a dropped one is seen.
template <typename T>
T value(double re, double im) {
    if constexpr (IsComplexV<T>) {
        return T{static_cast<RemoveComplexT<T>>(re), static_cast<RemoveComplexT<T>>(im)};
    } else {
        return static_cast<T>(re);
    }
}

} // namespace

// ── values ───────────────────────────────────────────────────────────────────

TEMPLATE_LIST_TEST_CASE("UnaryEinsum - every case matches the reference, overwriting and accumulating", "[ComputeGraph][UnaryEinsum]",
                        testing::AllScalarTypes) {
    using T             = TestType;
    bool const captured = GENERATE(false, true);
    bool const conj     = GENERATE(false, true);

    for (auto const &tc : kCases) {
        INFO(tc.what << " captured " << captured << " conj " << conj);
        std::string const spec = std::string{tc.c} + " <- " + std::string{tc.a};
        auto const        A    = random_runtime<T>("A", dims_for(tc.a));
        auto [ones, ref_spec]  = ones_operand<T>(tc.c, tc.a, A);

        // Overwrite: C starts as poison, which must not survive.
        RuntimeTensor<T> C("C", dims_for(tc.c));
        for (std::size_t i = 0; i < C.size(); ++i) {
            C.data()[i] = T{1e30F};
        }
        run(captured, [&] { cg::einsum(cg::UnaryEinsumFormatString(std::string_view{spec}), T{0}, &C, T{1}, A, conj); });
        testing::require_tensors_close(C, testing::reference_einsum(ref_spec, T{1}, A, ones, conj, false));

        // Accumulate with both prefactors set. A replay accumulates again, so the captured
        // expectation is two applications.
        auto const       C0   = random_runtime<T>("C0", dims_for(tc.c));
        RuntimeTensor<T> acc  = C0;
        T const          c_pf = value<T>(0.5, 0.25);
        T const          a_pf = value<T>(-1.5, 2.0);
        run(captured, [&] { cg::einsum(cg::UnaryEinsumFormatString(std::string_view{spec}), c_pf, &acc, a_pf, A, conj); });
        auto once = testing::reference_einsum(ref_spec, c_pf, C0, a_pf, A, ones, conj, false);
        if (captured) {
            testing::require_tensors_close(acc, testing::reference_einsum(ref_spec, c_pf, once, a_pf, A, ones, conj, false));
        } else {
            testing::require_tensors_close(acc, once);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("UnaryEinsum - a strided view operand and a strided view output", "[ComputeGraph][UnaryEinsum]",
                        testing::AllScalarTypes) {
    using T             = TestType;
    bool const captured = GENERATE(false, true);

    // X is a slice of a larger parent, so every axis walks by a stride the slice did not choose,
    // and D is a slice too, so the write walks by stride as well.
    auto       parent  = create_random_tensor<T>("parent", 5, 4, 5, 4);
    auto       X       = parent(Range{1, 4}, All, Range{2, 5}, All);
    auto       dparent = create_zero_tensor<T>("dparent", 5, 6);
    auto       D       = dparent(Range{1, 4}, Range{1, 5});
    auto const X0      = Tensor<T, 4>(X);

    run(captured, [&] { cg::einsum("i,j <- i,j,i,j", &D, X); });
    auto [ones, ref_spec] = ones_operand<T>("i,j", "i,j,i,j", X0);
    testing::require_tensors_close(Tensor<T, 2>(D), testing::reference_einsum(ref_spec, X0, ones));
    // The parent outside the view is untouched.
    for (std::size_t j = 0; j < 6; ++j) {
        REQUIRE(dparent(0, j) == T{0});
        REQUIRE(dparent(4, j) == T{0});
    }
}

// ── edge cases ───────────────────────────────────────────────────────────────

TEST_CASE("UnaryEinsum - zero extents", "[ComputeGraph][UnaryEinsum]") {
    bool const captured = GENERATE(false, true);
    INFO("captured " << captured);

    SECTION("a zero summed extent scales C by its prefactor exactly once") {
        RuntimeTensor<double> X("X", std::vector<size_t>{3, 0, 3});
        RuntimeTensor<double> J("J", std::vector<size_t>{3, 3});
        for (std::size_t i = 0; i < J.size(); ++i) {
            J.data()[i] = 2.0;
        }
        run(captured, [&] { cg::einsum("p,q <- p,i,q", 0.5, &J, 3.0, X); });
        double const expected = captured ? 0.5 : 1.0; // two replays halve it twice
        for (std::size_t i = 0; i < J.size(); ++i) {
            REQUIRE(J.data()[i] == expected);
        }
    }
    SECTION("a zero summed extent with c_pf zero overwrites C with zeros") {
        RuntimeTensor<double> X("X", std::vector<size_t>{0, 0});
        RuntimeTensor<double> t("t", std::vector<size_t>{});
        t.data()[0] = 1e30;
        run(captured, [&] { cg::einsum(" <- i,i", &t, X); });
        REQUIRE(t.data()[0] == 0.0);
    }
    SECTION("a zero output extent is a no-op") {
        RuntimeTensor<double> X("X", std::vector<size_t>{0, 4, 0, 4});
        RuntimeTensor<double> D("D", std::vector<size_t>{0, 4});
        run(captured, [&] { cg::einsum("i,j <- i,j,i,j", &D, X); });
        REQUIRE(D.size() == 0);
    }
}

// ── rejections ───────────────────────────────────────────────────────────────

TEST_CASE("UnaryEinsum - a malformed spec, rank or extent is refused at the API", "[ComputeGraph][UnaryEinsum]") {
    RuntimeTensor<double> X("X", std::vector<size_t>{3, 4, 3, 4});
    RuntimeTensor<double> D("D", std::vector<size_t>{3, 4});
    RuntimeTensor<double> E("E", std::vector<size_t>{3, 3});
    X.zero();

    cg::Graph graph("bad_unary_einsum");
    {
        cg::CaptureGuard const guard(graph);
        auto const             spec = [](std::string_view s) { return cg::UnaryEinsumFormatString(s); };
        CHECK_THROWS_WITH(cg::einsum(spec("i,j <- i,j,i,j ; i,j"), &D, X), Catch::Matchers::ContainsSubstring("no ';'"));
        CHECK_THROWS_WITH(cg::einsum(spec("i,j <- i,j,i,j"), &D, D), Catch::Matchers::ContainsSubstring("rank"));
        CHECK_THROWS_WITH(cg::einsum(spec("i,k <- i,j,i,j"), &D, X), Catch::Matchers::ContainsSubstring("'k' does not appear"));
        CHECK_THROWS_WITH(cg::einsum(spec("i,i <- i,j,i,j"), &E, X), Catch::Matchers::ContainsSubstring("more than once"));
        CHECK_THROWS_WITH(cg::einsum(spec("i,j <- P(i/j) i,j,i,j"), &D, X), Catch::Matchers::ContainsSubstring("permutation operators"));
        CHECK_THROWS_WITH(cg::einsum(spec("j,i <- i,j"), &E, E), Catch::Matchers::ContainsSubstring("overlaps"));
        // i is 3 on one axis and 4 on another.
        CHECK_THROWS_AS(cg::einsum(spec("i,j <- i,i,j,j"), &D, X), DimensionError);
        // The output's extent disagrees with the operand's.
        CHECK_THROWS_AS(cg::einsum(spec("i,j <- i,j,i,j"), &E, X), DimensionError);
    }
    // Nothing was recorded by a refused call.
    REQUIRE(graph.nodes().empty());
}

TEST_CASE("UnaryEinsum - overlap with the operand", "[ComputeGraph][UnaryEinsum]") {
    SECTION("the identity on the same tensor runs in place") {
        auto       A  = create_random_tensor<double>("A", 3, 4);
        auto const A0 = A;
        cg::einsum("i,j <- i,j", 2.0, &A, 3.0, A);
        for (std::size_t i = 0; i < A.size(); ++i) {
            REQUIRE(A.data()[i] == 2.0 * A0.data()[i] + 3.0 * A0.data()[i]);
        }
    }
    SECTION("a diagonal written into its own operand is refused") {
        auto M    = create_random_tensor<double>("M", 4, 4);
        auto diag = M(All, 0);
        CHECK_THROWS_AS(cg::einsum("i <- i,i", &diag, M), std::invalid_argument);
    }
    SECTION("a relabeling onto its own operand is refused") {
        RuntimeTensor<double> M("M", std::vector<size_t>{3, 3});
        M.zero();
        CHECK_THROWS_AS(cg::einsum("j,i <- i,j", &M, M), std::invalid_argument);
    }
    SECTION("a relabeling between two tensors declared on a graph is captured and runs") {
        // Declared tensors have no storage until a replay gives them some, so both started at no
        // byte, which read as the same byte: every one-operand einsum between two of them was
        // refused at capture as writing over its operand.
        auto const X = create_random_tensor<double>("X", 3, 4);
        cg::Graph  graph("declared_relabel");
        auto      &T = graph.declare_runtime_tensor<double>("T", {3, 4}, /*intermediate=*/true);
        auto      &R = graph.declare_runtime_tensor<double>("R", {4, 3});
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("i,j <- i,j", &T, X);
            REQUIRE_NOTHROW(cg::einsum("j,i <- i,j", &R, T));
        }
        auto passes = cg::PassManager::create_default();
        graph.apply(passes);
        graph.execute();
        testing::require_tensors_close(R, testing::reference_permute("j,i <- i,j", X));
    }
    SECTION("a relabeling onto a view of its own declared operand is refused when it runs") {
        // Nothing about a declared tensor's elements is provable at capture, so the kernel checks
        // the operands again once they have storage.
        cg::Graph graph("declared_overlap");
        auto     &M = graph.declare_runtime_tensor<double>("M", {3, 3});
        {
            cg::CaptureGuard const guard(graph);
            auto const             whole = cg::ViewAxis::full();
            auto                  &all   = cg::view_runtime(M, {whole, whole});
            cg::einsum("j,i <- i,j", &all, M);
        }
        auto passes = cg::PassManager::create_default();
        graph.apply(passes);
        CHECK_THROWS_WITH(graph.execute(), Catch::Matchers::ContainsSubstring("overlaps the operand"));
    }
}

// ── threads, recording, passes ───────────────────────────────────────────────

TEST_CASE("UnaryEinsum - a partial trace is bit-identical with one thread and with many", "[ComputeGraph][UnaryEinsum]") {
    // Many output elements, so the many-thread run divides them among threads, and a long sum.
    RuntimeTensor<double> G("G", std::vector<size_t>{40, 33, 40, 33});
    for (std::size_t i = 0; i < G.size(); ++i) {
        G.data()[i] = std::sin(static_cast<double>(i)) * 1e3 + 1e-3 * static_cast<double>(i % 7);
    }
    RuntimeTensor<double> serial("serial", std::vector<size_t>{40, 40});
    RuntimeTensor<double> wide("wide", std::vector<size_t>{40, 40});

#ifdef _OPENMP
    int const prior = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    cg::einsum("p,q <- p,i,q,i", &serial, G);
#ifdef _OPENMP
    omp_set_num_threads(std::max(prior, 4));
#endif
    cg::einsum("p,q <- p,i,q,i", &wide, G);
#ifdef _OPENMP
    omp_set_num_threads(prior);
#endif
    REQUIRE(std::memcmp(serial.data(), wide.data(), serial.size() * sizeof(double)) == 0);
}

TEST_CASE("UnaryEinsum - a captured call records one UnaryEinsum node that reads C only when it accumulates",
          "[ComputeGraph][UnaryEinsum]") {
    RuntimeTensor<double> X("X", std::vector<size_t>{3, 4, 3, 4});
    RuntimeTensor<double> D("D", std::vector<size_t>{3, 4});
    RuntimeTensor<double> J("J", std::vector<size_t>{3, 3});
    X.zero();

    cg::Graph graph("unary_einsum_nodes");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- i,j,i,j", &D, X);
        cg::einsum("p,q <- p,i,q,i", 1.0, &J, 1.0, X);
    }
    auto const &nodes = graph.nodes();
    REQUIRE(nodes.size() == 2);
    for (auto const &node : nodes) {
        REQUIRE(node.kind == cg::OpKind::UnaryEinsum);
        REQUIRE(node.op_data.holds<cg::UnaryEinsumDescriptor>());
        // A pass that recognizes a permute by its descriptor must not see one here.
        REQUIRE(node.op_data.get_if<cg::PermuteDescriptor>() == nullptr);
    }
    REQUIRE_FALSE(cg::reads_destination(nodes[0]));
    REQUIRE(nodes[0].inputs.size() == 1);
    REQUIRE(cg::reads_destination(nodes[1]));
    REQUIRE(nodes[1].inputs.size() == 2); // X, then J as the trailing destination input
    REQUIRE(graph.verify().empty());
}

TEST_CASE("UnaryEinsum - results hold under the default passes and inside a loop body", "[ComputeGraph][UnaryEinsum]") {
    auto const            X = create_random_tensor<double>("X", 3, 4, 3, 4);
    RuntimeTensor<double> D("D", std::vector<size_t>{3, 4});
    RuntimeTensor<double> J("J", std::vector<size_t>{3, 3});
    J.zero();
    cg::Graph graph("unary_einsum_loop");
    auto     &body = graph.add_loop("iter", 3, [](size_t iter) -> bool { return iter + 1 < 3; });
    {
        cg::CaptureGuard const guard(body);
        cg::einsum("i,j <- i,j,i,j", &D, X);
        cg::einsum("p,q <- p,i,q,i", 1.0, &J, 1.0, X);
    }
    auto passes = cg::PassManager::create_default();
    graph.apply(passes);
    graph.execute();

    auto [d_ones, d_spec] = ones_operand<double>("i,j", "i,j,i,j", X);
    testing::require_tensors_close(D, testing::reference_einsum(d_spec, X, d_ones));
    // Three iterations accumulate the partial trace three times.
    auto [j_ones, j_spec] = ones_operand<double>("p,q", "p,i,q,i", X);
    auto const once       = testing::reference_einsum(j_spec, X, j_ones);
    testing::require_tensors_close(J, testing::reference_accumulated(once, 3));
}

TEMPLATE_LIST_TEST_CASE("UnaryEinsum - a one-operand einsum round-trips through GraphIR bitwise", "[ComputeGraph][UnaryEinsum][SaveLoad]",
                        testing::AllScalarTypes) {
    using T = TestType;
    // The exchanged diagonal pairs axis 0 with 3 and 1 with 2, so its operand is (3,4,4,3).
    auto X = create_random_tensor<T>("X", 3, 4, 4, 3);
    auto G = create_random_tensor<T>("G", 3, 4, 3, 4);
    auto D = create_zero_tensor<T>("D", 3, 4);
    auto J = create_zero_tensor<T>("J", 3, 3);

    cg::Graph graph("unary_einsum_ir");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i,j <- conj(i,j,j,i)", &D, X);
        cg::einsum("p,q <- p,i,q,i", T{0}, &J, value<T>(0.5, -1.0), G);
    }
    graph.execute();

    auto text = cg::save_graph_string(graph);
    INFO((text ? std::string{} : text.error().message));
    REQUIRE(text.has_value());
    REQUIRE_THAT(*text, Catch::Matchers::ContainsSubstring("\"UnaryEinsum\""));

    auto loaded = cg::load_graph_string(*text);
    INFO((loaded ? std::string{} : loaded.error().message));
    REQUIRE(loaded.has_value());
    auto D2 = create_zero_tensor<T>("D2", 3, 4);
    auto J2 = create_zero_tensor<T>("J2", 3, 3);
    loaded->bind("X", X);
    loaded->bind("G", G);
    loaded->bind("D", D2);
    loaded->bind("J", J2);
    loaded->execute();
    REQUIRE(std::memcmp(D.data(), D2.data(), D.size() * sizeof(T)) == 0);
    REQUIRE(std::memcmp(J.data(), J2.data(), J.size() * sizeof(T)) == 0);
}
