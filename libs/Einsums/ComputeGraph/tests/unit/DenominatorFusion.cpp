//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// DenominatorFusion replaces outer_sum -> direct_division -> (einsum | axpby) with one
// DenominatorEinsum node. Expected values come from testing::reference_einsum over the quotient
// X/D formed here by hand, element by element, in the order cg::outer_sum forms D: the reference's
// brute-force loop shares no code with the fused kernel, and the quotient it reads is the one the
// unfused chain stores.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <algorithm>
#include <cstring>
#include <string>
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

/// How many nodes of @p kind the graph holds at its top level, and how many outer sums.
std::size_t count_kind(cg::Graph const &graph, cg::OpKind kind) {
    return static_cast<std::size_t>(std::ranges::count_if(graph.nodes(), [kind](cg::Node const &n) { return n.kind == kind; }));
}
std::size_t count_outer_sums(cg::Graph const &graph) {
    return static_cast<std::size_t>(
        std::ranges::count_if(graph.nodes(), [](cg::Node const &n) { return n.op_data.get_if<cg::OuterSumDescriptor>() != nullptr; }));
}

/// Occupied energies below zero and virtual ones above, so every denominator is nonzero.
template <typename T>
RuntimeTensor<T> energies(std::string const &name, std::size_t n, double first, double step) {
    RuntimeTensor<T> e(name, std::vector<std::size_t>{n});
    for (std::size_t k = 0; k < n; ++k) {
        e(std::vector<std::size_t>{k}) = static_cast<T>(first + step * static_cast<double>(k));
    }
    return e;
}

/// The pair denominator e_i + e_j - e_a - e_b, summed in cg::outer_sum's order.
template <typename T>
T denominator(RuntimeTensor<T> const &eo, RuntimeTensor<T> const &ev, std::size_t i, std::size_t j, std::size_t a, std::size_t b) {
    T d{};
    d += T{1} * eo(std::vector<std::size_t>{i});
    d += T{1} * eo(std::vector<std::size_t>{j});
    d += T{-1} * ev(std::vector<std::size_t>{a});
    d += T{-1} * ev(std::vector<std::size_t>{b});
    return d;
}

/// X / D, the quotient the unfused chain stores.
template <typename T>
RuntimeTensor<T> quotient(RuntimeTensor<T> const &X, RuntimeTensor<T> const &eo, RuntimeTensor<T> const &ev) {
    RuntimeTensor<T> Q("Q", X.dims());
    for (std::size_t i = 0; i < X.dim(0); ++i) {
        for (std::size_t j = 0; j < X.dim(1); ++j) {
            for (std::size_t a = 0; a < X.dim(2); ++a) {
                for (std::size_t b = 0; b < X.dim(3); ++b) {
                    std::vector<std::size_t> const at{i, j, a, b};
                    Q(at) = X(at) / denominator(eo, ev, i, j, a, b);
                }
            }
        }
    }
    return Q;
}

template <typename T>
RuntimeTensor<T> ones_like(RuntimeTensor<T> const &X) {
    RuntimeTensor<T> ones("ones", X.dims());
    for (std::size_t k = 0; k < ones.size(); ++k) {
        ones.data()[k] = T{1};
    }
    return ones;
}

/// Record outer_sum into D, D's division of @p X into a quotient, and return the quotient.
template <typename T>
RuntimeTensor<T> &capture_quotient(cg::Graph &graph, RuntimeTensor<T> const &eo, RuntimeTensor<T> const &ev, RuntimeTensor<T> const &X,
                                   T alpha, RuntimeTensor<T> *D_in = nullptr) {
    std::size_t const o = eo.dim(0);
    std::size_t const v = ev.dim(0);
    RuntimeTensor<T> &D = D_in != nullptr ? *D_in : graph.create_runtime_tensor<T>("D", {o, o, v, v});
    if (D_in == nullptr) {
        cg::outer_sum(&D, std::vector<RuntimeTensor<T> const *>{&eo, &eo, &ev, &ev}, {1.0, 1.0, -1.0, -1.0});
    }
    auto &Tq = graph.create_runtime_tensor<T>("T", {o, o, v, v});
    cg::direct_division(alpha, X, D, T{0}, &Tq);
    return Tq;
}

/// The pass alone, returning it so the test can read its counters.
std::shared_ptr<cg::passes::DenominatorFusion> fuse(cg::Graph &graph) {
    auto            pass = std::make_shared<cg::passes::DenominatorFusion>();
    cg::PassManager manager;
    manager.add(pass);
    graph.apply(manager);
    return pass;
}

constexpr std::size_t kO = 3;
constexpr std::size_t kV = 4;

} // namespace

TEMPLATE_TEST_CASE("DenominatorFusion - an MP2 pair energy is summed without the denominator or the quotient",
                   "[ComputeGraph][DenominatorFusion]", float, double) {
    using T                   = TestType;
    auto const             eo = energies<T>("eo", kO, -2.0, 0.25);
    auto const             ev = energies<T>("ev", kV, 0.5, 0.375);
    auto const             C  = create_random_tensor<T>("C", kO, kO, kV, kV);
    auto const             G  = create_random_tensor<T>("G", kO, kO, kV, kV);
    RuntimeTensor<T> const Cr(C);
    RuntimeTensor<T> const Gr(G);

    // The divided operand in either slot, with prefactors on every stage, overwriting and accumulating.
    for (std::size_t slot : {std::size_t{0}, std::size_t{1}}) {
        for (T c_pf : {T{0}, T{0.5}}) {
            CAPTURE(slot, c_pf);
            RuntimeTensor<T> E("E", std::vector<std::size_t>{kO, kO});
            for (std::size_t k = 0; k < E.size(); ++k) {
                E.data()[k] = static_cast<T>(0.125 * static_cast<double>(k + 1));
            }
            RuntimeTensor<T> const E0(E);

            cg::Graph graph("mp2_pair_energy");
            {
                cg::CaptureGuard const capture(graph);
                auto                  &Tq = capture_quotient<T>(graph, eo, ev, Gr, T{2});
                if (slot == 1) {
                    cg::einsum("i,j <- i,j,a,b ; i,j,a,b", c_pf, &E, T{-0.5}, Cr, Tq);
                } else {
                    cg::einsum("i,j <- i,j,a,b ; i,j,a,b", c_pf, &E, T{-0.5}, Tq, Cr);
                }
            }
            auto const pass = fuse(graph);
            REQUIRE(pass->num_fused() == 1);
            CHECK(pass->num_sums_removed() == 1);
            CHECK(count_kind(graph, cg::OpKind::DenominatorEinsum) == 1);
            CHECK(count_kind(graph, cg::OpKind::DirectDivision) == 0);
            CHECK(count_kind(graph, cg::OpKind::Einsum) == 0);
            CHECK(count_outer_sums(graph) == 0);

            auto const Q    = quotient(Gr, eo, ev);
            auto const once = testing::reference_einsum("i,j <- i,j,a,b ; i,j,a,b", c_pf, E0, T{-1}, Cr, Q);
            graph.execute();
            testing::require_tensors_close(E, once);
            // A second replay accumulates onto the first when C is read.
            graph.execute();
            testing::require_tensors_close(E, testing::reference_einsum("i,j <- i,j,a,b ; i,j,a,b", c_pf, once, T{-1}, Cr, Q));
        }
    }
}

TEMPLATE_TEST_CASE("DenominatorFusion - a full energy lands in a scalar", "[ComputeGraph][DenominatorFusion]", float, double) {
    using T                   = TestType;
    auto const             eo = energies<T>("eo", kO, -1.5, 0.125);
    auto const             ev = energies<T>("ev", kV, 0.25, 0.5);
    RuntimeTensor<T> const G(create_random_tensor<T>("G", kO, kO, kV, kV));
    RuntimeTensor<T>       E("E", std::vector<std::size_t>{1});

    cg::Graph graph("mp2_energy");
    {
        cg::CaptureGuard const capture(graph);
        auto                  &Tq = capture_quotient<T>(graph, eo, ev, G, T{1});
        cg::einsum(" <- i,j,a,b ; i,j,a,b", T{0}, &E, T{1}, G, Tq);
    }
    REQUIRE(fuse(graph)->num_fused() == 1);
    graph.execute();
    RuntimeTensor<T> const E0("E0", std::vector<std::size_t>{1});
    testing::require_tensors_close(E, testing::reference_einsum(" <- i,j,a,b ; i,j,a,b", T{0}, E0, T{1}, G, quotient(G, eo, ev)));
}

TEMPLATE_TEST_CASE("DenominatorFusion - an amplitude update t = beta*t + a*(r/D) divides in the axpby", "[ComputeGraph][DenominatorFusion]",
                   float, double) {
    using T                   = TestType;
    auto const             eo = energies<T>("eo", kO, -2.0, 0.25);
    auto const             ev = energies<T>("ev", kV, 0.5, 0.375);
    RuntimeTensor<T> const R(create_random_tensor<T>("R", kO, kO, kV, kV));
    RuntimeTensor<T>       t(create_random_tensor<T>("t", kO, kO, kV, kV));
    RuntimeTensor<T> const t0(t);

    cg::Graph graph("cc_update");
    {
        cg::CaptureGuard const capture(graph);
        auto                  &Tq = capture_quotient<T>(graph, eo, ev, R, T{1});
        cg::axpby(T{0.75}, Tq, T{0.5}, &t);
    }
    REQUIRE(fuse(graph)->num_fused() == 1);
    CHECK(count_kind(graph, cg::OpKind::Axpby) == 0);
    graph.execute();

    auto const ones = ones_like(R);
    auto const spec = "i,j,a,b <- i,j,a,b ; i,j,a,b";
    testing::require_tensors_close(t, testing::reference_einsum(spec, T{0.5}, t0, T{0.75}, quotient(R, eo, ev), ones));
}

TEST_CASE("DenominatorFusion - one denominator shared by two divisions goes once both are fused", "[ComputeGraph][DenominatorFusion]") {
    auto const                  eo = energies<double>("eo", kO, -2.0, 0.25);
    auto const                  ev = energies<double>("ev", kV, 0.5, 0.375);
    RuntimeTensor<double> const C(create_random_tensor<double>("C", kO, kO, kV, kV));
    RuntimeTensor<double> const G(create_random_tensor<double>("G", kO, kO, kV, kV));
    RuntimeTensor<double>       E1("E1", std::vector<std::size_t>{kO, kO});
    RuntimeTensor<double>       E2("E2", std::vector<std::size_t>{kO, kO});

    cg::Graph graph("shared_denominator");
    {
        cg::CaptureGuard const capture(graph);
        auto                  &D = graph.create_runtime_tensor<double>("D", {kO, kO, kV, kV});
        cg::outer_sum(&D, std::vector<RuntimeTensor<double> const *>{&eo, &eo, &ev, &ev}, {1.0, 1.0, -1.0, -1.0});
        auto &T1 = capture_quotient<double>(graph, eo, ev, C, 1.0, &D);
        auto &T2 = capture_quotient<double>(graph, eo, ev, G, 1.0, &D);
        cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E1, 1.0, G, T1);
        cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E2, 1.0, C, T2);
    }
    auto const pass = fuse(graph);
    CHECK(pass->num_fused() == 2);
    CHECK(pass->num_sums_removed() == 1);
    CHECK(count_outer_sums(graph) == 0);
    graph.execute();
    RuntimeTensor<double> const Z("Z", std::vector<std::size_t>{kO, kO});
    testing::require_tensors_close(E1, testing::reference_einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, Z, 1.0, G, quotient(C, eo, ev)));
    testing::require_tensors_close(E2, testing::reference_einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, Z, 1.0, C, quotient(G, eo, ev)));
}

TEST_CASE("DenominatorFusion - the denominator stays when something else reads it", "[ComputeGraph][DenominatorFusion]") {
    auto const                  eo = energies<double>("eo", kO, -2.0, 0.25);
    auto const                  ev = energies<double>("ev", kV, 0.5, 0.375);
    RuntimeTensor<double> const G(create_random_tensor<double>("G", kO, kO, kV, kV));
    RuntimeTensor<double>       E("E", std::vector<std::size_t>{kO, kO});
    RuntimeTensor<double>       S("S", std::vector<std::size_t>{1});

    cg::Graph graph("denominator_read_twice");
    {
        cg::CaptureGuard const capture(graph);
        auto                  &D = graph.create_runtime_tensor<double>("D", {kO, kO, kV, kV});
        cg::outer_sum(&D, std::vector<RuntimeTensor<double> const *>{&eo, &eo, &ev, &ev}, {1.0, 1.0, -1.0, -1.0});
        auto &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0, &D);
        cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, G, Tq);
        cg::dot_python(&S, D, G);
    }
    auto const pass = fuse(graph);
    CHECK(pass->num_fused() == 1);
    CHECK(pass->num_sums_removed() == 0);
    CHECK(count_outer_sums(graph) == 1);
    graph.execute();
    RuntimeTensor<double> const Z("Z", std::vector<std::size_t>{kO, kO});
    testing::require_tensors_close(E, testing::reference_einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, Z, 1.0, G, quotient(G, eo, ev)));
}

TEST_CASE("DenominatorFusion - declines what it cannot prove", "[ComputeGraph][DenominatorFusion]") {
    auto const                  eo = energies<double>("eo", kO, -2.0, 0.25);
    auto const                  ev = energies<double>("ev", kV, 0.5, 0.375);
    RuntimeTensor<double> const C(create_random_tensor<double>("C", kO, kO, kV, kV));
    RuntimeTensor<double>       G(create_random_tensor<double>("G", kO, kO, kV, kV));
    RuntimeTensor<double>       E("E", std::vector<std::size_t>{kO, kO});

    auto run = [&](auto &&record) {
        cg::Graph graph("decline");
        {
            cg::CaptureGuard const capture(graph);
            record(graph);
        }
        return fuse(graph)->num_fused();
    };

    SECTION("the quotient is read twice") {
        CHECK(run([&](cg::Graph &graph) {
                  auto &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0);
                  cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
                  cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 1.0, &E, 1.0, G, Tq);
              }) == 0);
    }
    SECTION("the quotient is the caller's tensor") {
        RuntimeTensor<double> Tq("Tq", std::vector<std::size_t>{kO, kO, kV, kV});
        CHECK(run([&](cg::Graph &graph) {
                  auto &D = graph.create_runtime_tensor<double>("D", {kO, kO, kV, kV});
                  cg::outer_sum(&D, std::vector<RuntimeTensor<double> const *>{&eo, &eo, &ev, &ev}, {1.0, 1.0, -1.0, -1.0});
                  cg::direct_division(1.0, G, D, 0.0, &Tq);
                  cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
              }) == 0);
    }
    SECTION("the division accumulates") {
        CHECK(run([&](cg::Graph &graph) {
                  auto &D  = graph.create_runtime_tensor<double>("D", {kO, kO, kV, kV});
                  auto &Tq = graph.create_zero_runtime_tensor<double>("T", {kO, kO, kV, kV});
                  cg::outer_sum(&D, std::vector<RuntimeTensor<double> const *>{&eo, &eo, &ev, &ev}, {1.0, 1.0, -1.0, -1.0});
                  cg::direct_division(1.0, G, D, 1.0, &Tq);
                  cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
              }) == 0);
    }
    SECTION("the dividend is written between the division and its reader") {
        CHECK(run([&](cg::Graph &graph) {
                  auto &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0);
                  cg::scale(2.0, &G);
                  cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
              }) == 0);
    }
    SECTION("the reader is a permute") {
        RuntimeTensor<double> P("P", std::vector<std::size_t>{kO, kO, kV, kV});
        CHECK(run([&](cg::Graph &graph) {
                  auto &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0);
                  cg::permute("j,i,a,b <- i,j,a,b", 0.0, &P, 1.0, Tq);
              }) == 0);
    }
    SECTION("the divisor is not an outer sum") {
        RuntimeTensor<double> const D(create_random_tensor<double>("Dr", kO, kO, kV, kV));
        CHECK(run([&](cg::Graph &graph) {
                  auto &Tq = graph.create_runtime_tensor<double>("T", {kO, kO, kV, kV});
                  cg::direct_division(1.0, G, D, 0.0, &Tq);
                  cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
              }) == 0);
    }
}

TEST_CASE("DenominatorFusion - a zero virtual extent scales the pair energies once", "[ComputeGraph][DenominatorFusion]") {
    auto const                  eo = energies<double>("eo", kO, -2.0, 0.25);
    auto const                  ev = energies<double>("ev", 0, 0.5, 0.375);
    RuntimeTensor<double> const G("G", std::vector<std::size_t>{kO, kO, 0, 0});
    RuntimeTensor<double>       E("E", std::vector<std::size_t>{kO, kO});
    for (std::size_t k = 0; k < E.size(); ++k) {
        E.data()[k] = static_cast<double>(k + 1);
    }
    cg::Graph graph("empty_virtuals");
    {
        cg::CaptureGuard const capture(graph);
        auto                  &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0);
        cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.5, &E, 1.0, G, Tq);
    }
    REQUIRE(fuse(graph)->num_fused() == 1);
    graph.execute();
    for (std::size_t k = 0; k < E.size(); ++k) {
        CHECK(E.data()[k] == 0.5 * static_cast<double>(k + 1));
    }
}

TEST_CASE("DenominatorFusion - the fused sum does not depend on the thread count", "[ComputeGraph][DenominatorFusion]") {
#ifdef _OPENMP
    std::size_t const           o = 6, v = 20;
    auto const                  eo = energies<double>("eo", o, -2.0, 0.125);
    auto const                  ev = energies<double>("ev", v, 0.5, 0.0625);
    RuntimeTensor<double> const C(create_random_tensor<double>("C", o, o, v, v));
    RuntimeTensor<double> const G(create_random_tensor<double>("G", o, o, v, v));

    auto energy = [&](int threads) {
        RuntimeTensor<double> E("E", std::vector<std::size_t>{o, o});
        cg::Graph             graph("threads");
        {
            cg::CaptureGuard const capture(graph);
            auto                  &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0);
            cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
        }
        REQUIRE(fuse(graph)->num_fused() == 1);
        int const prior = omp_get_max_threads();
        omp_set_num_threads(threads);
        graph.execute();
        omp_set_num_threads(prior);
        return E;
    };
    auto const one  = energy(1);
    auto const many = energy(std::max(omp_get_max_threads(), 4));
    CHECK(std::memcmp(one.data(), many.data(), one.size() * sizeof(double)) == 0);
#endif
}

TEST_CASE("DenominatorFusion - the default passes fuse it, and a loop body is fused on its own level",
          "[ComputeGraph][DenominatorFusion]") {
    auto const                  eo = energies<double>("eo", kO, -2.0, 0.25);
    auto const                  ev = energies<double>("ev", kV, 0.5, 0.375);
    RuntimeTensor<double> const C(create_random_tensor<double>("C", kO, kO, kV, kV));
    RuntimeTensor<double> const G(create_random_tensor<double>("G", kO, kO, kV, kV));
    RuntimeTensor<double> const Z("Z", std::vector<std::size_t>{kO, kO});
    auto const                  once = testing::reference_einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, Z, 1.0, C, quotient(G, eo, ev));

    SECTION("default pipeline") {
        RuntimeTensor<double> E("E", std::vector<std::size_t>{kO, kO});
        cg::Graph             graph("default_pipeline");
        {
            cg::CaptureGuard const capture(graph);
            auto                  &Tq = capture_quotient<double>(graph, eo, ev, G, 1.0);
            cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 0.0, &E, 1.0, C, Tq);
        }
        auto passes = cg::PassManager::create_default();
        graph.apply(passes);
        CHECK(count_kind(graph, cg::OpKind::DenominatorEinsum) == 1);
        // The fused node is a resource decision, which a saved graph does not hold.
        auto const report = graph.serializability_report();
        CHECK(std::ranges::any_of(
            report, [](cg::SerializabilityBlocker const &b) { return b.reason.find("fused denominator") != std::string::npos; }));
        graph.execute();
        testing::require_tensors_close(E, once);
    }
    SECTION("loop body") {
        RuntimeTensor<double> E("E", std::vector<std::size_t>{kO, kO});
        E.zero();
        cg::Graph graph("loop");
        auto     &body = graph.add_loop("iter", 3, [](size_t iter) -> bool { return iter + 1 < 3; });
        {
            cg::CaptureGuard const capture(body);
            auto                  &Tq = capture_quotient<double>(body, eo, ev, G, 1.0);
            cg::einsum("i,j <- i,j,a,b ; i,j,a,b", 1.0, &E, 1.0, C, Tq);
        }
        auto const pass = fuse(graph);
        CHECK(pass->num_fused() == 1);
        CHECK(count_kind(body, cg::OpKind::DenominatorEinsum) == 1);
        graph.execute();
        testing::require_tensors_close(E, testing::reference_accumulated(once, 3));
    }
}
