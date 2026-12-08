//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Direct-sum index spaces: ri = obs + cabs, declared with each part's extent, and views of an axis
// over ri taken by part name. Expected values come from testing::reference_einsum over blocks cut
// out of the operands by hand, so the oracle shares no code with the view resolution under test.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

constexpr std::size_t kOcc  = 2;
constexpr std::size_t kVir  = 3;
constexpr std::size_t kObs  = kOcc + kVir;
constexpr std::size_t kCabs = 4;
constexpr std::size_t kRi   = kObs + kCabs;

/// ri = obs + cabs, and obs = occ + vir, in a registry the case owns.
struct Spaces {
    cg::SpaceRegistry registry;
    cg::SpaceId       ri, obs, cabs, occ, vir;

    Spaces() {
        ri   = registry.register_space(cg::IndexSpace{.name = "ri", .scale_symbol = "r"});
        obs  = registry.register_space(cg::IndexSpace{.name = "obs", .scale_symbol = "n"});
        cabs = registry.register_space(cg::IndexSpace{.name = "cabs", .scale_symbol = "c"});
        occ  = registry.register_space(cg::IndexSpace{.name = "occ", .scale_symbol = "o"});
        vir  = registry.register_space(cg::IndexSpace{.name = "vir", .scale_symbol = "v"});
        registry.declare_direct_sum("ri", {{"obs", kObs}, {"cabs", kCabs}});
        registry.declare_direct_sum("obs", {{"occ", kOcc}, {"vir", kVir}});
    }
};

/// The block [r0, r0 + nr) x [c0, c0 + nc) of @p M, copied out by element.
RuntimeTensor<double> block(RuntimeTensor<double> const &M, std::size_t r0, std::size_t nr, std::size_t c0, std::size_t nc) {
    RuntimeTensor<double> out("block", std::vector<std::size_t>{nr, nc});
    for (std::size_t r = 0; r < nr; ++r) {
        for (std::size_t c = 0; c < nc; ++c) {
            out(std::vector<std::size_t>{r, c}) = M(std::vector<std::size_t>{r0 + r, c0 + c});
        }
    }
    return out;
}

} // namespace

TEST_CASE("DirectSumSpaces - a layout gives each part its offset and implies the relations", "[ComputeGraph][Spaces][DirectSum]") {
    Spaces s;
    auto  &reg = s.registry;

    CHECK(reg.direct_sum_extent(s.ri) == kRi);
    CHECK(reg.direct_sum_extent(s.obs) == kObs);
    CHECK_FALSE(reg.direct_sum_extent(s.cabs).has_value());
    CHECK(reg.direct_sum_parts(s.ri) == std::vector<cg::SpaceId>{s.obs, s.cabs});
    CHECK(reg.direct_sum_parts(s.cabs).empty());

    CHECK(reg.subspace_range(s.ri, s.obs) == std::pair<std::size_t, std::size_t>{0, kObs});
    CHECK(reg.subspace_range(s.ri, s.cabs) == std::pair<std::size_t, std::size_t>{kObs, kCabs});
    // Through the nested sum: vir is the second part of obs, the first part of ri.
    CHECK(reg.subspace_range(s.ri, s.vir) == std::pair<std::size_t, std::size_t>{kOcc, kVir});
    CHECK_FALSE(reg.subspace_range(s.obs, s.cabs).has_value());
    CHECK_FALSE(reg.subspace_range(s.cabs, s.ri).has_value());

    CHECK(reg.is_contained(s.cabs, s.ri) == cg::Tristate::Yes);
    CHECK(reg.is_contained(s.vir, s.ri) == cg::Tristate::Yes);
    CHECK(reg.is_disjoint(s.obs, s.cabs) == cg::Tristate::Yes);
    CHECK(reg.is_disjoint(s.occ, s.cabs) == cg::Tristate::Yes);

    // The same layout again changes nothing.
    REQUIRE_NOTHROW(reg.declare_direct_sum("ri", {{"obs", kObs}, {"cabs", kCabs}}));
    CHECK(reg.direct_sum_extent(s.ri) == kRi);
}

TEST_CASE("DirectSumSpaces - malformed or contradictory layouts are refused whole", "[ComputeGraph][Spaces][DirectSum]") {
    Spaces s;
    auto  &reg = s.registry;
    auto   aux = reg.register_space(cg::IndexSpace{.name = "aux", .scale_symbol = "x"});
    auto   df  = reg.register_space(cg::IndexSpace{.name = "df", .scale_symbol = "d"});
    (void)aux;

    CHECK_THROWS_WITH(reg.declare_direct_sum("ri", {{"obs", kObs}, {"cabs", kCabs + 1}}),
                      Catch::Matchers::ContainsSubstring("different direct-sum layout"));
    CHECK_THROWS_WITH(reg.declare_direct_sum("nope", {{"obs", 1}}), Catch::Matchers::ContainsSubstring("no space named 'nope'"));
    CHECK_THROWS_WITH(reg.declare_direct_sum("df", {}), Catch::Matchers::ContainsSubstring("at least one part"));
    CHECK_THROWS_WITH(reg.declare_direct_sum("df", {{"df", 1}}), Catch::Matchers::ContainsSubstring("part of itself"));
    CHECK_THROWS_WITH(reg.declare_direct_sum("df", {{"aux", 1}, {"aux", 2}}), Catch::Matchers::ContainsSubstring("appears twice"));
    // A nested sum's total and the extent it is given must agree, whichever is declared first.
    CHECK_THROWS_WITH(reg.declare_direct_sum("df", {{"obs", kObs + 1}}), Catch::Matchers::ContainsSubstring("itself the direct sum"));
    CHECK_THROWS_WITH(reg.declare_direct_sum("cabs", {{"aux", kCabs - 1}}), Catch::Matchers::ContainsSubstring("is a part of 'ri'"));
    CHECK_FALSE(reg.direct_sum_extent(s.cabs).has_value());

    // Containment the other way round contradicts the layout, and nothing of it is kept.
    reg.declare_contained(df, aux);
    CHECK_THROWS_WITH(reg.declare_direct_sum("df", {{"aux", 1}}), Catch::Matchers::ContainsSubstring("contradicts"));
    CHECK_FALSE(reg.direct_sum_extent(df).has_value());
    CHECK(reg.is_contained(aux, df) != cg::Tristate::Yes);
    // Two parts already declared to overlap cannot be disjoint parts of one sum.
    auto shell = reg.register_space(cg::IndexSpace{.name = "shell", .scale_symbol = "s"});
    auto inner = reg.register_space(cg::IndexSpace{.name = "inner", .scale_symbol = "i"});
    reg.declare_contained(inner, aux);
    CHECK_THROWS(reg.declare_direct_sum("shell", {{"aux", 2}, {"inner", 1}}));
    CHECK_FALSE(reg.direct_sum_extent(shell).has_value());
    CHECK(reg.is_contained(aux, shell) != cg::Tristate::Yes);
}

TEST_CASE("DirectSumSpaces - a view by part name reads that block and carries its spaces", "[ComputeGraph][Spaces][DirectSum]") {
    Spaces                      s;
    RuntimeTensor<double> const K(create_random_tensor<double>("K", kRi, kRi));
    RuntimeTensor<double> const X(create_random_tensor<double>("X", kCabs, kVir));
    RuntimeTensor<double>       R("R", std::vector<std::size_t>{kObs, kVir});
    RuntimeTensor<double>       Rv("Rv", std::vector<std::size_t>{kVir, kVir});

    cg::Graph graph("direct_sum_view");
    graph.set_space_registry(s.registry);
    graph.annotate_spaces(K, {s.ri, s.ri});
    cg::TensorId oc_view{};
    {
        cg::CaptureGuard const capture(graph);
        auto                  &K_oc = cg::view_subspaces(K, {"obs", "cabs"});
        auto                  &K_vv = cg::view_subspaces(K, {"vir", "vir"});
        cg::einsum("p,a <- p,c ; c,a", 0.0, &R, 1.0, K_oc, X);
        cg::einsum("a,b <- a,b ; a,b", 0.0, &Rv, 1.0, K_vv, K_vv);
        oc_view = graph.find_tensor_id_by_ptr(&K_oc);
        CHECK(graph.tensor_spaces(oc_view) == std::vector<cg::SpaceId>{s.obs, s.cabs});
    }
    graph.execute();

    auto const                  K_oc = block(K, 0, kObs, kObs, kCabs);
    auto const                  K_vv = block(K, kOcc, kVir, kOcc, kVir);
    RuntimeTensor<double> const Z("Z", std::vector<std::size_t>{kObs, kVir});
    RuntimeTensor<double> const Zv("Zv", std::vector<std::size_t>{kVir, kVir});
    testing::require_tensors_close(R, testing::reference_einsum("p,a <- p,c ; c,a", 0.0, Z, 1.0, K_oc, X));
    testing::require_tensors_close(Rv, testing::reference_einsum("a,b <- a,b ; a,b", 0.0, Zv, 1.0, K_vv, K_vv));
}

TEST_CASE("DirectSumSpaces - a view by part name mixes with ranges and whole axes", "[ComputeGraph][Spaces][DirectSum]") {
    Spaces                      s;
    RuntimeTensor<double> const K(create_random_tensor<double>("K", kRi, kRi));
    RuntimeTensor<double>       out("out", std::vector<std::size_t>{kCabs, kRi});

    cg::Graph graph("direct_sum_mixed");
    graph.set_space_registry(s.registry);
    graph.annotate_spaces(K, {s.ri, s.ri});
    {
        cg::CaptureGuard const capture(graph);
        auto                  &K_c = cg::view_subspaces_python(K, {{-1, -1}, {-1, -1}}, {"cabs", ""});
        auto                  &K_r = cg::view_subspaces_python(K, {{-1, -1}, {1, 3}}, {"ri", ""});
        CHECK(graph.tensor_spaces(graph.find_tensor_id_by_ptr(&K_c)) == std::vector<cg::SpaceId>{s.cabs, s.ri});
        // A range axis selects no space, so it is left unannotated.
        auto const &range_spaces = graph.tensor_spaces(graph.find_tensor_id_by_ptr(&K_r));
        CHECK((range_spaces.size() < 2 || !range_spaces[1].valid()));
        cg::permute("c,r <- c,r", 0.0, &out, 1.0, K_c);
    }
    graph.execute();
    auto const expected = block(K, kObs, kCabs, 0, kRi);
    for (std::size_t c = 0; c < kCabs; ++c) {
        for (std::size_t r = 0; r < kRi; ++r) {
            CHECK(out(std::vector<std::size_t>{c, r}) == expected(std::vector<std::size_t>{c, r}));
        }
    }
}

TEST_CASE("DirectSumSpaces - a view by part name refuses what it cannot resolve", "[ComputeGraph][Spaces][DirectSum]") {
    Spaces                      s;
    RuntimeTensor<double> const K(create_random_tensor<double>("K", kRi, kRi));
    RuntimeTensor<double> const U(create_random_tensor<double>("U", kRi, kRi));
    RuntimeTensor<double> const W(create_random_tensor<double>("W", kRi + 1, kRi));

    cg::Graph graph("direct_sum_refusals");
    graph.set_space_registry(s.registry);
    graph.annotate_spaces(K, {s.ri, s.cabs});
    graph.annotate_spaces(W, {s.ri, s.ri});
    cg::CaptureGuard const capture(graph);

    CHECK_THROWS_WITH(cg::view_subspaces(K, {"nope", ""}), Catch::Matchers::ContainsSubstring("no space named 'nope'"));
    CHECK_THROWS_WITH(cg::view_subspaces(U, {"cabs", ""}), Catch::Matchers::ContainsSubstring("carries no space annotation"));
    CHECK_THROWS_WITH(cg::view_subspaces(K, {"", "obs"}), Catch::Matchers::ContainsSubstring("is not a part of 'cabs'"));
    CHECK_THROWS_WITH(cg::view_subspaces(W, {"cabs", ""}), Catch::Matchers::ContainsSubstring("totals 9"));
    CHECK_THROWS_WITH(cg::view_subspaces(K, {"cabs"}), Catch::Matchers::ContainsSubstring("for a rank-2 parent"));
}
