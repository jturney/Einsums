//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file NodeFeatures.cpp
/// @brief What a node carries, and the check that a pass leaves alone what it does not understand.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/NodeFeatures.hpp>
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>

#include <algorithm>
#include <complex>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// Sets einsums:pass:verify for one test and restores it.
struct VerifyPasses {
    bool const previous = config::get(option::PassVerify);
    VerifyPasses() { config::set(option::PassVerify, true); }
    ~VerifyPasses() { config::set(option::PassVerify, previous); }
};

cg::NodeFeatures only_node(cg::Graph const &graph) {
    REQUIRE(graph.nodes().size() == 1);
    return cg::features_of(graph, graph.nodes()[0]);
}

/// Removes every einsum, the crudest possible rewrite, asking @ref understands first or not.
class EinsumRemover : public cg::OptimizerPass {
  public:
    EinsumRemover(std::optional<cg::NodeFeatures> understood, bool asks) : _understood(understood), _asks(asks) {}

    [[nodiscard]] std::string                     name() const override { return "EinsumRemover"; }
    [[nodiscard]] std::optional<cg::NodeFeatures> understood_features() const override { return _understood; }

    bool transform(cg::Graph &graph) override {
        std::vector<bool> remove(graph.nodes().size(), false);
        bool              any = false;
        for (std::size_t i = 0; i < graph.nodes().size(); i++) {
            auto const &node = graph.nodes()[i];
            if (node.kind == cg::OpKind::Einsum && (!_asks || admits(graph, node))) {
                remove[i] = true;
                any       = true;
            }
        }
        if (any) {
            graph.erase_nodes(remove);
        }
        return any;
    }

  private:
    std::optional<cg::NodeFeatures> _understood;
    bool                            _asks;
};

/// One plain contraction and one wrapped in P(i/j), over caller tensors.
void capture_plain_and_antisymmetrized(cg::Graph &graph, Tensor<double, 2> &C, Tensor<double, 2> &X, Tensor<double, 2> const &A) {
    cg::CaptureGuard const guard(graph);
    cg::einsum("ik;kj->ij", &C, A, A);
    cg::einsum("i,j <- P(i/j) i,k ; k,j", 0.0, &X, 1.0, A, A);
}

} // namespace

// Defends: the classifier every declaration is checked against. A feature it failed to see would
// let a pass rewrite a node it was never taught, which is the whole failure this exists to stop.
TEST_CASE("features_of names what a node carries", "[ComputeGraph][NodeFeatures]") {
    auto A = create_random_tensor<double>("A", 3, 3);
    auto B = create_random_tensor<double>("B", 3, 3);
    auto C = create_zero_tensor<double>("C", 3, 3);

    SECTION("a plain contraction carries nothing") {
        cg::Graph graph("plain");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ik;kj->ij", &C, A, B);
        }
        CHECK(only_node(graph).empty());
    }
    SECTION("permutation operators") {
        cg::Graph graph("operators");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("i,j <- P(i/j) i,k ; k,j", 0.0, &C, 1.0, A, B);
        }
        CHECK(only_node(graph) == cg::NodeFeature::PermutationOperators);
    }
    SECTION("conjugation and a complex prefactor") {
        using cd     = std::complex<double>;
        auto      Z  = create_random_tensor<cd>("Z", 3, 3);
        auto      ZC = create_zero_tensor<cd>("ZC", 3, 3);
        cg::Graph graph("complex");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", cd{0}, &ZC, cd{0.5, 0.5}, Z, Z, /*conj_a=*/true, /*conj_b=*/false);
        }
        CHECK(only_node(graph) == (cg::NodeFeature::Conjugation | cg::NodeFeature::ComplexPrefactor));
    }
    // The one-operand einsum carries the same two flags in its own descriptor; reading only the
    // two-operand one would let a pass rewrite a conjugating trace as a plain one.
    SECTION("conjugation and a complex prefactor on a one-operand einsum") {
        using cd     = std::complex<double>;
        auto      Z  = create_random_tensor<cd>("Z", 3, 3);
        auto      ZD = create_zero_tensor<cd>("ZD", 3);
        auto      D  = create_zero_tensor<double>("D", 3);
        cg::Graph graph("unary");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum(cg::UnaryEinsumFormatString{"i <- i,i"}, cd{0}, &ZD, cd{0.5, 0.5}, Z, /*conj_a=*/false);
            cg::einsum(cg::UnaryEinsumFormatString{"i <- i,i"}, cd{0}, &ZD, cd{1}, Z, /*conj_a=*/true);
            cg::einsum(cg::UnaryEinsumFormatString{"i <- i,i"}, 0.0, &D, 1.0, A, /*conj_a=*/false);
        }
        REQUIRE(graph.nodes().size() == 3);
        for (auto const &node : graph.nodes()) {
            REQUIRE(node.kind == cg::OpKind::UnaryEinsum);
        }
        CHECK(cg::features_of(graph, graph.nodes()[0]) == cg::NodeFeature::ComplexPrefactor);
        CHECK(cg::features_of(graph, graph.nodes()[1]) == cg::NodeFeature::Conjugation);
        CHECK(cg::features_of(graph, graph.nodes()[2]).empty());
    }
    SECTION("mixed precision") {
        auto      F = create_random_tensor<float>("F", 3, 3);
        cg::Graph graph("mixed");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, F, A);
        }
        CHECK(only_node(graph) == cg::NodeFeature::MixedPrecision);
    }
    SECTION("a bare scalar") {
        double    result = 0.0;
        cg::Graph graph("scalar");
        {
            cg::CaptureGuard const guard(graph);
            cg::dot(&result, A, B);
        }
        CHECK(only_node(graph) == cg::NodeFeature::RawScalar);
    }
    SECTION("a view, and the node that makes it") {
        auto      D = create_random_tensor<double>("D", 3, 4);
        auto      E = create_zero_tensor<double>("E", 3, 3);
        cg::Graph graph("view");
        {
            cg::CaptureGuard const guard(graph);
            auto                  &slice = cg::view(D, cg::ViewAxis::full(), cg::ViewAxis::range(0, 3));
            cg::einsum("ik;kj->ij", &E, slice, A);
        }
        auto const &contraction = graph.nodes().back();
        REQUIRE(contraction.kind == cg::OpKind::Einsum);
        CHECK(cg::features_of(graph, contraction) == cg::NodeFeature::Views);
        // The View node writes the slice it makes.
        auto const &making = graph.nodes().front();
        REQUIRE(making.kind == cg::OpKind::View);
        CHECK(cg::features_of(graph, making) == (cg::NodeFeature::Views | cg::NodeFeature::WritesView));
    }
    SECTION("a write through a view") {
        auto      D = create_zero_tensor<double>("D", 4, 3);
        cg::Graph graph("view write");
        {
            cg::CaptureGuard const guard(graph);
            auto                  &slice = cg::view(D, cg::ViewAxis::range(1, 4), cg::ViewAxis::full());
            cg::einsum("ik;kj->ij", &slice, A, B);
        }
        auto const &contraction = graph.nodes().back();
        REQUIRE(contraction.kind == cg::OpKind::Einsum);
        CHECK(cg::features_of(graph, contraction) == (cg::NodeFeature::Views | cg::NodeFeature::WritesView));
        CHECK(cg::describe_features(cg::features_of(graph, contraction)) == "views, view write");
    }
    SECTION("control flow") {
        cg::Graph graph("loop");
        auto     &body = graph.add_loop("twice", 2, [](std::size_t) { return false; });
        {
            cg::CaptureGuard const guard(body);
            cg::einsum("ik;kj->ij", &C, A, B);
        }
        CHECK(only_node(graph).covers(cg::NodeFeature::ControlFlow));
    }
    SECTION("a redirected slot") {
        auto      S1 = create_zero_tensor<double>("S1", 3, 3);
        auto      S2 = create_zero_tensor<double>("S2", 3, 3);
        cg::Graph graph("redirect");
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ik;kj->ij", &S1, A, A);
            cg::einsum("ik;kj->ij", &S2, A, A);
            cg::einsum("ik;kj->ij", &C, S2, B);
        }
        graph.erase_nodes({false, true, false});
        graph.redirect_slot(graph.nodes()[1].inputs[0], graph.nodes()[0].outputs[0]);
        CHECK(cg::features_of(graph, graph.nodes()[1]) == cg::NodeFeature::RedirectedSlot);
    }
}

// Defends: the promise a declaration makes is checked, not trusted. A pass that removes or rewrites
// a node carrying a feature it does not understand is named, with the node and the feature, the
// moment it does so, rather than surfacing later as a wrong number.
TEST_CASE("a pass that touches a node it does not understand is caught", "[ComputeGraph][NodeFeatures][Verify]") {
    auto               A = create_random_tensor<double>("A", 3, 3);
    auto               C = create_zero_tensor<double>("C", 3, 3);
    auto               X = create_zero_tensor<double>("X", 3, 3);
    VerifyPasses const verifying;

    SECTION("removing it is reported") {
        cg::Graph graph("careless");
        capture_plain_and_antisymmetrized(graph, C, X, A);
        cg::PassManager manager;
        manager.add(std::make_shared<EinsumRemover>(cg::NodeFeatures{}, /*asks=*/false));
        try {
            (void)manager.run(graph);
            FAIL("a pass that removed a node it does not understand was not reported");
        } catch (std::logic_error const &error) {
            std::string const message = error.what();
            CHECK_THAT(message, Catch::Matchers::ContainsSubstring("pass 'EinsumRemover' changed nodes carrying features"));
            CHECK_THAT(message, Catch::Matchers::ContainsSubstring("removed node"));
            CHECK_THAT(message, Catch::Matchers::ContainsSubstring("permutation operators"));
        }
    }

    SECTION("a pass that asks leaves it alone") {
        cg::Graph graph("careful");
        capture_plain_and_antisymmetrized(graph, C, X, A);
        cg::PassManager manager;
        manager.add(std::make_shared<EinsumRemover>(cg::NodeFeatures{}, /*asks=*/true));
        CHECK(manager.run(graph));
        REQUIRE(graph.nodes().size() == 1);
        CHECK(cg::features_of(graph, graph.nodes()[0]) == cg::NodeFeature::PermutationOperators);
    }

    SECTION("asking records the decline under its code, naming the node and what it lacks") {
        cg::Graph graph("recorded");
        capture_plain_and_antisymmetrized(graph, C, X, A);
        std::string const operator_label = graph.nodes()[1].label;
        auto const        pass           = std::make_shared<EinsumRemover>(cg::NodeFeatures{}, /*asks=*/true);
        cg::PassManager   manager;
        manager.add(pass);
        (void)manager.run(graph);

        std::vector<cg::Decision> declines;
        std::ranges::copy_if(pass->decisions(), std::back_inserter(declines),
                             [](cg::Decision const &d) { return d.code == cg::OptimizerPass::UnknownFeature.code; });
        REQUIRE(declines.size() == 1);
        CHECK(declines[0].kind == cg::DecisionKind::Declined);
        CHECK(declines[0].reason == cg::OptimizerPass::UnknownFeature.text);
        CHECK(declines[0].node == graph.nodes()[0].id);
        CHECK(declines[0].node_label == operator_label);
        CHECK(declines[0].graph == "recorded");
        CHECK_THAT(declines[0].detail, Catch::Matchers::ContainsSubstring("permutation operators"));
    }

    SECTION("a pass that declares the feature may touch it") {
        cg::Graph graph("taught");
        capture_plain_and_antisymmetrized(graph, C, X, A);
        cg::PassManager manager;
        manager.add(std::make_shared<EinsumRemover>(cg::NodeFeatures{cg::NodeFeature::PermutationOperators}, /*asks=*/false));
        CHECK(manager.run(graph));
        CHECK(graph.nodes().empty());
    }

    SECTION("a pass that reads through views leaves a view's writer alone") {
        auto      D = create_random_tensor<double>("D", 3, 3);
        auto      E = create_zero_tensor<double>("E", 4, 3);
        cg::Graph graph("reads views");
        {
            cg::CaptureGuard const guard(graph);
            auto                  &read  = cg::view(D, cg::ViewAxis::full(), cg::ViewAxis::full());
            auto                  &write = cg::view(E, cg::ViewAxis::range(1, 4), cg::ViewAxis::full());
            cg::einsum("ik;kj->ij", &C, read, A);
            cg::einsum("ik;kj->ij", &write, A, A);
        }
        cg::PassManager manager;
        manager.add(std::make_shared<EinsumRemover>(cg::NodeFeatures{cg::NodeFeature::Views}, /*asks=*/true));
        CHECK(manager.run(graph));
        REQUIRE(graph.nodes().back().kind == cg::OpKind::Einsum);
        CHECK(cg::features_of(graph, graph.nodes().back()).covers(cg::NodeFeature::WritesView));
        CHECK(std::ranges::count(graph.nodes(), cg::OpKind::Einsum, &cg::Node::kind) == 1);
    }

    SECTION("a pass that declares nothing is not checked") {
        cg::Graph graph("outside");
        capture_plain_and_antisymmetrized(graph, C, X, A);
        cg::PassManager manager;
        manager.add(std::make_shared<EinsumRemover>(std::nullopt, /*asks=*/false));
        CHECK(manager.run(graph));
        CHECK(graph.nodes().empty());
    }
}
