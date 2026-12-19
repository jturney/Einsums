//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/ComputeGraph.hpp>
#include <Einsums/PackedGemm/Options.hpp>
#include <Einsums/PackedGemm/PackedGemm.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include <Einsums/Testing.hpp>

#ifdef _OPENMP
#    include <omp.h>
#endif

using einsums::testing::reference_permute;

using einsums::testing::reference_einsum;

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// Absolute tolerance for the BLAS-shaped cases: a few order-one terms, so a few ulps of @p T.
template <typename T>
double route_tolerance() {
    return 100.0 * std::numeric_limits<RemoveComplexT<T>>::epsilon();
}

/// Within route_tolerance of @p want, relative to it and absolute near zero, for any element type.
template <typename T>
bool close_to(T got, T want) {
    return std::abs(got - want) <= route_tolerance<T>() * (1.0 + std::abs(want));
}

/// The skinny gate's options and the stream thresholds it reads, at their declared defaults for one
/// scope: a tuned hardware profile may move any of them, and a route pin sized against the defaults
/// would then fail on that machine alone.
class SkinnyGateDefaults {
  public:
    SkinnyGateDefaults() {
        for (size_t o = 0; o < kDefaults.size(); ++o) {
            saved_[o] = config::get(*kDefaults[o].first);
            config::set(*kDefaults[o].first, kDefaults[o].second);
        }
    }
    ~SkinnyGateDefaults() {
        for (size_t o = 0; o < kDefaults.size(); ++o) {
            config::set(*kDefaults[o].first, saved_[o]);
        }
    }
    SkinnyGateDefaults(SkinnyGateDefaults const &)            = delete;
    SkinnyGateDefaults &operator=(SkinnyGateDefaults const &) = delete;

  private:
    static constexpr std::array<std::pair<cl::ConfigOption<std::int64_t> const *, std::int64_t>, 4> kDefaults{
        {{&option::PackedGemmSkinnyMaxN, 32},
         {&option::PackedGemmSkinnyKColsPerThread, 3},
         {&option::PackedGemmStreamMinElems, 4096},
         {&option::PackedGemmStreamElemsPerThread, 65536}}};
    std::array<std::int64_t, 4> saved_{};
};

} // namespace

TEMPLATE_LIST_TEST_CASE("String einsum - arrow notation, direct execute", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto C  = create_zero_tensor<T>("C", 4, 5);

    // Reference via template-based einsum
    auto const C_expected = reference_einsum("ij <- ik ; kj", A, B);

    // String-based direct execution (no capture)
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ij <- ik ; kj", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - numpy notation, direct execute", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto C  = create_zero_tensor<T>("C", 4, 5);

    auto const C_expected = reference_einsum("ij <- ik ; kj", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ik;kj -> ij", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - with prefactors", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4);
    auto B  = create_random_tensor<T>("B", 4, 3);
    auto C  = create_random_tensor<T>("C", 3, 3);

    auto const C_expected = reference_einsum("ij <- ik ; kj", T(2.0), C, T(3.0), A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ij <- ik ; kj", T(2.0), &C, T(3.0), A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - graph capture and execute", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 5, 3);
    auto B  = create_random_tensor<T>("B", 3, 4);
    auto C  = create_zero_tensor<T>("C", 5, 4);

    auto const C_expected = reference_einsum("ij <- ik ; kj", A, B);

    cg::Graph graph("string_einsum_test");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    REQUIRE(graph.num_nodes() == 1);
    graph.execute();

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - chain in graph", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto D  = create_random_tensor<T>("D", 5, 2);
    auto T1 = create_zero_tensor<T>("T1", 4, 5);
    auto E  = create_zero_tensor<T>("E", 4, 2);

    auto const T1_ref = reference_einsum("ij <- ik ; kj", A, B);
    auto const E_ref  = reference_einsum("il <- ij ; jl", T1_ref, D);

    cg::Graph graph("string_chain");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", &T1, A, B);
        cg::einsum("il <- ij ; jl", &E, T1, D);
    }

    REQUIRE(graph.num_nodes() == 2);
    graph.execute();

    einsums::testing::require_tensors_close(E, E_ref);
}

TEMPLATE_LIST_TEST_CASE("String einsum - works with optimization passes", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto C  = create_random_tensor<T>("C", 4, 5);

    auto const C_ref = reference_einsum("ij <- ik ; kj", A, B); // the zero prefactor overwrites C

    cg::Graph graph("string_with_passes");
    {
        cg::CaptureGuard const guard(graph);
        cg::scale(2.0, &C);
        cg::einsum("ij <- ik ; kj", T(0.0), &C, T(1.0), A, B);
    }

    REQUIRE(graph.num_nodes() == 2);

    // ScaleAbsorption should work on string-based einsum nodes
    auto [modified, _pass] = graph.apply<cg::passes::ScaleAbsorption>();
    REQUIRE(modified);
    REQUIRE(graph.num_nodes() == 1);

    graph.execute();

    einsums::testing::require_tensors_close(C, C_ref);
}

TEMPLATE_LIST_TEST_CASE("String einsum - pipeline with loop", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T  = TestType;
    auto A   = create_random_tensor<T>("A", 3, 3);
    auto B   = create_random_tensor<T>("B", 3, 3);
    auto acc = create_zero_tensor<T>("acc", 3, 3);

    auto C = create_zero_tensor<T>("C", 3, 3);

    cg::Pipeline pipeline("string_pipeline");

    {
        auto                  &setup = pipeline.add_stage("setup");
        cg::CaptureGuard const guard(setup);
        cg::einsum("ij <- ik ; kj", &C, A, B);
    }

    size_t count = 0;
    {
        auto                  &loop_body = pipeline.add_loop("accumulate", 3, [&](size_t iter) {
            count = iter + 1;
            return iter < 2;
        });
        cg::CaptureGuard const guard(loop_body);
        cg::axpy(1.0, C, &acc);
    }

    pipeline.execute();

    REQUIRE(count == 3);

    // acc = C + C + C, with C = A * B: three additions, each rounded.
    einsums::testing::require_tensors_close(acc, einsums::testing::reference_accumulated(reference_einsum("ij <- ik ; kj", A, B), 3));
}

TEMPLATE_LIST_TEST_CASE("String einsum - transposed A", "[ComputeGraph][StringEinsum]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto C  = create_zero_tensor<T>("C", 4, 5);

    // C[i,j] = A[k,i] * B[k,j]  (A is transposed)
    auto const C_expected = reference_einsum("ij <- ki ; kj", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ij <- ki ; kj", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Non-GEMM dispatch patterns
// ═══════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("String einsum - GEMV (matrix-vector)", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto x  = create_random_tensor<T>("x", 3);
    auto y  = create_zero_tensor<T>("y", 4);

    auto const y_expected = reference_einsum("i <- ik ; k", A, x);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i <- ik ; k", &y, A, x);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "gemv_mat_vec_runtime");

    einsums::testing::require_tensors_close(y, y_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - GEMV transposed", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4);
    auto x  = create_random_tensor<T>("x", 3);
    auto y  = create_zero_tensor<T>("y", 4);

    auto const y_expected = reference_einsum("i <- ki ; k", A, x);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i <- ki ; k", &y, A, x);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "gemv_mat_vec_runtime");

    einsums::testing::require_tensors_close(y, y_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - GEMV vector * matrix", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto x  = create_random_tensor<T>("x", 3);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto y  = create_zero_tensor<T>("y", 5);

    auto const y_expected = reference_einsum("j <- k ; kj", x, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("j <- k ; kj", &y, x, B);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "gemv_vec_mat_runtime");

    einsums::testing::require_tensors_close(y, y_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - GER (outer product)", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto x  = create_random_tensor<T>("x", 4);
    auto y  = create_random_tensor<T>("y", 5);
    auto C  = create_zero_tensor<T>("C", 4, 5);

    auto const C_expected = reference_einsum("ij <- i ; j", x, y);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture, einsums-no-link-index)
    cg::einsum("ij <- i ; j", &C, x, y);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "ger_runtime");

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - DOT product", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto x  = create_random_tensor<T>("x", 10);
    auto y  = create_random_tensor<T>("y", 10);

    T const expected = linear_algebra::dot(x, y);

    auto result = create_zero_tensor<T>("result", 1);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum(" <- i ; i", &result, x, y);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "dot_runtime");

    REQUIRE(std::abs(result(0) - expected) < route_tolerance<T>());

    // A conjugated operand keeps the scalar-output route, the one BLAS shape
    // with a conjugating form: true_dot on a complex type, and the plain dot on
    // a real one, where conjugation is the identity.
    T conj_expected{0};
    for (size_t n = 0; n < 10; n++) {
        if constexpr (IsComplexV<T>) {
            conj_expected += std::conj(x(n)) * y(n);
        } else {
            conj_expected += x(n) * y(n);
        }
    }
    auto conj_result = create_zero_tensor<T>("conj_result", 1);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum(" <- conj(i) ; i", &conj_result, x, y);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == (IsComplexV<T> ? "true_dot_runtime" : "dot_runtime"));
    REQUIRE(std::abs(conj_result(0) - conj_expected) < route_tolerance<T>());
}

TEMPLATE_LIST_TEST_CASE("String einsum - direct product (element-wise)", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T               = TestType;
    auto       A          = create_random_tensor<T>("A", 3, 4);
    auto       B          = create_random_tensor<T>("B", 3, 4);
    auto       C          = create_zero_tensor<T>("C", 3, 4);
    auto const C_expected = reference_einsum("ij <- ij ; ij", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ij <- ij ; ij", &C, A, B);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "direct_product_runtime");

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - GEMV in graph capture", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto x  = create_random_tensor<T>("x", 3);
    auto y  = create_zero_tensor<T>("y", 4);

    auto const y_expected = reference_einsum("i <- ik ; k", A, x);

    cg::Graph graph("gemv_graph");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("i <- ik ; k", &y, A, x);
    }

    graph.execute();

    einsums::testing::require_tensors_close(y, y_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - GER in graph capture", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto x  = create_random_tensor<T>("x", 3);
    auto y  = create_random_tensor<T>("y", 4);
    auto C  = create_zero_tensor<T>("C", 3, 4);

    auto const C_expected = reference_einsum("ij <- i ; j", x, y);

    cg::Graph graph("ger_graph");
    {
        cg::CaptureGuard const guard(graph);
        // NOLINTNEXTLINE(einsums-no-link-index)
        cg::einsum("ij <- i ; j", &C, x, y);
    }

    graph.execute();

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - multi-char indices with GEMM", "[ComputeGraph][StringEinsum][Phase2]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto B  = create_random_tensor<T>("B", 3, 5);
    auto C  = create_zero_tensor<T>("C", 4, 5);

    auto const C_expected = reference_einsum("ij <- ik ; kj", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("mu,nu <- mu,rho ; rho,nu", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

// ═══════════════════════════════════════════════════════════════════════════
// Higher-rank contractions (rank 3+)
// ═══════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("String einsum - rank-3 contraction to rank-2", "[ComputeGraph][StringEinsum][HighRank]", testing::AllScalarTypes) {
    using T = TestType;
    // C[i,l] = A[i,j,k] * B[j,k,l]  (contract over j,k)
    auto A = create_random_tensor<T>("A", 3, 4, 5);
    auto B = create_random_tensor<T>("B", 4, 5, 2);
    auto C = create_zero_tensor<T>("C", 3, 2);

    auto const C_expected = reference_einsum("il <- ijk ; jkl", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("il <- ijk ; jkl", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - rank-3 contraction to rank-1", "[ComputeGraph][StringEinsum][HighRank]", testing::AllScalarTypes) {
    using T = TestType;
    // C[i] = A[i,j,k] * B[j,i,k]  (contract over j,k)
    auto A = create_random_tensor<T>("A", 3, 4, 5);
    auto B = create_random_tensor<T>("B", 4, 3, 5);
    auto C = create_zero_tensor<T>("C", 3);

    auto const C_expected = reference_einsum("i <- ijk ; jik", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i <- ijk ; jik", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - rank-3 × rank-2 contraction", "[ComputeGraph][StringEinsum][HighRank]", testing::AllScalarTypes) {
    using T = TestType;
    // C[i,j] = A[i,j,k] * B[k,j]  (contract over k)
    // Note: j appears in A, B, and C, it's a target index, not a link
    auto A = create_random_tensor<T>("A", 3, 4, 5);
    auto B = create_random_tensor<T>("B", 5, 4);
    auto C = create_zero_tensor<T>("C", 3, 4);

    auto const C_expected = reference_einsum("ij <- ijk ; kj", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ij <- ijk ; kj", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - rank-3 × rank-3 to rank-2 in graph", "[ComputeGraph][StringEinsum][HighRank]",
                        testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4, 5);
    auto B  = create_random_tensor<T>("B", 4, 5, 2);
    auto C  = create_zero_tensor<T>("C", 3, 2);

    auto const C_expected = reference_einsum("il <- ijk ; jkl", A, B);

    cg::Graph graph("rank3_graph");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("il <- ijk ; jkl", &C, A, B);
    }

    graph.execute();

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - rank-4 contraction", "[ComputeGraph][StringEinsum][HighRank]", testing::AllScalarTypes) {
    using T = TestType;
    // C[i,j,k,l] = A[i,j,p] * B[k,l,p]  (contract over p)
    auto A = create_random_tensor<T>("A", 2, 3, 4);
    auto B = create_random_tensor<T>("B", 2, 3, 4);
    auto C = create_zero_tensor<T>("C", 2, 3, 2, 3);

    auto const C_expected = reference_einsum("ijkl <- ijp ; klp", A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ijkl <- ijp ; klp", &C, A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String einsum - higher-rank with prefactors", "[ComputeGraph][StringEinsum][HighRank]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4, 5);
    auto B  = create_random_tensor<T>("B", 4, 5, 2);
    auto C  = create_random_tensor<T>("C", 3, 2);

    auto const C_expected = reference_einsum("il <- ijk ; jkl", T(2.0), C, T(3.0), A, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("il <- ijk ; jkl", T(2.0), &C, T(3.0), A, B);

    einsums::testing::require_tensors_close(C, C_expected);
}

// ═════════════════════════════════════════════════════════════════════════════
// String-based permute tests
// ═════════════════════════════════════════════════════════════════════════════

TEMPLATE_LIST_TEST_CASE("String permute - matrix transpose, direct execute", "[ComputeGraph][StringPermute]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto C  = create_zero_tensor<T>("C", 3, 4);

    auto const C_expected = reference_permute("ji <- ij", A);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::permute("ji <- ij", &C, A);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String permute - with prefactors", "[ComputeGraph][StringPermute]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto C  = create_random_tensor<T>("C", 3, 4);

    auto const C_expected = reference_permute("ji <- ij", T(2.0), C, T(3.0), A);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::permute("ji <- ij", T(2.0), &C, T(3.0), A);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String permute - rank-3 transpose", "[ComputeGraph][StringPermute]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4, 5);
    auto C  = create_zero_tensor<T>("C", 5, 3, 4);

    auto const C_expected = reference_permute("kij <- ijk", A);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::permute("kij <- ijk", &C, A);

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String permute - graph capture and execute", "[ComputeGraph][StringPermute]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 4, 3);
    auto C  = create_zero_tensor<T>("C", 3, 4);

    auto const C_expected = reference_permute("ji <- ij", A);

    cg::Graph graph("string_permute_test");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ji <- ij", &C, A);
    }

    REQUIRE(graph.num_nodes() == 1);
    graph.execute();

    einsums::testing::require_tensors_close(C, C_expected);
}

TEMPLATE_LIST_TEST_CASE("String permute - identity (no reorder)", "[ComputeGraph][StringPermute]", testing::AllScalarTypes) {
    using T = TestType;
    auto A  = create_random_tensor<T>("A", 3, 4);
    auto C  = create_zero_tensor<T>("C", 3, 4);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture, einsums-redundant-permute)
    cg::permute("ij <- ij", &C, A);

    for (size_t ii = 0; ii < 3; ii++)
        for (size_t jj = 0; jj < 4; jj++)
            REQUIRE(close_to<T>(C(ii, jj), A(ii, jj)));
}

namespace {
// Convention here is REQUIRE_THROWS_AS; for these diagnostics the message IS
// the feature, so capture it and assert on its content directly.
template <typename Fn>
std::string message_of(Fn &&fn) {
    try {
        fn();
    } catch (std::invalid_argument const &e) {
        return e.what();
    }
    FAIL("expected std::invalid_argument, but nothing was thrown");
    return {};
}
} // namespace

TEST_CASE("String einsum - rejects disagreeing link dimension at capture", "[ComputeGraph][StringEinsum][Validation]") {
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 5, 6); // k is 3 in A but 5 in B
    auto C = create_zero_tensor<double>("C", 4, 6);

    cg::Graph graph("bad-link-dim");
    {
        cg::CaptureGuard guard(graph);
        auto             msg = message_of([&] { cg::einsum("ij <- ik ; kj", &C, A, B); });
        REQUIRE(msg.find("'k'") != std::string::npos);
        REQUIRE(msg.find('3') != std::string::npos);
        REQUIRE(msg.find('5') != std::string::npos);
    }
    // Nothing was recorded: the bad op must not survive into the graph.
    REQUIRE(graph.nodes().empty());
}

TEST_CASE("String einsum - rejects disagreeing output dimension eagerly", "[ComputeGraph][StringEinsum][Validation]") {
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 6);
    auto C = create_zero_tensor<double>("C", 4, 7); // j is 6 in B but 7 in C

    // The same validation guards the eager (no capture) path.
    auto msg = message_of([&] {
        // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
        cg::einsum("ij <- ik ; kj", &C, A, B);
    });
    REQUIRE(msg.find("'j'") != std::string::npos);
}

TEST_CASE("String einsum - repeated index within one operand must agree", "[ComputeGraph][StringEinsum][Validation]") {
    auto A = create_random_tensor<double>("A", 4, 5); // "kk" demands a square operand
    auto B = create_random_tensor<double>("B", 3);
    auto C = create_zero_tensor<double>("C", 3);

    auto msg = message_of([&] {
        // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
        cg::einsum("i <- kk ; i", &C, A, B);
    });
    REQUIRE(msg.find("'k'") != std::string::npos);
}

// ─── Permutation operators ──────────────────────────────────────────────────

// The oracle throughout this section is the hand-written expansion: the same
// contraction run once per term into a scratch tensor and accumulated with the
// term's sign. That is exactly how examples/toy/ccsd_t_spinorbital_toy.py spells
// these today, so a disagreement means the operator computes something other
// than what the working CCSD(T) code computes.

TEMPLATE_LIST_TEST_CASE("String einsum - P(ij) matches the hand-expanded pair", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    size_t const no = 3, nv = 4;
    auto         t2 = create_random_tensor<T>("t2", no, no, nv, nv);
    auto         F  = create_random_tensor<T>("F", no, no);

    // C(i,j,a,b) = P(i/j) sum_m t2(i,m,a,b) F(m,j)
    auto C = create_zero_tensor<T>("C", no, no, nv, nv);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- P(i/j) i,m,a,b ; m,j", T(0.0), &C, T(1.0), t2, F);

    auto base = create_zero_tensor<T>("base", no, no, nv, nv);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- i,m,a,b ; m,j", T(0.0), &base, T(1.0), t2, F);

    for (size_t ii = 0; ii < no; ii++) {
        for (size_t jj = 0; jj < no; jj++) {
            for (size_t aa = 0; aa < nv; aa++) {
                for (size_t bb = 0; bb < nv; bb++) {
                    T const want = base(ii, jj, aa, bb) - base(jj, ii, aa, bb);
                    REQUIRE(close_to<T>(C(ii, jj, aa, bb), want));
                }
            }
        }
    }
}

TEMPLATE_LIST_TEST_CASE("String einsum - P(ij)P(ab) is the CCSD ring term", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    size_t const no = 3, nv = 4;
    auto         t2 = create_random_tensor<T>("t2", no, no, nv, nv);
    auto         W  = create_random_tensor<T>("W", no, nv, nv, no);

    // The slide: P(ij)P(ab) sum_{me} t2(i,m,a,e) W(m,b,e,j)
    auto C = create_zero_tensor<T>("C", no, no, nv, nv);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- P(ij) P(ab) i,m,a,e ; m,b,e,j", T(0.0), &C, T(1.0), t2, W);

    auto base = create_zero_tensor<T>("base", no, no, nv, nv);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- i,m,a,e ; m,b,e,j", T(0.0), &base, T(1.0), t2, W);

    for (size_t ii = 0; ii < no; ii++) {
        for (size_t jj = 0; jj < no; jj++) {
            for (size_t aa = 0; aa < nv; aa++) {
                for (size_t bb = 0; bb < nv; bb++) {
                    T const want = base(ii, jj, aa, bb) - base(jj, ii, aa, bb) - base(ii, jj, bb, aa) + base(jj, ii, bb, aa);
                    REQUIRE(close_to<T>(C(ii, jj, aa, bb), want));
                }
            }
        }
    }
}

TEMPLATE_LIST_TEST_CASE("String einsum - prefactors apply once, not once per term", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    size_t const no = 3, nv = 4;
    auto         t2 = create_random_tensor<T>("t2", no, no, nv, nv);
    auto         F  = create_random_tensor<T>("F", no, no);
    auto         C0 = create_random_tensor<T>("C0", no, no, nv, nv);

    T const c_pf = 0.5, ab_pf = -1.5;

    auto C = create_zero_tensor<T>("C", no, no, nv, nv);
    C      = C0;
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- P(i/j) i,m,a,b ; m,j", c_pf, &C, ab_pf, t2, F);

    auto base = create_zero_tensor<T>("base", no, no, nv, nv);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- i,m,a,b ; m,j", T(0.0), &base, T(1.0), t2, F);

    for (size_t ii = 0; ii < no; ii++) {
        for (size_t jj = 0; jj < no; jj++) {
            for (size_t aa = 0; aa < nv; aa++) {
                for (size_t bb = 0; bb < nv; bb++) {
                    // c_pf ONCE on the old C; ab_pf ONCE on the antisymmetrized sum.
                    T const want = c_pf * C0(ii, jj, aa, bb) + ab_pf * (base(ii, jj, aa, bb) - base(jj, ii, aa, bb));
                    REQUIRE(close_to<T>(C(ii, jj, aa, bb), want));
                }
            }
        }
    }
}

TEMPLATE_LIST_TEST_CASE("String einsum - the base contraction keeps its fast path", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    size_t const no = 3, nv = 4;
    auto         t2 = create_random_tensor<T>("t2", no, no, nv, nv);
    auto         F  = create_random_tensor<T>("F", no, no);
    auto         C  = create_zero_tensor<T>("C", no, no, nv, nv);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- i,m,a,b ; m,j", T{0}, &C, T{1}, t2, F);
    std::string const bare = cg::dispatch::last_dispatch_route();

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- P(i/j) i,m,a,b ; m,j", T{0}, &C, T{1}, t2, F);
    std::string const wrapped = cg::dispatch::last_dispatch_route();

    // The route names the operator AND the kernel underneath it, so this asserts
    // both that the operator fired and that wrapping it did not push the
    // contraction off whatever fast path it had.
    INFO("bare route: " << bare << ", wrapped route: " << wrapped);
    REQUIRE(wrapped == "antisymmetrized:" + bare);
    // Without this the test would still pass if BOTH spellings fell back to the
    // generic loop, which is the regression it exists to catch.
    REQUIRE(bare != "generic_loop");
    REQUIRE(bare != "generic_loop_repeated_indices");
}

TEMPLATE_LIST_TEST_CASE("String einsum - a zero-extent operand still scales C exactly once", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    size_t const no = 3, nv = 4;
    auto         t2 = create_random_tensor<T>("t2", no, no, nv, 0); // zero-extent link
    auto         W  = create_random_tensor<T>("W", no, nv, 0, no);
    auto         C0 = create_random_tensor<T>("C0", no, no, nv, nv);

    auto C = create_zero_tensor<T>("C", no, no, nv, nv);
    C      = C0;
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- P(ij) P(ab) i,m,a,e ; m,b,e,j", T(0.5), &C, T(1.0), t2, W);

    // Four terms, but c_pf applies once: C = T(0.5) * C0, not 0.5^4 * C0.
    for (size_t ii = 0; ii < no; ii++) {
        for (size_t jj = 0; jj < no; jj++) {
            for (size_t aa = 0; aa < nv; aa++) {
                for (size_t bb = 0; bb < nv; bb++) {
                    REQUIRE(close_to<T>(C(ii, jj, aa, bb), T(0.5) * C0(ii, jj, aa, bb)));
                }
            }
        }
    }
}

TEST_CASE("String einsum - unequal extents under an operator are rejected", "[ComputeGraph][StringEinsum][Permutation]") {
    auto A = create_random_tensor<double>("A", 3, 5);
    auto B = create_random_tensor<double>("B", 5, 4);
    auto C = create_zero_tensor<double>("C", 3, 4);

    // i spans 3, j spans 4: P(i/j) cannot swap them.
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    REQUIRE_THROWS_AS(cg::einsum("i,j <- P(i/j) i,k ; k,j", 0.0, &C, 1.0, A, B), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("String permute - P(i/jk)P(a/bc) matches the toy antisymmetrizer", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T        = TestType;
    size_t const n = 3;
    auto         X = create_random_tensor<T>("X", n, n, n, n, n, n);

    auto C = create_zero_tensor<T>("C", n, n, n, n, n, n);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::permute("i,j,k,a,b,c <- P(i/jk) P(a/bc) i,j,k,a,b,c", T(0.0), &C, T(1.0), X);

    // examples/toy/ccsd_t_spinorbital_toy.py:134, verbatim: the nine index
    // permutations of P(i/jk)P(a/bc) with their signs.
    auto ref = create_zero_tensor<T>("ref", n, n, n, n, n, n);
    struct Term {
        int    p[6];
        double sign;
    };
    // Each row maps the OUTPUT slot to the source slot of X.
    std::array<Term, 9> const terms{{{{0, 1, 2, 3, 4, 5}, +1.0},
                                     {{1, 0, 2, 3, 4, 5}, -1.0},
                                     {{2, 1, 0, 3, 4, 5}, -1.0},
                                     {{0, 1, 2, 4, 3, 5}, -1.0},
                                     {{0, 1, 2, 5, 4, 3}, -1.0},
                                     {{1, 0, 2, 4, 3, 5}, +1.0},
                                     {{1, 0, 2, 5, 4, 3}, +1.0},
                                     {{2, 1, 0, 4, 3, 5}, +1.0},
                                     {{2, 1, 0, 5, 4, 3}, +1.0}}};

    std::array<size_t, 6> idx{};
    for (idx[0] = 0; idx[0] < n; idx[0]++)
        for (idx[1] = 0; idx[1] < n; idx[1]++)
            for (idx[2] = 0; idx[2] < n; idx[2]++)
                for (idx[3] = 0; idx[3] < n; idx[3]++)
                    for (idx[4] = 0; idx[4] < n; idx[4]++)
                        for (idx[5] = 0; idx[5] < n; idx[5]++) {
                            T acc{};
                            for (auto const &t : terms) {
                                acc += T(t.sign) * X(idx[t.p[0]], idx[t.p[1]], idx[t.p[2]], idx[t.p[3]], idx[t.p[4]], idx[t.p[5]]);
                            }
                            ref(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]) = acc;
                        }

    einsums::testing::require_tensors_close(C, ref, {.rtol = route_tolerance<T>(), .atol = route_tolerance<T>()});
}

TEMPLATE_LIST_TEST_CASE("String einsum - an operator survives capture and replay", "[ComputeGraph][StringEinsum][Permutation]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    size_t const no = 3, nv = 4;
    auto         t2 = create_random_tensor<T>("t2", no, no, nv, nv);
    auto         F  = create_random_tensor<T>("F", no, no);

    auto eager = create_zero_tensor<T>("eager", no, no, nv, nv);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j,a,b <- P(i/j) i,m,a,b ; m,j", T(0.0), &eager, T(1.0), t2, F);

    auto      replayed = create_zero_tensor<T>("replayed", no, no, nv, nv);
    cg::Graph graph("perm-op");
    {
        cg::CaptureGuard const capture(graph);
        cg::einsum("i,j,a,b <- P(i/j) i,m,a,b ; m,j", T(0.0), &replayed, T(1.0), t2, F);
    }
    graph.execute();

    for (size_t ii = 0; ii < no; ii++) {
        for (size_t jj = 0; jj < no; jj++) {
            for (size_t aa = 0; aa < nv; aa++) {
                for (size_t bb = 0; bb < nv; bb++) {
                    REQUIRE(close_to<T>(replayed(ii, jj, aa, bb), eager(ii, jj, aa, bb)));
                }
            }
        }
    }
}

// The exchange contraction's operand alternates output and summed axes, so no matrix view of it
// exists. Eager string einsum used to take it through PackedGemm's packing path, which copied the
// whole operand on every call (76 ms at n = 100 against 13 ms for one storage-order read); it now
// streams. Pinned on the eager path because no pass can rescue an eager call.
TEMPLATE_TEST_CASE("String einsum - eager exchange contraction streams", "[ComputeGraph][StringEinsum]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T          = TestType;
    size_t const n   = 16;
    auto         TEI = create_random_tensor<T>("TEI", n, n, n, n);
    auto         D   = create_random_tensor<T>("D", n, n);
    auto         K   = create_zero_tensor<T>("K", n, n);

    auto const K_r = reference_einsum("ij <- ikjl ; kl", T{-1}, TEI, D);

    packed_gemm::last_contraction_route() = "none";
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("i,j <- i,k,j,l ; k,l", T{0}, &K, T{-1}, TEI, D);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "packed_gemm");
    CHECK(std::string{packed_gemm::last_contraction_route()} == "stream");

    using R = RemoveComplexT<T>;
    einsums::testing::require_tensors_close(K, K_r);
}

// A GEMM with a few columns skips the vendor GEMM routes (the rank-2 one and the merged-axes one)
// for PackedGemm's skinny kernel, which read the F12 quarter transform 2.5 times faster than
// Accelerate's dgemm on the M4, wherever the vendor cannot be given threads. Elsewhere the vendor
// keeps it. The gate's options are held at their defaults: a tuned hardware profile may move them.
TEMPLATE_TEST_CASE("String einsum - eager few-column GEMM takes the skinny kernel where the vendor cannot thread",
                   "[ComputeGraph][StringEinsum]", float, double, std::complex<float>, std::complex<double>) {
    using T = TestType;
    SkinnyGateDefaults const gate;
#ifdef _OPENMP
    bool const ungoverned = omp_get_max_threads() > 1 && !blas::threads_with_openmp() && !blas::has_per_thread_control();
#else
    bool const ungoverned = false;
#endif
    T const c_pf  = testing::prefactor<T>(0.5, 0.1);
    T const ab_pf = testing::prefactor<T>(-1.25, 0.3);

    SECTION("merged axes: a quarter transform") {
        auto       A                          = create_random_tensor<T>("A", 20, 20, 20, 20);
        auto       B                          = create_random_tensor<T>("B", 20, 4);
        auto       C                          = create_random_tensor<T>("C", 20, 20, 20, 4);
        auto const ref                        = reference_einsum("ijka <- ijkl ; la", c_pf, C, ab_pf, A, B);
        packed_gemm::last_contraction_route() = "none";
        // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
        cg::einsum("i,j,k,a <- i,j,k,l ; l,a", c_pf, &C, ab_pf, A, B);
        CHECK(std::string{cg::dispatch::last_dispatch_route()} == (ungoverned ? "packed_gemm" : "gemm_fused_runtime"));
        CHECK((std::string{packed_gemm::last_contraction_route()} == "skinny_gemm") == ungoverned);
        einsums::testing::require_tensors_close(C, ref);
    }
    SECTION("rank two, with A as the small operand") {
        auto       A                          = create_random_tensor<T>("A", 4, 20);
        auto       B                          = create_random_tensor<T>("B", 20, 8000);
        auto       C                          = create_random_tensor<T>("C", 4, 8000);
        auto const ref                        = reference_einsum("ij <- ik ; kj", c_pf, C, ab_pf, A, B);
        packed_gemm::last_contraction_route() = "none";
        // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
        cg::einsum("i,j <- i,k ; k,j", c_pf, &C, ab_pf, A, B);
        CHECK(std::string{cg::dispatch::last_dispatch_route()} == (ungoverned ? "packed_gemm" : "gemm_direct_runtime"));
        CHECK((std::string{packed_gemm::last_contraction_route()} == "skinny_gemm") == ungoverned);
        einsums::testing::require_tensors_close(C, ref);
    }
}

// A batch dot (every index of C a batch index of both operands, the rest summed) streams rather than
// packing one 1 x 1 GEMM per batch element, which ran the F12 pair diagonals at a tenth of memory
// bandwidth. The scalar output with the operands in different letter orders is the same shape with
// no batch index.
TEMPLATE_TEST_CASE("String einsum - eager batch dot streams", "[ComputeGraph][StringEinsum]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T        = TestType;
    size_t const n = 5, m = 16;
    auto         A     = create_random_tensor<T>("A", n, n, m, m);
    auto         B     = create_random_tensor<T>("B", n, n, m, m);
    T const      c_pf  = testing::prefactor<T>(0.5, 0.1);
    T const      ab_pf = testing::prefactor<T>(-1.25, 0.3);

    for (auto const &[spec, ref_spec] :
         {std::pair{"k,l <- k,l,p,q ; k,l,p,q", "kl <- klpq ; klpq"}, std::pair{"k,l <- k,l,p,q ; l,k,p,q", "kl <- klpq ; lkpq"}}) {
        INFO(spec);
        auto       C                          = create_random_tensor<T>("C", n, n);
        auto const C_r                        = reference_einsum(ref_spec, c_pf, C, ab_pf, A, B);
        packed_gemm::last_contraction_route() = "none";
        // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
        cg::einsum(std::string_view{spec}, c_pf, &C, ab_pf, A, B);
        CHECK(std::string{cg::dispatch::last_dispatch_route()} == "packed_gemm");
        CHECK(std::string{packed_gemm::last_contraction_route()} == "stream");
        einsums::testing::require_tensors_close(C, C_r);
    }

    auto       S                          = create_random_tensor<T>("S", 80, 80);
    auto       St                         = create_random_tensor<T>("St", 80, 80);
    auto       s                          = create_random_tensor<T>("s", 1);
    auto const s_r                        = reference_einsum(" <- jk ; kj", c_pf, s, ab_pf, S, St);
    packed_gemm::last_contraction_route() = "none";
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum(" <- j,k ; k,j", c_pf, &s, ab_pf, S, St);
    CHECK(std::string{packed_gemm::last_contraction_route()} == "stream");
    einsums::testing::require_tensors_close(s, s_r);
}

namespace {

/// Run @p spec eagerly, captured, and captured after the default pipeline, against
/// reference_einsum each time. The eager route must start with @p prefix and must not end on the
/// generic loop; the plain captured replay must take the same route, since eager and replay share
/// the dispatcher.
template <typename T, typename AType, typename BType, typename CType>
void check_rewritten_route(std::string const &spec, std::string const &prefix, AType const &A, BType const &B, CType const &C0) {
    T const c_pf  = testing::prefactor<T>(0.5, 0.1);
    T const ab_pf = testing::prefactor<T>(-1.25, 0.3);

    cg::EinsumFormatString const format{std::string_view{spec}};
    auto const                   expected = reference_einsum(spec, c_pf, C0, ab_pf, A, B);

    auto const same = [&](auto const &C) { einsums::testing::require_tensors_close(C, expected); };

    INFO("spec " << spec);
    auto eager = C0;
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum(format, c_pf, &eager, ab_pf, A, B);
    std::string const route = cg::dispatch::last_dispatch_route();
    INFO("eager route " << route);
    same(eager);
    REQUIRE(route.starts_with(prefix));
    REQUIRE(route.find("generic_loop") == std::string::npos);

    auto      captured = C0;
    cg::Graph plain("rewritten_plain");
    {
        cg::CaptureGuard const guard(plain);
        cg::einsum(format, c_pf, &captured, ab_pf, A, B);
    }
    plain.execute();
    same(captured);
    REQUIRE(std::string{cg::dispatch::last_dispatch_route()} == route);

    auto      optimized = C0;
    cg::Graph graph("rewritten_optimized");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum(format, c_pf, &optimized, ab_pf, A, B);
    }
    cg::PassManager pm;
    pm.populate_default();
    pm.set_optimizer_budget(0);
    pm.run(graph);
    graph.execute();
    same(optimized);
}

} // namespace

// A repeated letter ('iik') is a diagonal walk, and every fast path assumes each letter once per
// operand, so these specs all went to the scalar loop: "ij <- iik ; kj" ran 100-200x slower than the
// GEMM it is. The dispatcher now folds each repeated letter into one strided axis and dispatches the
// folded contraction, naming the route "diagonal:<kernel>". Eager calls and graph replay share the
// dispatcher, so every case runs eagerly, captured, and captured after the default pipeline.
TEMPLATE_LIST_TEST_CASE("String einsum - a repeated letter folds into a strided view and keeps the fast paths",
                        "[ComputeGraph][StringEinsum][Diagonal]", testing::AllScalarTypes) {
    using T        = TestType;
    size_t const n = 5, k = 6, m = 4;

    SECTION("a diagonal of A feeding a GEMM") {
        check_rewritten_route<T>("ij <- iik ; kj", "diagonal:", create_random_tensor<T>("A", n, n, k), create_random_tensor<T>("B", k, m),
                                 create_random_tensor<T>("C", n, m));
    }
    SECTION("a diagonal of B feeding a GEMM") {
        check_rewritten_route<T>("ij <- ik ; kkj", "diagonal:", create_random_tensor<T>("A", n, k), create_random_tensor<T>("B", k, k, m),
                                 create_random_tensor<T>("C", n, m));
    }
    SECTION("a diagonal on both sides of an outer product") {
        check_rewritten_route<T>("ij <- ii ; jj", "diagonal:", create_random_tensor<T>("A", n, n), create_random_tensor<T>("B", m, m),
                                 create_random_tensor<T>("C", n, m));
    }
    SECTION("a diagonal of A feeding a GEMV") {
        check_rewritten_route<T>("i <- iik ; k", "diagonal:", create_random_tensor<T>("A", n, n, k), create_random_tensor<T>("B", k),
                                 create_random_tensor<T>("C", n));
    }
    SECTION("a repeated letter in C: the GEMM writes a diagonal, c_pf still scales all of C") {
        check_rewritten_route<T>("iij <- ik ; kj", "diagonal:", create_random_tensor<T>("A", n, k), create_random_tensor<T>("B", k, m),
                                 create_random_tensor<T>("C", n, n, m));
    }
    SECTION("a diagonal that leaves a lone letter: folded, then reduced") {
        check_rewritten_route<T>("j <- iik ; kj", "diagonal:lone_reduced:", create_random_tensor<T>("A", n, n, k),
                                 create_random_tensor<T>("B", k, m), create_random_tensor<T>("C", m));
    }
}

// A letter in one input alone and absent from C is summed over that input. The loop multiplied every
// such term by every element of the other operand: "ij <- ikm ; j" did n^4 work for an n^3 answer and
// took 1.4 s at n = 160. The operand is now summed over its lone letters first and the smaller
// contraction dispatched, naming the route "lone_reduced:<kernel>".
TEMPLATE_LIST_TEST_CASE("String einsum - a lone summed letter is summed first and keeps the fast paths",
                        "[ComputeGraph][StringEinsum][LoneSummed]", testing::AllScalarTypes) {
    using T        = TestType;
    size_t const n = 5, k = 6, m = 4;

    SECTION("summed out of A, leaving an outer product") {
        check_rewritten_route<T>("ij <- ikm ; j", "lone_reduced:", create_random_tensor<T>("A", n, k, m), create_random_tensor<T>("B", m),
                                 create_random_tensor<T>("C", n, m));
    }
    SECTION("summed out of B beside a shared link, leaving a GEMM") {
        check_rewritten_route<T>("jk <- jl ; plk", "lone_reduced:", create_random_tensor<T>("A", n, k),
                                 create_random_tensor<T>("B", m, k, n), create_random_tensor<T>("C", n, n));
    }
    SECTION("summed out of both operands") {
        check_rewritten_route<T>("ij <- ip ; qj", "lone_reduced:", create_random_tensor<T>("A", n, k), create_random_tensor<T>("B", m, n),
                                 create_random_tensor<T>("C", n, n));
    }
    SECTION("summed out of a strided view") {
        auto A = create_random_tensor<T>("A", n + 2, k, m);
        check_rewritten_route<T>("ij <- ikm ; j", "lone_reduced:", A(Range{1, n + 1}, All, All), create_random_tensor<T>("B", m),
                                 create_random_tensor<T>("C", n, m));
    }
}

// Folding a repeated output letter scales all of C before the folded call, so an input sharing C's
// storage would be read after that scaling. That case stays on the loop, which copies such an input
// first; this pins that the fold declines it and the result is still right.
TEMPLATE_LIST_TEST_CASE("String einsum - a repeated output letter over an aliased input stays on the loop",
                        "[ComputeGraph][StringEinsum][Diagonal]", testing::AllScalarTypes) {
    using T            = TestType;
    size_t const n     = 5;
    T const      c_pf  = testing::prefactor<T>(0.5, 0.1);
    T const      ab_pf = testing::prefactor<T>(-1.25, 0.3);

    auto C = create_random_tensor<T>("C", n, n);
    auto B = create_random_tensor<T>("B", n);

    // "ii <- ii ; i" with C as A: the aliased operand's index list is C's own, which is the one
    // in-place shape the dispatcher permits.
    auto       A_copy   = C;
    auto const expected = reference_einsum("ii <- ii ; i", c_pf, C, ab_pf, A_copy, B);

    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ii <- ii ; i", c_pf, &C, ab_pf, C, B);
    REQUIRE(std::string{cg::dispatch::last_dispatch_route()} == "generic_loop_repeated_indices");
    einsums::testing::require_tensors_close(C, expected);
}

// ── One GEMM over merged axes ─────────────────────────────────────────────────

namespace {

template <typename T>
RuntimeTensor<T> filled_runtime(std::string const &name, std::vector<size_t> const &dims, double seed) {
    RuntimeTensor<T> t(name, dims);
    for (size_t i = 0; i < t.size(); ++i) {
        double const x = std::sin(seed + 0.37 * static_cast<double>(i));
        if constexpr (IsComplexV<T>) {
            t.data()[i] = T(static_cast<RemoveComplexT<T>>(x), static_cast<RemoveComplexT<T>>(0.5 * x));
        } else {
            t.data()[i] = static_cast<T>(x);
        }
    }
    return t;
}

/// The contraction through cg::einsum against the reference, with prefactors that exercise both
/// the accumulation and the scaling, and the route it took.
template <typename T>
std::string fused_case(std::string const &spec, std::vector<size_t> const &c_dims, std::vector<size_t> const &a_dims,
                       std::vector<size_t> const &b_dims) {
    auto       A        = filled_runtime<T>("A", a_dims, 0.1);
    auto       B        = filled_runtime<T>("B", b_dims, 0.7);
    auto       C        = filled_runtime<T>("C", c_dims, 1.3);
    auto const expected = reference_einsum(spec, T{0.5}, C, T{-2}, A, B);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum(cg::EinsumFormatString{std::string_view{spec}}, T{0.5}, &C, T{-2}, A, B);
    std::string route{cg::dispatch::last_dispatch_route()};
    INFO("spec " << spec << " route " << route);
    einsums::testing::require_tensors_close(C, expected);
    return route;
}

} // namespace

TEMPLATE_LIST_TEST_CASE("String einsum - a contraction that is one GEMM over merged axes takes the fused route",
                        "[ComputeGraph][StringEinsum][FusedGemm]", testing::AllScalarTypes) {
    // Each group of letters occupies one strided run in each operand that holds it, so the
    // contraction is one vendor GEMM on two-axis views of the same storage, never PackedGemm.
    using T = TestType;
    CHECK(fused_case<T>("ijk <- ijl ; lk", {3, 4, 5}, {3, 4, 2}, {2, 5}) == "gemm_fused_runtime"); // M merged
    CHECK(fused_case<T>("ijk <- il ; ljk", {3, 4, 5}, {3, 2}, {2, 4, 5}) == "gemm_fused_runtime"); // N merged
    CHECK(fused_case<T>("ij <- ikl ; klj", {3, 4}, {3, 2, 5}, {2, 5, 4}) == "gemm_fused_runtime"); // K merged
    CHECK(fused_case<T>("ijkl <- ijm ; mkl", {2, 3, 4, 5}, {2, 3, 6}, {6, 4, 5}) == "gemm_fused_runtime");
    CHECK(fused_case<T>("kij <- ijl ; lk", {5, 3, 4}, {3, 4, 2}, {2, 5}) == "gemm_fused_runtime"); // C transposed
    CHECK(fused_case<T>("ijk <- ijl ; lk", {3, 1, 5}, {3, 1, 2}, {2, 5}) == "gemm_fused_runtime"); // an extent-1 axis
}

TEMPLATE_LIST_TEST_CASE("String einsum - a contraction that is not one GEMM keeps its old route", "[ComputeGraph][StringEinsum][FusedGemm]",
                        testing::AllScalarTypes) {
    using T = TestType;
    // A's M letters i and j are split by l, so they are not one strided run.
    CHECK(fused_case<T>("ijk <- ilj ; lk", {3, 4, 5}, {3, 2, 4}, {2, 5}) == "packed_gemm");
    // A holds M as (j, i) and C as (i, j): no single stride walks both the same way.
    CHECK(fused_case<T>("ijk <- jil ; lk", {3, 4, 5}, {4, 3, 2}, {2, 5}) == "packed_gemm");
    // b is in A, B and C: a batch, which is PackedGemm's.
    CHECK(fused_case<T>("bij <- bik ; bkj", {3, 4, 5}, {3, 4, 2}, {3, 2, 5}) == "packed_gemm");
    // No N index: a GEMV, which PackedGemm runs faster than a one-column GEMM at size.
    CHECK(fused_case<T>("ij <- ijk ; k", {3, 4}, {3, 4, 5}, {5}) == "packed_gemm");
    // A matrix product keeps the rank-2 route.
    CHECK(fused_case<T>("ij <- ik ; kj", {3, 4}, {3, 2}, {2, 4}) == "gemm_direct_runtime");
}

TEMPLATE_LIST_TEST_CASE("String einsum - the fused route reads views through their strides", "[ComputeGraph][StringEinsum][FusedGemm]",
                        testing::AllScalarTypes) {
    using T = TestType;
    // A permuted view whose merged group is still one run in memory: A(i, j, l) viewed from a
    // tensor stored as (l, i, j).
    auto       stored = filled_runtime<T>("stored", {2, 3, 4}, 0.4);
    auto       A      = stored.permute_view({1, 2, 0});
    auto       B      = filled_runtime<T>("B", {2, 5}, 0.9);
    auto       C      = filled_runtime<T>("C", {3, 4, 5}, 1.1);
    auto const expect = reference_einsum("ijk <- ijl ; lk", A, B);
    // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
    cg::einsum("ijk <- ijl ; lk", &C, A, B);
    CHECK(std::string{cg::dispatch::last_dispatch_route()} == "gemm_fused_runtime");
    einsums::testing::require_tensors_close(C, expect);
}

// ── The parse cache ───────────────────────────────────────────────────────────

TEST_CASE("String einsum - a repeated spec is parsed once and a bad one is never cached", "[ComputeGraph][StringEinsum][ParseCache]") {
    auto const first  = cg::detail::parse_einsum_cached("ij <- ik ; kj");
    auto const second = cg::detail::parse_einsum_cached("ij <- ik ; kj");
    CHECK(first.get() == second.get());
    CHECK(first->c_indices == std::vector<std::string>{"i", "j"});

    // A failure throws every time, with the parser's message, rather than answering from a cache.
    for (int attempt = 0; attempt < 2; ++attempt) {
        CHECK_THROWS_AS(cg::detail::parse_einsum_cached("ij <- ik ;"), std::invalid_argument);
    }

    // Recycling an entry leaves a holder's spec intact.
    for (int i = 0; i < 40; ++i) {
        char const letter = static_cast<char>('a' + (i % 10));
        (void)cg::detail::parse_einsum_cached(fmt::format("{0} <- {0}z{1} ; z{1}", letter, i / 10 == 0 ? "" : "y"));
    }
    CHECK(first->c_indices == std::vector<std::string>{"i", "j"});
}

TEST_CASE("String einsum - a cached spec is never conjugated by the call that used it", "[ComputeGraph][StringEinsum][ParseCache]") {
    // The checks fold conj_a / conj_b into the spec a node records. With the spec shared with the
    // parse cache, a call that conjugated must not leave the next call conjugating too.
    using T = std::complex<double>;
    auto A  = create_random_tensor<T>("A", 3, 4);
    auto B  = create_random_tensor<T>("B", 4, 2);
    auto C  = create_zero_tensor<T>("C", 3, 2);

    for (bool const conj : {true, false, true, false}) {
        INFO("conj_a " << conj);
        auto const expected = reference_einsum("ij <- ik ; kj", T{1}, A, B, conj, false);
        // NOLINTNEXTLINE(einsums-cg-call-outside-capture)
        cg::einsum("ij <- ik ; kj", T{0}, &C, T{1}, A, B, conj, false);
        einsums::testing::require_tensors_close(C, expected);
    }
    auto const cached = cg::detail::parse_einsum_cached("ij <- ik ; kj");
    CHECK_FALSE(cached->conj_a);
    CHECK_FALSE(cached->conj_b);
}
