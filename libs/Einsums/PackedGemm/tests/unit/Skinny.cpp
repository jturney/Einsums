//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file Skinny.cpp
/// @brief skinny_gemm against the brute-force reference: both layouts of A, every column count a
///        tile can take and its tails, strided and transposed C, outer axes, the prefactors, empty
///        sums, and a result that is bitwise the same at every thread count.

#include <Einsums/Options/Get.hpp>
#include <Einsums/PackedGemm/Options.hpp>
#include <Einsums/PackedGemm/Skinny.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Einsums/Testing.hpp>

#ifdef _OPENMP
#    include <omp.h>
#endif

using namespace einsums;
using einsums::testing::reference_einsum;
using einsums::testing::require_tensors_close;
namespace pg = einsums::packed_gemm;

namespace {

int64_t st(auto const &t, int d) {
    return static_cast<int64_t>(t.stride(d));
}

// C(i, j) <- c_pf C + alpha A(i, k) B(k, j), A stored (i, k): M-contiguous.
template <typename T>
void check_m_contiguous(int64_t m, int64_t n, int64_t k, T c_pf, T alpha) {
    auto             A   = create_random_tensor<T>("A", m, k);
    auto             B   = create_random_tensor<T>("B", k, n);
    auto             C   = create_random_tensor<T>("C", m, n);
    auto const       ref = reference_einsum("ij <- ik ; kj", c_pf, C, alpha, A, B);
    pg::SkinnyLayout l{
        .m = m, .n = n, .k = k, .a_rs = st(A, 0), .a_cs = st(A, 1), .b_rs = st(B, 0), .b_cs = st(B, 1), .c_rs = st(C, 0), .c_cs = st(C, 1)};
    pg::skinny_gemm<T>(l, c_pf, C.data(), alpha, A.data(), B.data());
    require_tensors_close(C, ref);
}

// The same with A stored (k, i): K-contiguous.
template <typename T>
void check_k_contiguous(int64_t m, int64_t n, int64_t k, T c_pf, T alpha) {
    auto             A   = create_random_tensor<T>("A", k, m);
    auto             B   = create_random_tensor<T>("B", k, n);
    auto             C   = create_random_tensor<T>("C", m, n);
    auto const       ref = reference_einsum("ij <- ki ; kj", c_pf, C, alpha, A, B);
    pg::SkinnyLayout l{
        .m = m, .n = n, .k = k, .a_rs = st(A, 1), .a_cs = st(A, 0), .b_rs = st(B, 0), .b_cs = st(B, 1), .c_rs = st(C, 0), .c_cs = st(C, 1)};
    pg::skinny_gemm<T>(l, c_pf, C.data(), alpha, A.data(), B.data());
    require_tensors_close(C, ref);
}

// Holds the stream's per-thread threshold at one element, so every call forks the whole team.
class ForkAlways {
  public:
    ForkAlways() : saved_(config::get(option::PackedGemmStreamElemsPerThread)) {
        config::set(option::PackedGemmStreamElemsPerThread, std::int64_t{1});
    }
    ~ForkAlways() { config::set(option::PackedGemmStreamElemsPerThread, saved_); }
    ForkAlways(ForkAlways const &)            = delete;
    ForkAlways &operator=(ForkAlways const &) = delete;

  private:
    std::int64_t saved_;
};

} // namespace

TEMPLATE_TEST_CASE("skinny_gemm - M-contiguous A matches the reference", "[PackedGemm][Skinny]", float, double, std::complex<float>,
                   std::complex<double>) {
    // Rows: under one vector, one whole tile with a tail, several 96-row groups and 192-row units
    // with a ragged end. Columns: every tile width and a cut into blocks.
    for (int64_t const m : {1, 7, 37, 301}) {
        for (int64_t const n : {2, 3, 5, 8, 9, 16, 21}) {
            for (int64_t const k : {1, 13}) {
                CAPTURE(m, n, k);
                check_m_contiguous<TestType>(m, n, k, TestType{0}, TestType{1});
            }
        }
    }
    check_m_contiguous<TestType>(500, 4, 89, TestType{0}, TestType{1});
}

TEMPLATE_TEST_CASE("skinny_gemm - K-contiguous A matches the reference", "[PackedGemm][Skinny]", float, double, std::complex<float>,
                   std::complex<double>) {
    // K below one vector, with a tail, and long enough for several units of rows.
    for (int64_t const m : {1, 3, 6, 37}) {
        for (int64_t const n : {2, 3, 5, 8, 9, 16, 21}) {
            for (int64_t const k : {1, 3, 17}) {
                CAPTURE(m, n, k);
                check_k_contiguous<TestType>(m, n, k, TestType{0}, TestType{1});
            }
        }
    }
    check_k_contiguous<TestType>(130, 21, 300, TestType{0}, TestType{1});
}

TEMPLATE_TEST_CASE("skinny_gemm - the prefactors", "[PackedGemm][Skinny]", float, double, std::complex<float>, std::complex<double>) {
    for (TestType const c_pf : {TestType{0}, TestType{1}, TestType{0.5}}) {
        for (TestType const alpha : {TestType{1}, TestType{-2}}) {
            check_m_contiguous<TestType>(37, 5, 13, c_pf, alpha);
            check_k_contiguous<TestType>(37, 5, 13, c_pf, alpha);
        }
    }
}

TEMPLATE_TEST_CASE("skinny_gemm - C with rows not unit-stride", "[PackedGemm][Skinny]", float, double, std::complex<double>) {
    // C stored (j, i): each tile's rows scatter with stride n.
    int64_t const    m = 41, n = 6, k = 9;
    auto             A   = create_random_tensor<TestType>("A", m, k);
    auto             B   = create_random_tensor<TestType>("B", k, n);
    auto             C   = create_random_tensor<TestType>("C", n, m);
    auto const       ref = reference_einsum("ji <- ik ; kj", TestType{0.5}, C, TestType{1}, A, B);
    pg::SkinnyLayout l{
        .m = m, .n = n, .k = k, .a_rs = st(A, 0), .a_cs = st(A, 1), .b_rs = st(B, 0), .b_cs = st(B, 1), .c_rs = st(C, 1), .c_cs = st(C, 0)};
    pg::skinny_gemm<TestType>(l, TestType{0.5}, C.data(), TestType{1}, A.data(), B.data());
    require_tensors_close(C, ref);
}

TEMPLATE_TEST_CASE("skinny_gemm - outer axes repeat the product", "[PackedGemm][Skinny]", float, double, std::complex<double>) {
    // n,A,p <- n,m,A ; m,p: n is the row run, m the sum, A an outer axis of A and C only.
    int64_t const    nn = 19, mm = 7, aa = 5, pp = 4;
    auto             A   = create_random_tensor<TestType>("A", nn, mm, aa);
    auto             B   = create_random_tensor<TestType>("B", mm, pp);
    auto             C   = create_random_tensor<TestType>("C", nn, aa, pp);
    auto const       ref = reference_einsum("nap <- nma ; mp", TestType{0}, C, TestType{1}, A, B);
    pg::SkinnyLayout l{.m          = nn,
                       .n          = pp,
                       .k          = mm,
                       .a_rs       = st(A, 0),
                       .a_cs       = st(A, 1),
                       .b_rs       = st(B, 0),
                       .b_cs       = st(B, 1),
                       .c_rs       = st(C, 0),
                       .c_cs       = st(C, 2),
                       .outer_dims = {aa},
                       .outer_a    = {st(A, 2)},
                       .outer_c    = {st(C, 1)}};
    pg::skinny_gemm<TestType>(l, TestType{0}, C.data(), TestType{1}, A.data(), B.data());
    require_tensors_close(C, ref);
}

TEST_CASE("skinny_gemm - an empty sum or a zero alpha only scales C", "[PackedGemm][Skinny]") {
    int64_t const       m = 9, n = 3, k = 4;
    double const        nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> A(static_cast<size_t>(m * k), nan), B(static_cast<size_t>(k * n), nan);
    std::vector<double> C(static_cast<size_t>(m * n), 2.0);
    pg::SkinnyLayout    l{.m = m, .n = n, .k = 0, .a_rs = 1, .a_cs = m, .b_rs = 1, .b_cs = k, .c_rs = 1, .c_cs = m};
    pg::skinny_gemm<double>(l, 0.5, C.data(), 1.0, A.data(), B.data());
    for (double const x : C) {
        REQUIRE(x == 1.0);
    }
    // alpha == 0 reads neither A nor B, so their NaNs never reach C.
    l.k = k;
    pg::skinny_gemm<double>(l, 3.0, C.data(), 0.0, A.data(), B.data());
    for (double const x : C) {
        REQUIRE(x == 3.0);
    }
    // c_pf == 0 overwrites without reading C, so a NaN already there is not propagated.
    std::vector<double> A1(static_cast<size_t>(m * k), 1.0), B1(static_cast<size_t>(k * n), 1.0);
    std::ranges::fill(C, nan);
    pg::skinny_gemm<double>(l, 0.0, C.data(), 1.0, A1.data(), B1.data());
    for (double const x : C) {
        REQUIRE(x == static_cast<double>(k));
    }
}

TEST_CASE("skinny_gemm - A with neither stride 1 is rejected", "[PackedGemm][Skinny]") {
    std::vector<double> A(64), B(8), C(16);
    pg::SkinnyLayout    l{.m = 4, .n = 2, .k = 4, .a_rs = 2, .a_cs = 8, .b_rs = 1, .b_cs = 4, .c_rs = 1, .c_cs = 4};
    REQUIRE_THROWS_AS(pg::skinny_gemm<double>(l, 0.0, C.data(), 1.0, A.data(), B.data()), std::invalid_argument);
}

#ifdef _OPENMP
TEST_CASE("skinny_gemm - the result is bitwise the same at every thread count", "[PackedGemm][Skinny]") {
    // ThreadPlanning pins a widened contraction to a route only if its result cannot depend on the
    // width; each element here has one writer and a summation order fixed by the shape.
    ForkAlways    fork;
    int const     saved = omp_get_max_threads();
    int64_t const m = 2000, n = 21, k = 89;
    auto          A  = create_random_tensor<double>("A", m, k);
    auto          At = create_random_tensor<double>("At", k, m);
    auto          B  = create_random_tensor<double>("B", k, n);
    for (bool const m_contig : {true, false}) {
        CAPTURE(m_contig);
        auto const      &X = m_contig ? A : At;
        pg::SkinnyLayout l{
            .m = m, .n = n, .k = k, .a_rs = m_contig ? 1 : k, .a_cs = m_contig ? m : 1, .b_rs = 1, .b_cs = k, .c_rs = 1, .c_cs = m};
        std::vector<double> first;
        for (int const t : {1, 2, 3, 4, 10}) {
            omp_set_num_threads(t);
            std::vector<double> C(static_cast<size_t>(m * n));
            pg::skinny_gemm<double>(l, 0.0, C.data(), 1.0, X.data(), B.data());
            if (first.empty()) {
                first = C;
            } else {
                CAPTURE(t);
                REQUIRE(std::memcmp(C.data(), first.data(), C.size() * sizeof(double)) == 0);
            }
        }
    }
    omp_set_num_threads(saved);
}
#endif
