//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file Skinny.cpp
/// @brief skinny_gemm against the brute-force reference: both layouts of A, every column count a
///        tile can take and its tails, strided and transposed C, outer axes, the prefactors, empty
///        sums, and a result that is bitwise the same at every thread count.

#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/PackedGemm/Options.hpp>
#include <Einsums/PackedGemm/PackedGemm.hpp>
#include <Einsums/PackedGemm/Skinny.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorAlgebra.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

#ifdef _OPENMP
#    include <omp.h>
#endif

using namespace einsums;
using namespace einsums::index;
using namespace einsums::tensor_algebra;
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

// The skinny gate's options and the stream thresholds it reads, at their declared defaults for the
// life of a test: a tuned hardware profile may set any of them, and a route pin sized against the
// defaults would then fail on that machine alone.
class DefaultSkinnyGate {
  public:
    DefaultSkinnyGate()
        : max_n_(config::get(option::PackedGemmSkinnyMaxN)), cols_(config::get(option::PackedGemmSkinnyKColsPerThread)),
          min_elems_(config::get(option::PackedGemmStreamMinElems)), per_thread_(config::get(option::PackedGemmStreamElemsPerThread)) {
        config::set(option::PackedGemmSkinnyMaxN, std::int64_t{32});
        config::set(option::PackedGemmSkinnyKColsPerThread, std::int64_t{3});
        config::set(option::PackedGemmStreamMinElems, std::int64_t{4096});
        config::set(option::PackedGemmStreamElemsPerThread, std::int64_t{65536});
    }
    ~DefaultSkinnyGate() {
        config::set(option::PackedGemmSkinnyMaxN, max_n_);
        config::set(option::PackedGemmSkinnyKColsPerThread, cols_);
        config::set(option::PackedGemmStreamMinElems, min_elems_);
        config::set(option::PackedGemmStreamElemsPerThread, per_thread_);
    }
    DefaultSkinnyGate(DefaultSkinnyGate const &)            = delete;
    DefaultSkinnyGate &operator=(DefaultSkinnyGate const &) = delete;

  private:
    std::int64_t max_n_, cols_, min_elems_, per_thread_;
};

// Whether the vendor's GEMM is one nothing can give threads while the process has them, which is
// where the skinny kernel takes over from it (the same test as the stream GEMV route's).
bool vendor_ungoverned() {
#ifdef _OPENMP
    return omp_get_max_threads() > 1 && !einsums::blas::threads_with_openmp() && !einsums::blas::has_per_thread_control();
#else
    return false;
#endif
}

pg::OperandLayout layout(std::vector<std::string> indices, std::vector<int64_t> dims, std::vector<int64_t> strides) {
    return pg::OperandLayout{.indices = std::move(indices), .dims = std::move(dims), .strides = std::move(strides)};
}

} // namespace

TEST_CASE("plan_skinny_gemm - the F12 shapes", "[PackedGemm][Skinny]") {
    SECTION("quarter transform: the free run of A is three axes") {
        // s,l,n,a <- s,l,n,m ; m,a, column-major.
        auto const plan =
            pg::plan_skinny_gemm(layout({"s", "l", "n", "a"}, {6, 5, 7, 4}, {1, 6, 30, 210}),
                                 layout({"s", "l", "n", "m"}, {6, 5, 7, 9}, {1, 6, 30, 210}), layout({"m", "a"}, {9, 4}, {1, 9}));
        REQUIRE(plan.has_value());
        CHECK_FALSE(plan->swap_ab);
        CHECK_FALSE(plan->k_contiguous);
        CHECK(plan->large_elems == 6 * 5 * 7 * 9);
        auto const &l = plan->layout;
        CHECK(l.m == 210);
        CHECK(l.n == 4);
        CHECK(l.k == 9);
        CHECK(l.a_rs == 1);
        CHECK(l.a_cs == 210);
        CHECK(l.b_rs == 1);
        CHECK(l.b_cs == 9);
        CHECK(l.c_rs == 1);
        CHECK(l.c_cs == 210);
        CHECK(l.outer_dims.empty());
    }
    SECTION("n,A,p <- n,m,A ; m,p: the summed axis splits A's free axes, so one becomes an outer axis") {
        auto const plan = pg::plan_skinny_gemm(layout({"n", "A", "p"}, {5, 7, 3}, {1, 5, 35}),
                                               layout({"n", "m", "A"}, {5, 6, 7}, {1, 5, 30}), layout({"m", "p"}, {6, 3}, {1, 6}));
        REQUIRE(plan.has_value());
        CHECK_FALSE(plan->k_contiguous);
        auto const &l = plan->layout;
        CHECK(l.m == 5);
        CHECK(l.k == 6);
        CHECK(l.a_cs == 5);
        CHECK(l.c_cs == 35);
        CHECK(l.outer_dims == std::vector<int64_t>{7});
        CHECK(l.outer_a == std::vector<int64_t>{30});
        CHECK(l.outer_c == std::vector<int64_t>{5});
    }
    SECTION("m,A,i <- l,m,A ; l,i: A contiguous along the sum") {
        auto const plan = pg::plan_skinny_gemm(layout({"m", "A", "i"}, {5, 7, 3}, {1, 5, 35}),
                                               layout({"l", "m", "A"}, {6, 5, 7}, {1, 6, 30}), layout({"l", "i"}, {6, 3}, {1, 6}));
        REQUIRE(plan.has_value());
        CHECK(plan->k_contiguous);
        auto const &l = plan->layout;
        CHECK(l.m == 35);
        CHECK(l.a_rs == 6);
        CHECK(l.a_cs == 1);
        CHECK(l.k == 6);
        CHECK(l.c_rs == 1);
        CHECK(l.c_cs == 35);
        CHECK(l.outer_dims.empty());
    }
    SECTION("the small operand is A") {
        // i,j <- i,k ; k,j with 3 rows of A against 50 columns of B: B is the large operand.
        auto const plan = pg::plan_skinny_gemm(layout({"i", "j"}, {3, 50}, {1, 3}), layout({"i", "k"}, {3, 8}, {1, 3}),
                                               layout({"k", "j"}, {8, 50}, {1, 8}));
        REQUIRE(plan.has_value());
        CHECK(plan->swap_ab);
        CHECK(plan->k_contiguous);
        auto const &l = plan->layout;
        CHECK(l.m == 50);
        CHECK(l.n == 3);
        CHECK(l.a_rs == 8);
        CHECK(l.b_rs == 3);
        CHECK(l.b_cs == 1);
        CHECK(l.c_rs == 3);
        CHECK(l.c_cs == 1);
    }
    SECTION("axes of extent one are ignored, even as a batch index") {
        auto const plan =
            pg::plan_skinny_gemm(layout({"x", "i", "a"}, {1, 40, 4}, {1, 1, 40}), layout({"x", "i", "m"}, {1, 40, 9}, {1, 1, 40}),
                                 layout({"x", "m", "a"}, {1, 9, 4}, {1, 1, 9}));
        REQUIRE(plan.has_value());
        CHECK(plan->layout.m == 40);
        CHECK(plan->layout.n == 4);
    }
}

TEST_CASE("plan_skinny_gemm - shapes it has no plan for", "[PackedGemm][Skinny]") {
    auto const b = layout({"k", "j"}, {8, 4}, {1, 8});
    // A batch index.
    CHECK_FALSE(pg::plan_skinny_gemm(layout({"b", "i", "j"}, {2, 40, 4}, {1, 2, 80}), layout({"b", "i", "k"}, {2, 40, 8}, {1, 2, 80}),
                                     layout({"b", "k", "j"}, {2, 8, 4}, {1, 2, 16}))
                    .has_value());
    // A letter summed over A alone.
    CHECK_FALSE(
        pg::plan_skinny_gemm(layout({"i", "j"}, {40, 4}, {1, 40}), layout({"i", "k", "l"}, {40, 8, 2}, {1, 40, 320}), b).has_value());
    // A with a unit stride along neither its free nor its summed run.
    CHECK_FALSE(pg::plan_skinny_gemm(layout({"i", "j"}, {40, 4}, {1, 40}), layout({"i", "k"}, {40, 8}, {2, 80}), b).has_value());
    // The columns are not one run in C.
    CHECK_FALSE(pg::plan_skinny_gemm(layout({"a", "i", "b"}, {2, 40, 3}, {1, 2, 80}), layout({"i", "k"}, {40, 8}, {1, 40}),
                                     layout({"k", "a", "b"}, {8, 2, 3}, {1, 8, 16}))
                    .has_value());
    // The summed axes run in different orders in A and B.
    CHECK_FALSE(pg::plan_skinny_gemm(layout({"i", "j"}, {40, 4}, {1, 40}), layout({"i", "k", "l"}, {40, 2, 3}, {1, 40, 80}),
                                     layout({"l", "k", "j"}, {3, 2, 4}, {1, 3, 6}))
                    .has_value());
    // A zero extent, and a repeated letter.
    CHECK_FALSE(pg::plan_skinny_gemm(layout({"i", "j"}, {0, 4}, {1, 1}), layout({"i", "k"}, {0, 8}, {1, 1}), b).has_value());
    CHECK_FALSE(
        pg::plan_skinny_gemm(layout({"i", "j"}, {8, 4}, {1, 8}), layout({"i", "i"}, {8, 8}, {1, 8}), layout({"i", "j"}, {8, 4}, {1, 8}))
            .has_value());
}

TEST_CASE("skinny_gemm_preferred - the gate", "[PackedGemm][Skinny]") {
    DefaultSkinnyGate const gate;
    pg::ContractionSite     packed, vendor;
    packed.route = pg::KernelRoute::Packed;
    vendor.route = pg::KernelRoute::Vendor;

    SECTION("pinned to the packed engine, only the column cap applies, at any size and width") {
        CHECK_FALSE(pg::skinny_gemm_preferred(1, 1 << 20, false, &packed));
        CHECK(pg::skinny_gemm_preferred(2, 1, false, &packed));
        CHECK(pg::skinny_gemm_preferred(32, 1, true, &packed));
        CHECK_FALSE(pg::skinny_gemm_preferred(33, 1 << 20, false, &packed));
        config::set(option::PackedGemmSkinnyMaxN, std::int64_t{0});
        CHECK_FALSE(pg::skinny_gemm_preferred(2, 1 << 20, false, &packed));
    }
    SECTION("pinned to the vendor, never") {
        CHECK_FALSE(pg::skinny_gemm_preferred(4, 1 << 20, false, &vendor));
    }
#ifdef _OPENMP
    SECTION("unpinned, only where the vendor cannot be given threads, and K-contiguous A by columns per thread") {
        if (!vendor_ungoverned()) {
            CHECK_FALSE(pg::skinny_gemm_preferred(4, 1 << 20, false, nullptr));
        } else {
            auto const t = static_cast<int64_t>(omp_get_max_threads());
            CHECK(pg::skinny_gemm_preferred(32, 1 << 20, false, nullptr));
            CHECK_FALSE(pg::skinny_gemm_preferred(4, 1000, false, nullptr)); // under two threads' worth
            config::set(option::PackedGemmSkinnyKColsPerThread, std::int64_t{1});
            CHECK(pg::skinny_gemm_preferred(std::min<int64_t>(t, 32), 1 << 20, true, nullptr));
            if (t < 32) {
                CHECK_FALSE(pg::skinny_gemm_preferred(t + 1, 1 << 20, true, nullptr));
                CHECK(pg::skinny_gemm_preferred(t + 1, 1 << 20, false, nullptr));
            }
        }
    }
#endif
}

// The F12 quarter transform onto four orbitals ran 2.5 times faster through the skinny kernel than
// through Accelerate's dgemm on the M4 at 4 threads (175 to 71 ms). It reaches the kernel only where
// the vendor cannot be threaded; elsewhere it keeps the vendor GEMM.
TEMPLATE_TEST_CASE("Skinny route - the templated einsum takes a few-column GEMM where the vendor cannot thread", "[PackedGemm][Skinny]",
                   float, double, std::complex<float>, std::complex<double>) {
    DefaultSkinnyGate const gate;
    TestType const          c_pf{0.5}, ab_pf{-1.25};

    SECTION("M-contiguous: a quarter transform") {
        auto       A                 = create_random_tensor<TestType>("A", 20, 20, 20, 20); // 160000 elements, past two threads' worth
        auto       B                 = create_random_tensor<TestType>("B", 20, 4);
        auto       C                 = create_random_tensor<TestType>("C", 20, 20, 20, 4);
        auto const ref               = reference_einsum("ijka <- ijkl ; la", c_pf, C, ab_pf, A, B);
        pg::last_contraction_route() = "none";
        einsum(c_pf, Indices{i, j, k, a}, &C, ab_pf, Indices{i, j, k, l}, A, Indices{l, a}, B);
        CHECK((std::string(pg::last_contraction_route()) == "skinny_gemm") == vendor_ungoverned());
        require_tensors_close(C, ref);
    }
    SECTION("K-contiguous") {
        auto       A                 = create_random_tensor<TestType>("A", 100, 40, 40);
        auto       B                 = create_random_tensor<TestType>("B", 100, 4);
        auto       C                 = create_random_tensor<TestType>("C", 40, 40, 4);
        auto const ref               = reference_einsum("jka <- ljk ; la", c_pf, C, ab_pf, A, B);
        pg::last_contraction_route() = "none";
        einsum(c_pf, Indices{j, k, a}, &C, ab_pf, Indices{l, j, k}, A, Indices{l, a}, B);
        CHECK((std::string(pg::last_contraction_route()) == "skinny_gemm") == vendor_ungoverned());
        require_tensors_close(C, ref);
    }
}

// Under a KernelRoute::Packed pin the alternative is the packed kernel, which packs the large operand
// before reading it again, so the skinny kernel runs at any width; under a vendor pin it never does.
TEST_CASE("Skinny route - try_packed_gemm follows the site's pin", "[PackedGemm][Skinny]") {
    DefaultSkinnyGate const gate;
    auto                    A   = create_random_tensor<double>("A", 30, 20, 9); // n, m, A as in n,A,p <- n,m,A ; m,p
    auto                    B   = create_random_tensor<double>("B", 20, 15);
    auto const              ref = reference_einsum("iap <- ima ; mp", 0.0, create_random_tensor<double>("C0", 30, 9, 15), 1.0, A, B);

    pg::ContractionSpec spec;
    spec.c_indices = {"i", "a", "p"};
    spec.a_indices = {"i", "m", "a"};
    spec.b_indices = {"m", "p"};

    pg::ContractionSite packed;
    packed.route = pg::KernelRoute::Packed;
    Tensor<double, 3> C("C", 30, 9, 15);
    REQUIRE(pg::try_packed_gemm(spec, 0.0, &C, 1.0, A, B, true, &packed));
    CHECK(std::string(pg::last_packed_decision()) == "skinny_gemm");
    require_tensors_close(C, ref);

    pg::ContractionSite vendor;
    vendor.route = pg::KernelRoute::Vendor;
    C.zero();
    REQUIRE(pg::try_packed_gemm(spec, 0.0, &C, 1.0, A, B, true, &vendor));
    CHECK(std::string(pg::last_packed_decision()) != "skinny_gemm");
    require_tensors_close(C, ref);
}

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
    // The SME tile's column shapes: four column vectors at 32 (on a 512-bit streaming vector), and two
    // column blocks past that.
    for (int64_t const n : {24, 32, 33, 47}) {
        CAPTURE(n);
        check_m_contiguous<TestType>(301, n, 13, TestType{0.5}, TestType{-2});
    }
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
    // Several units of the SME rung's 128 rows, every column shape, and a K that is no multiple of
    // the transpose block.
    for (int64_t const n : {3, 9, 24, 32, 33}) {
        CAPTURE(n);
        check_k_contiguous<TestType>(301, n, 37, TestType{0.5}, TestType{-2});
    }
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
TEMPLATE_TEST_CASE("skinny_gemm - the result is bitwise the same at every thread count", "[PackedGemm][Skinny]", double,
                   std::complex<double>) {
    using T = TestType;
    // ThreadPlanning pins a widened contraction to a route only if its result cannot depend on the
    // width; each element here has one writer and a summation order fixed by the shape.
    ForkAlways    fork;
    int const     saved = omp_get_max_threads();
    int64_t const m = 2000, n = 21, k = 89;
    auto          A  = create_random_tensor<T>("A", m, k);
    auto          At = create_random_tensor<T>("At", k, m);
    auto          B  = create_random_tensor<T>("B", k, n);
    for (bool const m_contig : {true, false}) {
        CAPTURE(m_contig);
        auto const      &X = m_contig ? A : At;
        pg::SkinnyLayout l{
            .m = m, .n = n, .k = k, .a_rs = m_contig ? 1 : k, .a_cs = m_contig ? m : 1, .b_rs = 1, .b_cs = k, .c_rs = 1, .c_cs = m};
        std::vector<T> first;
        for (int const t : {1, 2, 3, 4, 10}) {
            omp_set_num_threads(t);
            std::vector<T> C(static_cast<size_t>(m * n));
            pg::skinny_gemm<T>(l, T{0}, C.data(), T{1}, X.data(), B.data());
            if (first.empty()) {
                first = C;
            } else {
                CAPTURE(t);
                REQUIRE(std::memcmp(C.data(), first.data(), C.size() * sizeof(T)) == 0);
            }
        }
    }
    omp_set_num_threads(saved);
}

// ThreadPlanning pins a widened contraction to KernelRoute::Packed on the promise that its result does
// not depend on the node's width. Through the route, not only the kernel: the gate must pick the
// skinny kernel at every width (a width-dependent choice would switch kernels, and results, between
// widths), and the kernel must then be bitwise stable.
TEMPLATE_TEST_CASE("Skinny route - under a packed pin the result is bitwise the same at every width", "[PackedGemm][Skinny]", double,
                   std::complex<double>) {
    using T = TestType;
    DefaultSkinnyGate const gate;
    ForkAlways              fork;
    int const               saved = omp_get_max_threads();
    pg::ContractionSite     site;
    site.route = pg::KernelRoute::Packed;

    // n,A,p <- n,m,A ; m,p (M-contiguous, with an outer axis) and m,A,i <- l,m,A ; l,i (K-contiguous).
    auto const A_m = create_random_tensor<T>("A_m", 300, 40, 7);
    auto const A_k = create_random_tensor<T>("A_k", 40, 300, 7);
    auto const B   = create_random_tensor<T>("B", 40, 21);
    for (bool const m_contig : {true, false}) {
        CAPTURE(m_contig);
        pg::ContractionSpec spec;
        spec.c_indices   = {"i", "a", "p"};
        spec.a_indices   = m_contig ? std::vector<std::string>{"i", "m", "a"} : std::vector<std::string>{"m", "i", "a"};
        spec.b_indices   = {"m", "p"};
        auto const    &A = m_contig ? A_m : A_k;
        std::vector<T> first;
        for (int const t : {1, 2, 4, 10}) {
            CAPTURE(t);
            omp_set_num_threads(t);
            Tensor<T, 3> C("C", 300, 7, 21);
            C.zero();
            REQUIRE(pg::try_packed_gemm(spec, T{0}, &C, T{1}, A, B, true, &site));
            REQUIRE(std::string(pg::last_packed_decision()) == "skinny_gemm");
            if (first.empty()) {
                first.assign(C.data(), C.data() + C.size());
            } else {
                REQUIRE(std::memcmp(C.data(), first.data(), first.size() * sizeof(T)) == 0);
            }
        }
    }
    omp_set_num_threads(saved);
}
#endif
