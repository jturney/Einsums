//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file Stream.cpp
/// @brief stream_contract, and the route that sends a GEMV-shaped contraction with interleaved axes
///        to it: every term against a brute-force loop, the privatized and the partitioned walks, a
///        call from inside a parallel region, and the route pins.

#include <Einsums/BLAS/ThreadControl.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/PackedGemm/Options.hpp>
#include <Einsums/PackedGemm/PackedGemm.hpp>
#include <Einsums/PackedGemm/Stream.hpp>
#include <Einsums/TensorAlgebra.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <random>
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

template <typename T>
std::vector<T> random_values(size_t n, unsigned seed) {
    std::mt19937                           gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<T>                         v(n);
    for (auto &x : v) {
        if constexpr (IsComplexV<T>) {
            x = T{static_cast<typename T::value_type>(dist(gen)), static_cast<typename T::value_type>(dist(gen))};
        } else {
            x = static_cast<T>(dist(gen));
        }
    }
    return v;
}

pg::StreamLayout column_major(std::vector<int64_t> dims) {
    pg::StreamLayout l{.dims = std::move(dims), .strides = {}};
    int64_t          s = 1;
    for (int64_t const d : l.dims) {
        l.strides.push_back(s);
        s *= d;
    }
    return l;
}

// The exchange contraction K(i,j) = c_pf K(i,j) + alpha sum_{k,l} S(i,k,j,l) W(k,l): the output and
// summed axes of S alternate, so no matrix view of S exists.
template <typename T>
struct ExchangeCase {
    int64_t          n;
    pg::StreamLayout s_layout, w_layout, c_layout;
    std::vector<T>   s, w, c, expected;
    T                alpha, c_pf;

    ExchangeCase(int64_t n_, T alpha_, T c_pf_, pg::StreamLayout c_layout_)
        : n(n_), s_layout(column_major({n_, n_, n_, n_})), w_layout(column_major({n_, n_})), c_layout(std::move(c_layout_)), alpha(alpha_),
          c_pf(c_pf_) {
        s            = random_values<T>(static_cast<size_t>(n * n * n * n), 1);
        w            = random_values<T>(static_cast<size_t>(n * n), 2);
        int64_t span = 1;
        for (size_t d = 0; d < c_layout.dims.size(); d++) {
            span += (c_layout.dims[d] - 1) * c_layout.strides[d];
        }
        c        = random_values<T>(static_cast<size_t>(span), 3);
        expected = c;
        for (int64_t j = 0; j < n; j++) {
            for (int64_t i = 0; i < n; i++) {
                T sum{0};
                for (int64_t l = 0; l < n; l++) {
                    for (int64_t k = 0; k < n; k++) {
                        sum += s[i + n * (k + n * (j + n * l))] * w[k + n * l];
                    }
                }
                T &e = expected[i * c_layout.strides[0] + j * c_layout.strides[1]];
                e    = c_pf * e + alpha * sum;
            }
        }
    }

    pg::StreamTerm<T> term() {
        return {.c        = c.data(),
                .c_layout = c_layout,
                .w        = w.data(),
                .w_layout = w_layout,
                .c_axis   = {0, -1, 1, -1},
                .w_axis   = {-1, 0, -1, 1},
                .alpha    = alpha,
                .c_pf     = c_pf};
    }

    // Every element, including the gaps of a strided output, which must be untouched.
    void check() const {
        using R = RemoveComplexT<T>;
        for (size_t e = 0; e < c.size(); e++) {
            REQUIRE(std::abs(c[e] - expected[e]) <= R(100) * std::numeric_limits<R>::epsilon() * static_cast<R>(n * n));
        }
    }
};

} // namespace

TEMPLATE_TEST_CASE("stream_contract - interleaved GEMV-shaped term matches the loop", "[PackedGemm][Stream]", float, double,
                   std::complex<float>, std::complex<double>) {
    int64_t const n = 12;
    SECTION("privatized output, scaled prior contents") {
        ExchangeCase<TestType> tc(n, TestType{0.75}, TestType{-0.5}, column_major({n, n}));
        pg::stream_contract<TestType>(tc.s.data(), tc.s_layout, {tc.term()}, {});
        tc.check();
    }
    SECTION("partitioned walk writing the output in place") {
        ExchangeCase<TestType> tc(n, TestType{2}, TestType{0}, column_major({n, n}));
        // Both output axes of S are offered; the kernel partitions the one with the larger stride.
        pg::stream_contract<TestType>(tc.s.data(), tc.s_layout, {tc.term()}, {0, 2});
        tc.check();
    }
    SECTION("strided output keeps its gaps") {
        // Column stride 2n: every other column of a wider parent.
        ExchangeCase<TestType> tc(n, TestType{1}, TestType{1}, pg::StreamLayout{.dims = {n, n}, .strides = {1, 2 * n}});
        pg::stream_contract<TestType>(tc.s.data(), tc.s_layout, {tc.term()}, {});
        tc.check();
    }
}

// Defends the segfault in the fused-stream kernel: it split the work by omp_get_max_threads() and
// then assumed the region had forked that wide. Called from inside another parallel region, the
// region does not fork, only thread 0 ran, and the reduction read the private buffers of the threads
// that never existed.
TEST_CASE("stream_contract - a call from inside a parallel region computes every element", "[PackedGemm][Stream]") {
    int64_t const n = 12;
    for (bool const partition : {false, true}) {
        ExchangeCase<double> tc(n, 1.0, 0.0, column_major({n, n}));
        auto const           term = tc.term();
#ifdef _OPENMP
#    pragma omp parallel num_threads(2)
#    pragma omp single
#endif
        {
            pg::stream_contract<double>(tc.s.data(), tc.s_layout, {term}, partition ? std::vector<int>{0, 2} : std::vector<int>{});
        }
        tc.check();
    }
}

TEST_CASE("stream_contract - terms sharing an output accumulate", "[PackedGemm][Stream]") {
    int64_t const        n = 10;
    ExchangeCase<double> k(n, -1.0, 0.0, column_major({n, n}));

    // J(i,j) = 2 sum S(i,j,k,l) W(k,l), added into the same output as K.
    std::vector<double> expected = k.expected;
    for (int64_t j = 0; j < n; j++) {
        for (int64_t i = 0; i < n; i++) {
            double sum = 0;
            for (int64_t l = 0; l < n; l++) {
                for (int64_t kk = 0; kk < n; kk++) {
                    sum += k.s[i + n * (j + n * (kk + n * l))] * k.w[kk + n * l];
                }
            }
            expected[i + n * j] += 2.0 * sum;
        }
    }
    auto j_term   = k.term();
    j_term.c_axis = {0, 1, -1, -1};
    j_term.w_axis = {-1, -1, 0, 1};
    j_term.alpha  = 2.0;
    j_term.c_pf   = 1.0;

    pg::stream_contract<double>(k.s.data(), k.s_layout, {k.term(), j_term}, {});
    for (size_t e = 0; e < expected.size(); e++) {
        REQUIRE_THAT(k.c[e], Catch::Matchers::WithinAbs(expected[e], 1e-11));
    }

    SECTION("a later term that rescales the output is rejected") {
        j_term.c_pf = 0.5;
        REQUIRE_THROWS_AS(pg::stream_contract<double>(k.s.data(), k.s_layout, {k.term(), j_term}, {}), std::invalid_argument);
    }
}

namespace {

/// Forks the stream for any length, on a team of @p threads, for one scope.
class ForcedStreamTeam {
  public:
    explicit ForcedStreamTeam(int threads)
        : _elems_per_thread{config::get(option::PackedGemmStreamElemsPerThread)}
#ifdef _OPENMP
          ,
          _threads{omp_get_max_threads()}
#endif
    {
        config::set(option::PackedGemmStreamElemsPerThread, std::int64_t{1});
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
    }
    ~ForcedStreamTeam() {
        config::set(option::PackedGemmStreamElemsPerThread, _elems_per_thread);
#ifdef _OPENMP
        omp_set_num_threads(_threads);
#endif
    }

    ForcedStreamTeam(ForcedStreamTeam const &)            = delete;
    ForcedStreamTeam &operator=(ForcedStreamTeam const &) = delete;

  private:
    std::int64_t _elems_per_thread;
#ifdef _OPENMP
    int _threads{1};
#endif
};

} // namespace

// Defends the race in the parallel walk when two terms accumulate into one output through transposed
// patterns: out(i,j) = 2 sum_k a(k) S(k,i,j) - sum_k a(k) S(k,j,i). Both terms carry S's i and j, so
// the walk took them as axes that split every output into per-thread slices; but the first term puts
// j on the output's columns and the second on its rows, so a thread owning a block of j wrote a column
// stripe and a row stripe, and the stripes of different threads crossed. Entries came out wrong in
// most runs on a many-core machine and never on one thread. The team is forced so the split is taken
// on any machine, and the call repeats because a lost update needs two threads at one element at once.
TEST_CASE("stream_contract - terms sharing an output through transposed patterns", "[PackedGemm][Stream]") {
    int64_t const k = 8;
    int64_t const n = 48;

    auto const          s = random_values<double>(static_cast<size_t>(k * n * n), 11);
    auto const          a = random_values<double>(static_cast<size_t>(k), 12);
    std::vector<double> expected(static_cast<size_t>(n * n), 0.0);
    for (int64_t j = 0; j < n; j++) {
        for (int64_t i = 0; i < n; i++) {
            double direct = 0, transposed = 0;
            for (int64_t q = 0; q < k; q++) {
                direct += a[q] * s[q + k * (i + n * j)];
                transposed += a[q] * s[q + k * (j + n * i)];
            }
            expected[i + n * j] = 2.0 * direct - transposed;
        }
    }

    // S is (k, i, j); the output is (i, j) for the first term and (j, i) for the second.
    std::vector<double>          c(static_cast<size_t>(n * n));
    pg::StreamTerm<double> const first{.c        = c.data(),
                                       .c_layout = column_major({n, n}),
                                       .w        = a.data(),
                                       .w_layout = column_major({k}),
                                       .c_axis   = {-1, 0, 1},
                                       .w_axis   = {0, -1, -1},
                                       .alpha    = 2.0,
                                       .c_pf     = 0.0};
    auto                         second = first;
    second.c_axis                       = {-1, 1, 0};
    second.alpha                        = -1.0;
    second.c_pf                         = 1.0;

    ForcedStreamTeam const team(8);
    // No axes offered is the walk's own outer split; both output axes offered is the partition that
    // writes in place.
    for (auto const &partition : {std::vector<int>{}, std::vector<int>{1, 2}}) {
        INFO("partition axes offered: " << partition.size());
        for (int rep = 0; rep < 25; rep++) {
            std::ranges::fill(c, 1.0);
            pg::stream_contract<double>(s.data(), column_major({k, n, n}), {first, second}, partition);
            for (size_t e = 0; e < c.size(); e++) {
                INFO("rep " << rep << ", element " << e);
                REQUIRE_THAT(c[e], Catch::Matchers::WithinAbs(expected[e], 1e-12));
            }
        }
    }
}

TEST_CASE("stream_contract - an empty stream still applies the output prefactor", "[PackedGemm][Stream]") {
    std::vector<double>          c{1.0, 2.0, 3.0, 4.0};
    pg::StreamTerm<double> const term{.c        = c.data(),
                                      .c_layout = column_major({2, 2}),
                                      .w        = nullptr,
                                      .w_layout = column_major({0}),
                                      .c_axis   = {0, -1, 1},
                                      .w_axis   = {-1, 0, -1},
                                      .alpha    = 1.0,
                                      .c_pf     = 3.0};
    pg::stream_contract<double>(nullptr, column_major({2, 0, 2}), {term}, {});
    REQUIRE(c == std::vector<double>{3.0, 6.0, 9.0, 12.0});
}

TEMPLATE_TEST_CASE("Stream route - the exchange contraction streams and matches the reference", "[PackedGemm][Stream]", float, double,
                   std::complex<float>, std::complex<double>) {
    size_t const n   = 16; // 65536 elements in the streamed operand, above the stream minimum
    auto         TEI = create_random_tensor<TestType>("TEI", n, n, n, n);
    auto         D   = create_random_tensor<TestType>("D", n, n);

    Tensor<TestType, 2> K("K", n, n);
    K.zero();
    auto const K_ref = reference_einsum("ij <- ikjl ; kl", TestType{-1}, TEI, D);

    pg::last_contraction_route() = "none";
    einsum(0.0, Indices{i, j}, &K, -1.0, Indices{i, k, j, l}, TEI, Indices{k, l}, D);
    REQUIRE(std::string(pg::last_contraction_route()) == "stream");

    require_tensors_close(K, K_ref);
}

// A batch dot has no M and no N index: every index of C is a batch index of both operands and the
// rest are summed. Packed, it was one 1 x 1 GEMM per batch element, each packing a K vector strided
// by the whole batch block, and ran at a tenth of memory bandwidth (the F12 pair diagonals).
TEMPLATE_TEST_CASE("Stream route - a batch dot streams and matches the reference", "[PackedGemm][Stream]", float, double,
                   std::complex<float>, std::complex<double>) {
    size_t const n = 5, m = 16; // 6400 elements in each operand, above the stream minimum
    auto         A = create_random_tensor<TestType>("A", n, n, m, m);
    auto         B = create_random_tensor<TestType>("B", n, n, m, m);

    SECTION("batch axes in the same order") {
        Tensor<TestType, 2> C("C", n, n);
        C.set_all(TestType{1});
        auto const C_ref             = reference_einsum("kl <- klpq ; klpq", TestType{0.5}, C, TestType{-2}, A, B);
        pg::last_contraction_route() = "none";
        einsum(0.5, Indices{k, l}, &C, -2.0, Indices{k, l, p, q}, A, Indices{k, l, p, q}, B);
        REQUIRE(std::string(pg::last_contraction_route()) == "stream");
        require_tensors_close(C, C_ref);
    }
    SECTION("batch axes transposed in one operand") {
        Tensor<TestType, 2> C("C", n, n);
        C.set_all(TestType{1});
        auto const C_ref             = reference_einsum("kl <- klpq ; lkpq", TestType{0.5}, C, TestType{-2}, A, B);
        pg::last_contraction_route() = "none";
        einsum(0.5, Indices{k, l}, &C, -2.0, Indices{k, l, p, q}, A, Indices{l, k, p, q}, B);
        REQUIRE(std::string(pg::last_contraction_route()) == "stream");
        require_tensors_close(C, C_ref);
    }
    SECTION("summed axes fastest") {
        auto                At = create_random_tensor<TestType>("At", m, m, n, n);
        auto                Bt = create_random_tensor<TestType>("Bt", m, m, n, n);
        Tensor<TestType, 2> C("C", n, n);
        C.set_all(TestType{1});
        auto const C_ref             = reference_einsum("kl <- pqkl ; pqlk", TestType{0.5}, C, TestType{-2}, At, Bt);
        pg::last_contraction_route() = "none";
        einsum(0.5, Indices{k, l}, &C, -2.0, Indices{p, q, k, l}, At, Indices{p, q, l, k}, Bt);
        REQUIRE(std::string(pg::last_contraction_route()) == "stream");
        require_tensors_close(C, C_ref);
    }
}

TEST_CASE("Stream route - shapes it must leave alone", "[PackedGemm][Stream]") {
    SECTION("a contiguous GEMV stays on the direct gemv") {
        size_t const      n   = 16;
        auto              TEI = create_random_tensor<double>("TEI", n, n, n, n);
        auto              D   = create_random_tensor<double>("D", n, n);
        Tensor<double, 2> J("J", n, n);
        auto const        J_ref      = reference_einsum("ij <- ijkl ; kl", 2.0, TEI, D);
        pg::last_contraction_route() = "none";
        einsum(0.0, Indices{i, j}, &J, 2.0, Indices{i, j, k, l}, TEI, Indices{k, l}, D);
        REQUIRE(std::string(pg::last_contraction_route()) != "stream");
        require_tensors_close(J, J_ref);
    }
    SECTION("below the stream minimum") {
        size_t const      n   = 6; // 1296 elements
        auto              TEI = create_random_tensor<double>("TEI", n, n, n, n);
        auto              D   = create_random_tensor<double>("D", n, n);
        Tensor<double, 2> K("K", n, n);
        auto const        K_ref      = reference_einsum("ij <- ikjl ; kl", -1.0, TEI, D);
        pg::last_contraction_route() = "none";
        einsum(0.0, Indices{i, j}, &K, -1.0, Indices{i, k, j, l}, TEI, Indices{k, l}, D);
        REQUIRE(std::string(pg::last_contraction_route()) != "stream");
        require_tensors_close(K, K_ref);
    }
}

// A transposed GEMV row longer than the kernel's register-blocked width goes through L2 in chunks,
// four rows at a time: 70000 elements cross the chunk (256 KB, 65536 floats or 32768 doubles), seven
// rows leave three after the blocks of four, and 70000 is not a multiple of any register width, so
// the lane tail runs too.
TEMPLATE_TEST_CASE("stream_contract - long transposed-GEMV rows, blocked four at a time", "[PackedGemm][Stream]", float, double) {
    int64_t const       n = 70000, m = 7;
    auto const          s = random_values<TestType>(static_cast<size_t>(n * m), 4);
    auto const          w = random_values<TestType>(static_cast<size_t>(m), 5);
    auto                c = random_values<TestType>(static_cast<size_t>(n), 6);
    std::vector<double> expected(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        double sum = 0;
        for (int64_t r = 0; r < m; r++) {
            sum += static_cast<double>(s[i + n * r]) * static_cast<double>(w[r]);
        }
        expected[i] = -0.5 * static_cast<double>(c[i]) + 1.5 * sum;
    }
    pg::StreamTerm<TestType> term{.c        = c.data(),
                                  .c_layout = column_major({n}),
                                  .w        = w.data(),
                                  .w_layout = column_major({m}),
                                  .c_axis   = {0, -1},
                                  .w_axis   = {-1, 0},
                                  .alpha    = TestType{1.5},
                                  .c_pf     = TestType{-0.5}};
    pg::stream_contract<TestType>(s.data(), column_major({n, m}), {term}, {});
    for (int64_t i = 0; i < n; i++) {
        REQUIRE_THAT(static_cast<double>(c[i]), Catch::Matchers::WithinAbs(expected[i], 1e-4));
    }
}

// J(i,j) = S(i,j,k,l) W(k,l): (i, j) are contiguous in S and in J, and (k, l) in S and in W, so the
// walk merges them into one long row per (k, l) slice. With every other column of a wider J the
// output is not contiguous, so the output axes must not merge; both must match the loop.
TEST_CASE("stream_contract - contiguous axes merge only where every operand allows", "[PackedGemm][Stream]") {
    int64_t const n = 12;
    auto const    s = random_values<double>(static_cast<size_t>(n * n * n * n), 7);
    auto const    w = random_values<double>(static_cast<size_t>(n * n), 8);
    for (int64_t const col_stride : {n, 2 * n}) {
        INFO("J column stride " << col_stride);
        std::vector<double> c(static_cast<size_t>(n * col_stride), 3.0), expected = c;
        for (int64_t j = 0; j < n; j++) {
            for (int64_t i = 0; i < n; i++) {
                double sum = 0;
                for (int64_t l = 0; l < n; l++) {
                    for (int64_t k = 0; k < n; k++) {
                        sum += s[i + n * (j + n * (k + n * l))] * w[k + n * l];
                    }
                }
                expected[i + col_stride * j] = 2.0 * sum;
            }
        }
        pg::StreamTerm<double> term{.c        = c.data(),
                                    .c_layout = pg::StreamLayout{.dims = {n, n}, .strides = {1, col_stride}},
                                    .w        = w.data(),
                                    .w_layout = column_major({n, n}),
                                    .c_axis   = {0, 1, -1, -1},
                                    .w_axis   = {-1, -1, 0, 1},
                                    .alpha    = 2.0,
                                    .c_pf     = 0.0};
        pg::stream_contract<double>(s.data(), column_major({n, n, n, n}), {term}, {0, 1});
        for (size_t e = 0; e < c.size(); e++) {
            REQUIRE_THAT(c[e], Catch::Matchers::WithinAbs(expected[e], 1e-10));
        }
    }
}

// A contiguous GEMV goes to the vendor's gemv, unless nothing can give that gemv threads: then, with
// threads to use, it streams. On the M4, Accelerate's gemv ran on one core at any thread count and the
// stream read the same 800 MB operand 1.6x faster on ten. OpenBLAS (threads through OpenMP) and MKL (a
// per-thread count) keep their gemv.
TEST_CASE("Stream route - a large GEMV streams only where the vendor's cannot be threaded", "[PackedGemm][Stream]") {
    size_t const      n   = 24; // 331776 elements in the supplying operand, past the stream-GEMV minimum
    auto              TEI = create_random_tensor<double>("TEI", n, n, n, n);
    auto              D   = create_random_tensor<double>("D", n, n);
    Tensor<double, 2> J("J", n, n);
    auto const        J_ref = reference_einsum("ij <- ijkl ; kl", 2.0, TEI, D);

    pg::last_contraction_route() = "none";
    einsum(0.0, Indices{i, j}, &J, 2.0, Indices{i, j, k, l}, TEI, Indices{k, l}, D);

#ifdef _OPENMP
    bool const ungoverned = omp_get_max_threads() > 1 && !einsums::blas::threads_with_openmp() && !einsums::blas::has_per_thread_control();
#else
    bool const ungoverned = false;
#endif
    CHECK((std::string(pg::last_contraction_route()) == "stream") == ungoverned);
    require_tensors_close(J, J_ref);
}
