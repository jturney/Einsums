//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The reference einsum is only worth trusting if it is checked by something other than itself.
// Two checks here: small cases worked by hand, and agreement with the templated einsum engine on
// every spec class the Python fuzzers draw, while that engine still exists to agree with.

#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorAlgebra.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

#include <Einsums/Testing.hpp>

using einsums::testing::parse_reference_spec;
using einsums::testing::reference_einsum;
using einsums::testing::reference_permute;

namespace {

template <typename T>
T prefactor(double re, double im) {
    if constexpr (einsums::IsComplexV<T>) {
        return T{static_cast<typename T::value_type>(re), static_cast<typename T::value_type>(im)};
    } else {
        return static_cast<T>(re);
    }
}

/// Run the templated engine and the reference on the same operands and prefactors, and compare.
template <typename T, bool ConjA = false, typename CIdx, typename CT, typename AIdx, typename AT, typename BIdx, typename BT>
void agree(std::string_view spec, CIdx const &c_idx, CT C, AIdx const &a_idx, AT const &A, BIdx const &b_idx, BT const &B) {
    CAPTURE(spec);
    T const    c_pf     = prefactor<T>(0.5, 0.25);
    T const    ab_pf    = prefactor<T>(1.5, -0.75);
    auto const expected = reference_einsum(spec, c_pf, C, ab_pf, A, B, ConjA, false); // from C before the engine writes it
    einsums::tensor_algebra::einsum<ConjA, false>(c_pf, c_idx, &C, ab_pf, a_idx, A, b_idx, B);
    CHECK_THAT(C, einsums::testing::close_to(expected));
}

} // namespace

// ── The grammar and the contract ────────────────────────────────────────────

TEST_CASE("reference einsum - spec grammar", "[Testing][ReferenceEinsum]") {
    auto const left = parse_reference_spec("ij <- ik ; kj");
    CHECK(left.c == std::vector<std::string>{"i", "j"});
    CHECK(left.a == std::vector<std::string>{"i", "k"});
    CHECK(left.b == std::vector<std::string>{"k", "j"});

    auto const right = parse_reference_spec("ik;kj->ij");
    CHECK(right.c == left.c);
    CHECK(right.a == left.a);
    CHECK(right.b == left.b);

    auto const multi = parse_reference_spec("mu,nu <- mu,rho ; rho,nu");
    CHECK(multi.c == std::vector<std::string>{"mu", "nu"});
    CHECK(multi.a == std::vector<std::string>{"mu", "rho"});

    CHECK(parse_reference_spec(" <- i ; i").c.empty());

    CHECK_THROWS_AS(parse_reference_spec("ij ik kj"), std::invalid_argument);            // no arrow
    CHECK_THROWS_AS(parse_reference_spec("ij <- ik"), std::invalid_argument);            // one input
    CHECK_THROWS_AS(parse_reference_spec("ij <- ik ; kl ; lj"), std::invalid_argument);  // three inputs
    CHECK_THROWS_AS(parse_reference_spec("ij <- conj(ik) ; kj"), std::invalid_argument); // operators are not grammar
    CHECK_THROWS_AS(parse_reference_spec("i,,j <- ik ; kj"), std::invalid_argument);     // empty name
}

TEST_CASE("reference einsum - operands must match the spec", "[Testing][ReferenceEinsum]") {
    auto A  = einsums::create_random_tensor<double>("A", 3, 4);
    auto B  = einsums::create_random_tensor<double>("B", 4, 5);
    auto C0 = einsums::create_zero_tensor<double>("C0", 3, 4);

    CHECK_THROWS_AS(reference_einsum("ij <- ikl ; kj", A, B), einsums::RankError);
    CHECK_THROWS_AS(reference_einsum("ij <- ik ; jk", A, B), einsums::DimensionError);               // k is 4 in A, 5 in B
    CHECK_THROWS_AS(reference_einsum("iq <- ik ; kj", A, B), std::invalid_argument);                 // q is in neither input
    CHECK_THROWS_AS(reference_einsum("ij <- ik ; kj", 1.0, C0, 1.0, A, B), einsums::DimensionError); // C0 is 3x4, C is 3x5
}

// ── Worked by hand ──────────────────────────────────────────────────────────

namespace {

/// A 2x2 tensor from its rows.
einsums::Tensor<double, 2> matrix(double a00, double a01, double a10, double a11) {
    auto M  = einsums::create_zero_tensor<double>("M", 2, 2);
    M(0, 0) = a00;
    M(0, 1) = a01;
    M(1, 0) = a10;
    M(1, 1) = a11;
    return M;
}

einsums::Tensor<double, 1> vector(std::initializer_list<double> values) {
    auto   v = einsums::create_zero_tensor<double>("v", values.size());
    size_t n = 0;
    for (double x : values)
        v(n++) = x;
    return v;
}

} // namespace

TEST_CASE("reference einsum - small cases worked by hand", "[Testing][ReferenceEinsum]") {
    auto const A = matrix(1, 2, 3, 4);

    SECTION("a matrix product, in every spelling of the spec") {
        auto const B = matrix(5, 6, 7, 8);
        for (auto spec : {"ij <- ik ; kj", "ik;kj->ij", "p,q <- p,r ; r,q"}) {
            CAPTURE(spec);
            auto const C = reference_einsum(spec, A, B).to_tensor<einsums::Tensor<double, 2>>("C");
            CHECK(C(0, 0) == 19);
            CHECK(C(0, 1) == 22);
            CHECK(C(1, 0) == 43);
            CHECK(C(1, 1) == 50);
        }
    }

    SECTION("a repeated letter takes the diagonal") {
        auto const b = vector({10, 100});
        auto const C = reference_einsum("i <- ii ; i", A, b).to_tensor<einsums::Tensor<double, 1>>("C");
        CHECK(C(0) == 10);  // A(0,0) * b(0)
        CHECK(C(1) == 400); // A(1,1) * b(1)
    }

    SECTION("a letter in one input alone is summed over that input") {
        auto const b = vector({10, 100});
        auto const C = reference_einsum("i <- ij ; i", A, b).to_tensor<einsums::Tensor<double, 1>>("C");
        CHECK(C(0) == 30);  // (1 + 2) * 10
        CHECK(C(1) == 700); // (3 + 4) * 100
    }

    SECTION("no output letters gives one element") {
        auto const x = vector({1, 2, 3});
        auto const y = vector({4, 5, 6});
        auto const d = reference_einsum(" <- i ; i", x, y);
        REQUIRE(d.rank() == 0);
        CHECK(d.impl().data()[0] == 32);
    }

    SECTION("an empty sum still scales C, once") {
        auto const E = einsums::create_zero_tensor<double>("E", 2, 0);
        auto const F = einsums::create_zero_tensor<double>("F", 0, 2);
        auto const C = reference_einsum("ij <- ik ; kj", 2.0, matrix(1, 2, 3, 4), 1.0, E, F).to_tensor<einsums::Tensor<double, 2>>("C");
        CHECK(C(0, 0) == 2);
        CHECK(C(1, 1) == 8);
    }

    SECTION("c_pf == 0 ignores C0") {
        auto const C0 = matrix(std::numeric_limits<double>::quiet_NaN(), 0, 0, 0);
        auto const C  = reference_einsum("ij <- ik ; kj", 0.0, C0, 1.0, A, matrix(1, 0, 0, 1)).to_tensor<einsums::Tensor<double, 2>>("C");
        CHECK(C(0, 0) == 1);
    }

    SECTION("a repeated output letter writes the diagonal, after scaling all of C") {
        auto const x = vector({2, 3});
        auto const y = vector({5, 7});
        auto const C = reference_einsum("ii <- i ; i", 10.0, matrix(1, 1, 1, 1), 1.0, x, y).to_tensor<einsums::Tensor<double, 2>>("C");
        CHECK(C(0, 0) == 10 + 2 * 5);
        CHECK(C(1, 1) == 10 + 3 * 7);
        CHECK(C(0, 1) == 10);
        CHECK(C(1, 0) == 10);
    }

    SECTION("conjugation") {
        using Z      = std::complex<double>;
        auto a       = einsums::create_zero_tensor<Z>("a", 1);
        auto b       = einsums::create_zero_tensor<Z>("b", 1);
        a(0)         = Z{1, 2};
        b(0)         = Z{3, 0};
        auto const d = reference_einsum(" <- i ; i", Z{1}, a, b, /*conj_a=*/true);
        CHECK(d.impl().data()[0] == Z{3, -6});
    }
}

// ── Agreement with the templated engine ─────────────────────────────────────

TEMPLATE_TEST_CASE("reference einsum - agrees with the templated engine", "[Testing][ReferenceEinsum]", float, double, std::complex<float>,
                   std::complex<double>) {
    using namespace einsums::index;
    using einsums::create_random_tensor;
    using einsums::Indices;
    using T = TestType;

    SECTION("matrix product") {
        agree<T>("ij <- ik ; kj", Indices{i, j}, create_random_tensor<T>("C", 3, 4), Indices{i, k}, create_random_tensor<T>("A", 3, 5),
                 Indices{k, j}, create_random_tensor<T>("B", 5, 4));
    }
    SECTION("matrix product into a transposed output") {
        agree<T>("ji <- ik ; kj", Indices{j, i}, create_random_tensor<T>("C", 4, 3), Indices{i, k}, create_random_tensor<T>("A", 3, 5),
                 Indices{k, j}, create_random_tensor<T>("B", 5, 4));
    }
    SECTION("matrix product, row-major operands") {
        agree<T>("ij <- ik ; kj", Indices{i, j}, create_random_tensor<T>(true, "C", 3, 4), Indices{i, k},
                 create_random_tensor<T>(true, "A", 3, 5), Indices{k, j}, create_random_tensor<T>(true, "B", 5, 4));
    }
    SECTION("matrix times vector") {
        agree<T>("i <- ij ; j", Indices{i}, create_random_tensor<T>("C", 3), Indices{i, j}, create_random_tensor<T>("A", 3, 4), Indices{j},
                 create_random_tensor<T>("B", 4));
    }
    SECTION("outer product") {
        agree<T>("ij <- i ; j", Indices{i, j}, create_random_tensor<T>("C", 3, 4), Indices{i}, create_random_tensor<T>("A", 3), Indices{j},
                 create_random_tensor<T>("B", 4));
    }
    SECTION("outer product with interleaved output indices") {
        // A's indices are not contiguous in C, the ordering that once broke the outer-product path.
        agree<T>("abc <- ac ; b", Indices{a, b, c}, create_random_tensor<T>("C", 2, 3, 4), Indices{a, c},
                 create_random_tensor<T>("A", 2, 4), Indices{b}, create_random_tensor<T>("B", 3));
    }
    SECTION("elementwise product") {
        agree<T>("ij <- ij ; ij", Indices{i, j}, create_random_tensor<T>("C", 3, 4), Indices{i, j}, create_random_tensor<T>("A", 3, 4),
                 Indices{i, j}, create_random_tensor<T>("B", 3, 4));
    }
    SECTION("rank-4 contraction over two indices") {
        agree<T>("ijmn <- ijkl ; klmn", Indices{i, j, m, n}, create_random_tensor<T>("C", 2, 3, 2, 3), Indices{i, j, k, l},
                 create_random_tensor<T>("A", 2, 3, 4, 2), Indices{k, l, m, n}, create_random_tensor<T>("B", 4, 2, 2, 3));
    }
    SECTION("batched matrix product") {
        agree<T>("bij <- bik ; bkj", Indices{b, i, j}, create_random_tensor<T>("C", 2, 3, 4), Indices{b, i, k},
                 create_random_tensor<T>("A", 2, 3, 5), Indices{b, k, j}, create_random_tensor<T>("B", 2, 5, 4));
    }
    SECTION("a letter summed over one input alone") {
        agree<T>("i <- ij ; i", Indices{i}, create_random_tensor<T>("C", 3), Indices{i, j}, create_random_tensor<T>("A", 3, 4), Indices{i},
                 create_random_tensor<T>("B", 3));
    }
    SECTION("a repeated letter") {
        agree<T>("i <- ii ; i", Indices{i}, create_random_tensor<T>("C", 3), Indices{i, i}, create_random_tensor<T>("A", 3, 3), Indices{i},
                 create_random_tensor<T>("B", 3));
    }
    SECTION("a repeated output letter writes the diagonal") {
        agree<T>("ii <- ijk ; jik", Indices{i, i}, create_random_tensor<T>("C", 3, 3), Indices{i, j, k},
                 create_random_tensor<T>("A", 3, 4, 2), Indices{j, i, k}, create_random_tensor<T>("B", 4, 3, 2));
    }
    SECTION("a repeated output letter at rank 3") {
        agree<T>("iji <- iji ; jij", Indices{i, j, i}, create_random_tensor<T>("C", 3, 4, 3), Indices{i, j, i},
                 create_random_tensor<T>("A", 3, 4, 3), Indices{j, i, j}, create_random_tensor<T>("B", 4, 3, 4));
    }
    SECTION("a zero-extent contraction") {
        agree<T>("ij <- ik ; kj", Indices{i, j}, create_random_tensor<T>("C", 3, 4), Indices{i, k}, create_random_tensor<T>("A", 3, 0),
                 Indices{k, j}, create_random_tensor<T>("B", 0, 4));
    }
    if constexpr (einsums::IsComplexV<T>) {
        SECTION("conjugating A") {
            agree<T, true>("ij <- ik ; kj", Indices{i, j}, create_random_tensor<T>("C", 3, 4), Indices{i, k},
                           create_random_tensor<T>("A", 3, 5), Indices{k, j}, create_random_tensor<T>("B", 5, 4));
        }
    }
}

TEMPLATE_TEST_CASE("reference einsum - agrees with the templated engine on a dot product", "[Testing][ReferenceEinsum]", float, double,
                   std::complex<float>, std::complex<double>) {
    // The templated engine writes a spec with no output letters into a scalar; the reference takes
    // its start from a one-element tensor, which a scalar output accepts as its C0.
    using namespace einsums::index;
    using einsums::Indices;
    using T          = TestType;
    auto const x     = einsums::create_random_tensor<T>("x", 7);
    auto const y     = einsums::create_random_tensor<T>("y", 7);
    T const    c_pf  = prefactor<T>(0.5, 0.25);
    T const    ab_pf = prefactor<T>(1.5, -0.75);

    T    scalar = prefactor<T>(2.0, -1.0);
    auto d      = einsums::create_zero_tensor<T>("d", 1);
    d(0)        = scalar;
    einsums::tensor_algebra::einsum(c_pf, Indices{}, &scalar, ab_pf, Indices{i}, x, Indices{i}, y);
    CHECK_THAT(scalar, einsums::testing::close_to(reference_einsum(" <- i ; i", c_pf, d, ab_pf, x, y)));
}

// ── The reference permute ───────────────────────────────────────────────────

TEST_CASE("reference permute - worked by hand, and its contract", "[Testing][ReferenceEinsum]") {
    auto A  = einsums::create_zero_tensor<double>("A", 2, 3);
    A(0, 0) = 1, A(0, 1) = 2, A(0, 2) = 3;
    A(1, 0) = 4, A(1, 1) = 5, A(1, 2) = 6;

    SECTION("a transpose, in both spellings") {
        for (auto spec : {"ji <- ij", "ij -> ji"}) {
            CAPTURE(spec);
            auto const C = reference_permute(spec, A).to_tensor<einsums::Tensor<double, 2>>("C");
            CHECK(C(0, 1) == 4);
            CHECK(C(2, 0) == 3);
            CHECK(C(1, 1) == 5);
        }
    }

    SECTION("prefactors") {
        auto C0 = einsums::create_zero_tensor<double>("C0", 3, 2);
        C0.set_all(10.0);
        auto const C = reference_permute("ji <- ij", 0.5, C0, 2.0, A).to_tensor<einsums::Tensor<double, 2>>("C");
        CHECK(C(2, 1) == 0.5 * 10.0 + 2.0 * 6.0);
    }

    SECTION("beta == 0 ignores C0") {
        auto C0 = einsums::create_zero_tensor<double>("C0", 3, 2);
        C0.set_all(std::numeric_limits<double>::quiet_NaN());
        auto const C = reference_permute("ji <- ij", 0.0, C0, 1.0, A).to_tensor<einsums::Tensor<double, 2>>("C");
        CHECK(C(0, 0) == 1);
    }

    SECTION("a cyclic rank-3 permutation") {
        auto       T = einsums::create_random_tensor<double>("T", 2, 3, 4);
        auto const C = reference_permute("kij <- ijk", T).to_tensor<einsums::Tensor<double, 3>>("C");
        CHECK(C(3, 1, 2) == T(1, 2, 3));
        CHECK(C(0, 0, 1) == T(0, 1, 0));
    }

    SECTION("an empty operand") {
        auto const E = einsums::create_zero_tensor<double>("E", 0, 3);
        CHECK(reference_permute("ji <- ij", E).dims() == std::vector<size_t>{3, 0});
    }

    SECTION("the contract") {
        auto const C0 = einsums::create_zero_tensor<double>("C0", 3, 2);
        CHECK_THROWS_AS(reference_permute("ji ; ij", A), std::invalid_argument);                  // no arrow
        CHECK_THROWS_AS(reference_permute("jk <- ij", A), std::invalid_argument);                 // k only in C
        CHECK_THROWS_AS(reference_permute("jj <- ij", A), std::invalid_argument);                 // repeated letter
        CHECK_THROWS_AS(reference_permute("ij <- ij", 1.0, C0, 1.0, A), einsums::DimensionError); // C0 is 3x2, C is 2x3
        CHECK_THROWS_AS(reference_permute("jik <- ijk", A), einsums::RankError);                  // three letters, two axes of A
    }
}

TEMPLATE_TEST_CASE("reference permute - agrees with the typed permute", "[Testing][ReferenceEinsum]", float, double, std::complex<float>,
                   std::complex<double>) {
    using namespace einsums::index;
    using einsums::Indices;
    using T          = TestType;
    T const    beta  = prefactor<T>(0.5, 0.25);
    T const    alpha = prefactor<T>(1.5, -0.75);
    bool const rows  = GENERATE(false, true);
    CAPTURE(rows);

    auto       A        = einsums::create_random_tensor<T>(rows, "A", 2, 3, 4);
    auto       C        = einsums::create_random_tensor<T>(rows, "C", 4, 2, 3);
    auto const expected = reference_permute("kij <- ijk", beta, C, alpha, A); // from C before the permute writes it
    einsums::tensor_algebra::permute(beta, Indices{k, i, j}, &C, alpha, Indices{i, j, k}, A);
    CHECK_THAT(C, einsums::testing::close_to(expected));
}

// ── Mixed precision ─────────────────────────────────────────────────────────

namespace {

/// The templated engine against the reference, for operand types that differ. Both read the
/// operands at the promoted type, so they agree to well inside a float's precision.
template <typename TC, typename TA, typename TB>
void agree_mixed() {
    using namespace einsums::index;
    using einsums::Indices;
    auto const A = einsums::create_random_tensor<TA>("A", 4, 5);
    auto const B = einsums::create_random_tensor<TB>("B", 5, 3);
    auto       C = einsums::create_random_tensor<TC>("C", 4, 3);

    // The templated engine takes both prefactors as one type; 0.5 and 1.5 are exact in all four.
    auto const expected = reference_einsum("ij <- ik ; kj", 0.5, C, 1.5, A, B);
    einsums::tensor_algebra::einsum(TC{0.5}, Indices{i, j}, &C, TC{1.5}, Indices{i, k}, A, Indices{k, j}, B);
    // Two floats contract in float even into a double C, so the bound is float's.
    einsums::testing::require_tensors_close<einsums::testing::detail::AccumulatorT<TA, TB>>(C, expected);
}

} // namespace

TEST_CASE("reference einsum - mixed precision agrees with the templated engine", "[Testing][ReferenceEinsum][MixedPrecision]") {
    // The combinations TensorAlgebra's MixedPrecision.cpp exercises.
    SECTION("d <- f * d") {
        agree_mixed<double, float, double>();
    }
    SECTION("d <- f * f") {
        agree_mixed<double, float, float>();
    }
    SECTION("f <- d * d") {
        agree_mixed<float, double, double>();
    }
    SECTION("cd <- cd * d") {
        agree_mixed<std::complex<double>, std::complex<double>, double>();
    }
}

TEST_CASE("reference einsum - complex<float> times double", "[Testing][ReferenceEinsum][MixedPrecision]") {
    // No operator* exists between complex<float> and double, and the templated engine does not
    // compile for the pair. The reference reads both as complex<double>, so it keeps the imaginary
    // part and the double's precision.
    using cf = std::complex<float>;
    using cd = std::complex<double>;
    static_assert(std::is_same_v<einsums::testing::detail::AccumulatorT<cf, double>, cd>);
    static_assert(std::is_same_v<einsums::testing::detail::AccumulatorT<double, cf>, cd>);

    auto a       = einsums::create_zero_tensor<cf>("a", 2);
    auto b       = einsums::create_zero_tensor<double>("b", 2);
    a(0)         = cf{1.0f, 2.0f};
    a(1)         = cf{3.0f, -1.0f};
    b(0)         = 1.0 / 3.0; // not representable in float: a float accumulator would round it
    b(1)         = 2.0;
    auto const c = reference_einsum(" <- i ; i", a, b);
    static_assert(std::is_same_v<typename std::remove_cvref_t<decltype(c)>::ValueType, cd>);
    CHECK(c.impl().data()[0].real() == Catch::Approx(1.0 / 3.0 + 6.0).epsilon(1e-15));
    CHECK(c.impl().data()[0].imag() == Catch::Approx(2.0 / 3.0 - 2.0).epsilon(1e-15));
}

namespace {

// X Y, by three nested loops: the expected values for the reference's own checks, which cannot
// take them from the reference.
einsums::Tensor<double, 2> matmul(einsums::Tensor<double, 2> const &x, einsums::Tensor<double, 2> const &y) {
    auto out = einsums::create_zero_tensor<double>("xy", x.dim(0), y.dim(1));
    for (size_t i = 0; i < x.dim(0); ++i) {
        for (size_t j = 0; j < y.dim(1); ++j) {
            for (size_t k = 0; k < x.dim(1); ++k) {
                out(i, j) += x(i, k) * y(k, j);
            }
        }
    }
    return out;
}

// |X|, element by element, for checking a reference's magnitudes.
template <typename T>
einsums::Tensor<double, 2> absolute(einsums::Tensor<T, 2> const &x) {
    einsums::Tensor<double, 2> out("abs", x.dim(0), x.dim(1));
    for (size_t i = 0; i < x.dim(0); ++i) {
        for (size_t j = 0; j < x.dim(1); ++j) {
            out(i, j) = static_cast<double>(std::abs(x(i, j)));
        }
    }
    return out;
}

template <typename W>
void check_matches(einsums::testing::ReferenceResult<W> const &ref, einsums::Tensor<double, 2> const &value,
                   einsums::Tensor<double, 2> const &magnitude) {
    REQUIRE(ref.dims() == std::vector<size_t>{value.dim(0), value.dim(1)});
    auto const v = ref.impl();
    auto const m = ref.magnitude();
    for (size_t i = 0; i < value.dim(0); ++i) {
        for (size_t j = 0; j < value.dim(1); ++j) {
            CHECK(v.data()[i + j * value.dim(0)] == Catch::Approx(value(i, j)).epsilon(1e-14));
            CHECK(m.data()[i + j * value.dim(0)] == Catch::Approx(magnitude(i, j)).epsilon(1e-14));
        }
    }
}

} // namespace

TEST_CASE("reference einsum - the returning form carries values, magnitudes and term counts", "[Testing][ReferenceEinsum]") {
    constexpr size_t n = 5;
    auto const       A = einsums::create_random_tensor<double>("A", n, n);
    auto const       B = einsums::create_random_tensor<double>("B", n, n);

    SECTION("one contraction") {
        auto const ref = reference_einsum("ij <- ik ; kj", A, B);
        check_matches(ref, matmul(A, B), matmul(absolute(A), absolute(B)));
        CHECK(ref.terms() == n + 1); // n products, one rounding to store
    }

    SECTION("a chain carries magnitudes and adds term counts") {
        auto const first = reference_einsum("ij <- ik ; kj", A, B);
        auto const ref   = reference_einsum("ij <- ik ; kj", first, B);
        check_matches(ref, matmul(matmul(A, B), B), matmul(matmul(absolute(A), absolute(B)), absolute(B)));
        CHECK(ref.terms() == (n + 1) + n + 1);
    }

    SECTION("prefactors and C0") {
        auto const C0    = einsums::create_random_tensor<double>("C0", n, n);
        auto const ref   = reference_einsum("ij <- ik ; kj", -2.0, C0, 3.0, A, B);
        auto       value = matmul(A, B);
        auto       mag   = matmul(absolute(A), absolute(B));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                value(i, j) = -2.0 * C0(i, j) + 3.0 * value(i, j);
                mag(i, j)   = 2.0 * std::abs(C0(i, j)) + 3.0 * mag(i, j);
            }
        }
        check_matches(ref, value, mag);
        CHECK(ref.terms() == n + 1);
    }

    SECTION("the value is formed in double for float operands") {
        auto const Af  = einsums::create_random_tensor<float>("Af", n, n);
        auto const Bf  = einsums::create_random_tensor<float>("Bf", n, n);
        auto const ref = reference_einsum("ij <- ik ; kj", Af, Bf);
        static_assert(std::is_same_v<typename std::remove_cvref_t<decltype(ref)>::ValueType, double>);
    }
}

TEST_CASE("reference permute - the returning form", "[Testing][ReferenceEinsum]") {
    auto const A   = einsums::create_random_tensor<double>("A", 3, 4);
    auto const ref = reference_permute("ji <- ij", A);
    REQUIRE(ref.dims() == std::vector<size_t>{4, 3});
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            CHECK(ref.impl().data()[j + i * 4] == A(i, j));
            CHECK(ref.magnitude().data()[j + i * 4] == std::abs(A(i, j)));
        }
    }
    CHECK(ref.terms() == 2); // one product with the unit, one rounding to store

    auto const C0     = einsums::create_random_tensor<double>("C0", 4, 3);
    auto const scaled = reference_permute("ji <- ij", 0.5, C0, 2.0, A);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            CHECK(scaled.impl().data()[i + j * 4] == Catch::Approx(0.5 * C0(i, j) + 2.0 * A(j, i)).epsilon(1e-15));
        }
    }

    CHECK_THROWS_AS(reference_permute("jj <- ij", A), std::invalid_argument);
    CHECK_THROWS_AS(reference_permute("jk <- ij", A), std::invalid_argument);
}

TEST_CASE("reference einsum - to_tensor materializes the value for use as an input", "[Testing][ReferenceEinsum]") {
    auto const A    = einsums::create_random_tensor<double>("A", 3, 4);
    auto const B    = einsums::create_random_tensor<double>("B", 4, 2);
    auto const ref  = reference_einsum("ij <- ik ; kj", A, B);
    auto const want = ref.impl(); // column-major: (i, j) at i + 3 j

    auto const as_float = ref.to_tensor<einsums::Tensor<float, 2>>("f");
    CHECK(as_float.name() == "f");
    auto const as_runtime = ref.to_tensor<einsums::RuntimeTensor<double>>("r");
    REQUIRE(as_runtime.rank() == 2);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            CHECK(as_float(i, j) == static_cast<float>(want.data()[i + 3 * j]));
            CHECK(as_runtime(i, j) == want.data()[i + 3 * j]);
        }
    }
    CHECK_THROWS_AS((ref.to_tensor<einsums::Tensor<double, 3>>("wrong")), einsums::RankError);
}

TEST_CASE("reference einsum - block keeps each element's value, magnitude and term count", "[Testing][ReferenceEinsum]") {
    auto const A   = einsums::create_random_tensor<double>("A", 5, 4);
    auto const B   = einsums::create_random_tensor<double>("B", 4, 6);
    auto const ref = reference_einsum("ij <- ik ; kj", A, B);

    // Rows [1, 4) and columns [2, 6): both storages are column-major, so (i, j) sits at i + rows * j.
    auto const block = ref.block({1, 2}, {3, 4});
    REQUIRE(block.dims() == std::vector<std::size_t>{3, 4});
    CHECK(block.terms() == ref.terms());
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            size_t const in_block = i + 3 * j;
            size_t const in_full  = (i + 1) + 5 * (j + 2);
            CHECK(block.impl().data()[in_block] == ref.impl().data()[in_full]);
            CHECK(block.magnitude().data()[in_block] == ref.magnitude().data()[in_full]);
        }
    }

    CHECK_THROWS_AS(ref.block({3, 0}, {3, 6}), einsums::DimensionError); // rows [3, 6) of 5
    CHECK_THROWS_AS(ref.block({0}, {5}), einsums::RankError);
}

TEST_CASE("reference einsum - reference_of is a tensor's own values, exact", "[Testing][ReferenceEinsum]") {
    auto x         = einsums::create_zero_tensor<float>("x", 2, 3);
    x(0, 1)        = -2.5f;
    x(1, 2)        = 4.0f;
    auto const ref = einsums::testing::reference_of(x);
    CHECK(ref.terms() == 0);
    REQUIRE(ref.dims() == std::vector<size_t>{2, 3});
    CHECK(ref.impl().data()[0 + 1 * 2] == -2.5);
    CHECK(ref.magnitude().data()[0 + 1 * 2] == 2.5);
    CHECK(ref.impl().data()[1 + 2 * 2] == 4.0);
    // As an operand it adds nothing to the chain but the contraction's own roundings.
    auto const y = einsums::create_random_tensor<double>("y", 3, 2);
    CHECK(reference_einsum("ij <- ik ; kj", ref, y).terms() == 3 + 1);
}

TEST_CASE("reference einsum - reference_accumulated counts each addition", "[testing][reference]") {
    auto const A   = einsums::create_random_tensor<double>("A", 3, 4);
    auto const B   = einsums::create_random_tensor<double>("B", 4, 2);
    auto const AB  = reference_einsum("ij <- ik ; kj", A, B);
    auto const sum = einsums::testing::reference_accumulated(AB, 3);
    // The same as three chained additions onto zero.
    auto chained = einsums::testing::reference_of(einsums::create_zero_tensor<double>("zero", 3, 2));
    for (int n = 0; n < 3; ++n) {
        chained = einsums::testing::reference_permute("ij <- ij", 1.0, chained, 1.0, AB);
    }
    CHECK(sum.terms() == chained.terms());
    for (size_t flat = 0; flat < 6; ++flat) {
        CHECK(sum.impl().data()[flat] == Catch::Approx(chained.impl().data()[flat]));
        CHECK(sum.magnitude().data()[flat] == Catch::Approx(chained.magnitude().data()[flat]));
    }
}
