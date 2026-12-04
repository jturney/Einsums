//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <complex>
#include <limits>

#include <Einsums/Testing.hpp>

using einsums::Tensor;
using einsums::TensorView;
using einsums::testing::bytes_of;
using einsums::testing::close_to;
using einsums::testing::compare_tensors;
using einsums::testing::reference_einsum;
using einsums::testing::require_tensors_close;

namespace {

Tensor<double, 2> filled(size_t rows, size_t cols, double base) {
    Tensor<double, 2> t("t", rows, cols);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            t(i, j) = base + static_cast<double>(10 * i + j);
        }
    }
    return t;
}

} // namespace

TEST_CASE("compare_tensors - identical tensors are close", "[testing][compare]") {
    auto const a = filled(3, 4, 1.0);
    auto const b = filled(3, 4, 1.0);

    auto const result = compare_tensors(a, b, {.rtol = 0, .atol = 0});
    CHECK(result.close());
    CHECK(result.checked == 12);
    require_tensors_close(a, b, {.rtol = 0, .atol = 0});
}

TEST_CASE("compare_tensors - applies atol + rtol * |want|", "[testing][compare]") {
    auto       want = filled(2, 2, 100.0);
    auto const got  = filled(2, 2, 100.0);
    want(1, 1) += 1e-9; // |diff| 1e-9 at a value near 111

    CHECK_FALSE(compare_tensors(got, want, {.rtol = 1e-12, .atol = 0}).close());
    CHECK(compare_tensors(got, want, {.rtol = 1e-10, .atol = 0}).close());
    CHECK(compare_tensors(got, want, {.rtol = 0, .atol = 1e-8}).close());

    SECTION("near zero only the absolute term can pass") {
        Tensor<double, 1> zero("zero", 1), tiny("tiny", 1);
        zero(0) = 0.0;
        tiny(0) = 1e-13;
        CHECK_FALSE(compare_tensors(tiny, zero, {.rtol = 1e-6, .atol = 0}).close());
        CHECK(compare_tensors(tiny, zero, {.rtol = 0, .atol = 1e-12}).close());
    }
}

TEST_CASE("compare_tensors - a NaN is never close", "[testing][compare]") {
    auto const want = filled(2, 3, 0.0);
    auto       got  = filled(2, 3, 0.0);
    got(0, 2)       = std::numeric_limits<double>::quiet_NaN();

    auto const result = compare_tensors(got, want, {.rtol = 1e300, .atol = 1e300});
    CHECK_FALSE(result.close());
    CHECK(result.failures == 1);
}

TEST_CASE("compare_tensors - names the first element out of tolerance", "[testing][compare]") {
    auto const want = filled(3, 4, 0.0);
    auto       got  = filled(3, 4, 0.0);
    got(1, 2) += 1.0;
    got(2, 3) += 1.0;

    auto const result = compare_tensors(got, want, {.rtol = 0, .atol = 1e-12});
    CHECK(result.failures == 2);
    CHECK_THAT(result.describe(), Catch::Matchers::ContainsSubstring("2 of 12 elements out of tolerance"));
    CHECK_THAT(result.describe(), Catch::Matchers::ContainsSubstring("index (1, 2)"));
}

TEST_CASE("compare_tensors - different extents are a mismatch, not a comparison", "[testing][compare]") {
    auto const a = filled(3, 4, 0.0);
    auto const b = filled(4, 3, 0.0);

    auto const result = compare_tensors(a, b, {.rtol = 1, .atol = 1});
    CHECK_FALSE(result.close());
    CHECK(result.checked == 0);
    CHECK_THAT(result.describe(), Catch::Matchers::ContainsSubstring("got extents (3, 4) but want (4, 3)"));
}

TEST_CASE("compare_tensors - complex values compare by magnitude", "[testing][compare]") {
    Tensor<std::complex<double>, 1> want("want", 2), got("got", 2);
    want(0) = {1.0, 1.0};
    want(1) = {-2.0, 0.5};
    got(0)  = {1.0, 1.0 + 3e-12};
    got(1)  = {-2.0, 0.5};

    CHECK(compare_tensors(got, want, {.rtol = 0, .atol = 5e-12}).close());
    CHECK_FALSE(compare_tensors(got, want, {.rtol = 0, .atol = 1e-12}).close());
}

TEST_CASE("compare_tensors and bytes_of - a view is walked by its strides", "[testing][compare]") {
    auto const                  parent = filled(5, 6, 0.0);
    TensorView<double, 2> const view{parent, einsums::Dim<2>{2, 3}, einsums::Offset<2>{1, 2}};
    Tensor<double, 2>           packed("packed", 2, 3);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            packed(i, j) = parent(i + 1, j + 2);
        }
    }

    CHECK(compare_tensors(view, packed, {.rtol = 0, .atol = 0}).close());
    CHECK(bytes_of(view) == bytes_of(packed));
}

TEST_CASE("bytes_of - tells -0.0 from 0.0", "[testing][compare]") {
    Tensor<double, 1> a("a", 1), b("b", 1);
    a(0) = 0.0;
    b(0) = -0.0;

    CHECK(compare_tensors(a, b, {.rtol = 0, .atol = 0}).close());
    CHECK(bytes_of(a) != bytes_of(b));
}

namespace {

// x . y = 1 + 3e-8 - 1, with every y one. Summed left to right in float, 1 + 3e-8 rounds to 1 (3e-8 is
// under half a float ulp of 1) and the sum comes to exactly 0: correct float arithmetic, and a 100%
// relative error against the true 3e-8.
struct CancellingDot {
    Tensor<float, 1> x{"x", 3};
    Tensor<float, 1> y{"y", 3};
    CancellingDot() {
        x(0) = 1.0f;
        x(1) = 3e-8f;
        x(2) = -1.0f;
        y(0) = y(1) = y(2) = 1.0f;
    }
    [[nodiscard]] Tensor<float, 1> sum_left_to_right(int count) const {
        Tensor<float, 1> out("out", 1);
        float            s = 0.0f;
        for (int k = 0; k < count; ++k) {
            s += x(k) * y(k);
        }
        out(0) = s;
        return out;
    }
};

} // namespace

TEST_CASE("compare_tensors against a reference - a sum that cancels is held to its terms, not its result", "[testing][compare]") {
    CancellingDot const dot;
    auto const          ref = reference_einsum(" <- i ; i", dot.x, dot.y);
    auto const          got = dot.sum_left_to_right(3);
    REQUIRE(got(0) == 0.0f);

    // A relative tolerance of any size short of 100% rejects the correct float answer.
    Tensor<double, 1> want("want", 1);
    want(0) = ref.impl().data()[0];
    CHECK_FALSE(compare_tensors(got, want, {.rtol = 0.5, .atol = 0}).close());

    // The bound comes from the terms, which are of order one.
    CHECK(compare_tensors(got, ref).close());
    CHECK_THAT(got, close_to(ref));
}

TEST_CASE("compare_tensors against a reference - a dropped term is far outside the bound", "[testing][compare]") {
    CancellingDot const dot;
    auto const          ref     = reference_einsum(" <- i ; i", dot.x, dot.y);
    auto const          dropped = dot.sum_left_to_right(2); // leaves out the -1

    auto const comparison = compare_tensors(dropped, ref);
    CHECK_FALSE(comparison.close());
    CHECK(comparison.failures == 1);
    CHECK_THAT(comparison.describe(), Catch::Matchers::ContainsSubstring("terms of total magnitude"));
    CHECK_THAT(dropped, !close_to(ref));
}

TEST_CASE("compare_tensors against a reference - the bound is the tested type's", "[testing][compare]") {
    // One reference, two results holding the same float-rounded value. Rounding to float is within
    // a float computation's bound and far outside a double computation's.
    Tensor<double, 1> a("a", 1), b("b", 1);
    a(0)           = 1.0 / 3.0;
    b(0)           = 1.0;
    auto const ref = reference_einsum("i <- i ; i", a, b);

    Tensor<float, 1>  as_float("f", 1);
    Tensor<double, 1> as_double("d", 1);
    as_float(0)  = static_cast<float>(1.0 / 3.0);
    as_double(0) = static_cast<double>(as_float(0));

    CHECK(compare_tensors(as_float, ref).close());
    CHECK_FALSE(compare_tensors(as_double, ref).close());
}

TEST_CASE("compare_tensors against a reference - extents must agree, and a scalar matches one element", "[testing][compare]") {
    auto const ref = reference_einsum("ij <- ik ; kj", filled(2, 3, 1.0), filled(3, 4, 1.0));
    CHECK_FALSE(compare_tensors(filled(4, 2, 0.0), ref).shape_mismatch.empty());

    CancellingDot const dot;
    auto const          scalar = reference_einsum(" <- i ; i", dot.x, dot.y);
    Tensor<float, 1>    one("one", 1);
    one(0) = 0.0f;
    CHECK(compare_tensors(one, scalar).close());
}

TEST_CASE("compare_tensors against a reference - a scalar result", "[testing][compare]") {
    CancellingDot const dot;
    auto const          ref = reference_einsum(" <- i ; i", dot.x, dot.y);
    CHECK(compare_tensors(0.0f, ref).close());
    CHECK_THAT(0.0f, close_to(ref));
    CHECK_FALSE(compare_tensors(1.0f, ref).close()); // the dropped -1
    auto const matrix = reference_einsum("ij <- ik ; kj", filled(2, 3, 1.0), filled(3, 4, 1.0));
    CHECK_FALSE(compare_tensors(0.0, matrix).shape_mismatch.empty());
}

TEST_CASE("compare_tensors against a reference - the arithmetic type bounds a wider result", "[testing][compare]") {
    // 1e8 plus 63 ones summed in float and stored in double: float's spacing at 1e8 is 8, so every
    // one is lost. The double bound refuses that result and the float bound accepts it.
    Tensor<double, 2> x("x", 1, 64), y("y", 64, 1);
    for (size_t k = 0; k < 64; ++k) {
        x(0, k) = 1.0;
        y(k, 0) = k == 0 ? 1.0e8 : 1.0;
    }
    auto const ref  = reference_einsum("ij <- ik ; kj", x, y);
    float      sumf = 0.0F;
    for (size_t k = 0; k < 64; ++k) {
        sumf += static_cast<float>(y(k, 0));
    }
    Tensor<double, 2> got("got", 1, 1);
    got(0, 0) = static_cast<double>(sumf);
    CHECK_FALSE(compare_tensors(got, ref).close());
    CHECK(compare_tensors<float>(got, ref).close());
}
