//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file TensorCompare.hpp
/// @brief Element-wise comparison of whole tensors for tests.
///
/// Kept out of Testing.hpp so a test that never compares tensors does not pay for TensorImpl.

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

EINSUMS_NAMESPACE_BEGIN(testing)

/**
 * @brief How far a value may be from its reference: numpy.isclose's rule.
 *
 * An element passes when ``|got - want| <= atol + rtol * |want|``. Both fields are named at every
 * call site, so the two numbers cannot be swapped unnoticed:
 * ``{.rtol = 1e-12, .atol = 1e-12}`` for a bound relative to the value that still holds near zero,
 * ``{.rtol = 0, .atol = 1e-11}`` for a purely absolute one.
 */
struct Tolerance {
    double rtol;
    double atol;
};

/// What @ref compare_tensors found. Converts to true when the tensors are close.
struct TensorComparison {
    /// Empty when the ranks and extents agree; otherwise how they differ, and no element was checked.
    std::string shape_mismatch;
    /// Elements outside their bound, NaN included.
    std::size_t failures{0};
    std::size_t checked{0};
    /// The first element outside its bound: its index, both values and the bound it missed.
    std::string first_failure;

    [[nodiscard]] bool close() const { return shape_mismatch.empty() && failures == 0; }
    explicit           operator bool() const { return close(); }

    [[nodiscard]] std::string describe() const {
        if (!shape_mismatch.empty()) {
            return shape_mismatch;
        }
        if (failures == 0) {
            return fmt::format("all {} elements within tolerance", checked);
        }
        return fmt::format("{} of {} elements out of tolerance; the first {}", failures, checked, first_failure);
    }
};

namespace detail {

/// Visit every element of a TensorImpl in logical, column-major index order, giving its flat
/// position in that order, its index and the element. Walks the strides, so a view is visited
/// correctly.
template <typename T, typename F>
void for_each_element(einsums::detail::TensorImpl<T> const &t, F &&visit) {
    std::size_t const        rank = t.rank();
    std::size_t const        n    = t.size();
    std::vector<std::size_t> index(rank, 0);
    for (std::size_t flat = 0; flat < n; ++flat) {
        std::ptrdiff_t offset = 0;
        for (std::size_t d = 0; d < rank; ++d) {
            offset += static_cast<std::ptrdiff_t>(index[d]) * static_cast<std::ptrdiff_t>(t.stride(static_cast<int>(d)));
        }
        visit(flat, index, t.data()[offset]);
        for (std::size_t d = 0; d < rank; ++d) {
            if (++index[d] < t.dim(static_cast<int>(d))) {
                break;
            }
            index[d] = 0;
        }
    }
}

/// A value widened for comparison: complex<double> if complex, else double.
template <typename T>
auto widen(T value) {
    if constexpr (IsComplexV<T>) {
        return std::complex<double>(value);
    } else {
        return static_cast<double>(value);
    }
}

} // namespace detail

/// Compare @p got against @p want element by element, without asserting. See @ref require_tensors_close.
template <typename TG, typename TW>
TensorComparison compare_tensors(einsums::detail::TensorImpl<TG> const &got, einsums::detail::TensorImpl<TW> const &want, Tolerance tol) {
    TensorComparison result;
    bool             same_shape = got.rank() == want.rank();
    for (std::size_t d = 0; same_shape && d < got.rank(); ++d) {
        same_shape = got.dim(static_cast<int>(d)) == want.dim(static_cast<int>(d));
    }
    if (!same_shape) {
        result.shape_mismatch = fmt::format("got extents ({}) but want ({})", fmt::join(got.dims(), ", "), fmt::join(want.dims(), ", "));
        return result;
    }

    std::vector<decltype(detail::widen(TW{}))> expected;
    expected.reserve(want.size());
    detail::for_each_element(want, [&](std::size_t, auto const &, TW const &w) { expected.push_back(detail::widen(w)); });

    detail::for_each_element(got, [&](std::size_t flat, std::vector<std::size_t> const &index, TG const &g) {
        auto const   w     = expected[flat];
        double const diff  = std::abs(detail::widen(g) - w);
        double const bound = tol.atol + tol.rtol * std::abs(w);
        ++result.checked;
        if (!(diff <= bound)) { // written this way round so a NaN on either side fails
            if (result.failures++ == 0) {
                result.first_failure = fmt::format("is at index ({}): got {} want {}, |diff| {:.3e} > bound {:.3e}", fmt::join(index, ", "),
                                                   detail::widen(g), w, diff, bound);
            }
        }
    });
    return result;
}

/**
 * @brief Require @p got to have @p wants extents and every element within @p tol of it.
 *
 * One assertion for the whole tensor, whose message names the first element out of tolerance and
 * how many missed, rather than one assertion per element.
 */
template <typename TG, typename TW>
void require_tensors_close(einsums::detail::TensorImpl<TG> const &got, einsums::detail::TensorImpl<TW> const &want, Tolerance tol) {
    auto const comparison = compare_tensors(got, want, tol);
    INFO(comparison.describe());
    REQUIRE(comparison.close());
}

/// @ref compare_tensors for any tensor types that expose their TensorImpl through ``impl()``.
template <typename GotType, typename WantType>
    requires requires(GotType const &g, WantType const &w) {
        g.impl();
        w.impl();
    }
TensorComparison compare_tensors(GotType const &got, WantType const &want, Tolerance tol) {
    return compare_tensors(got.impl(), want.impl(), tol);
}

/// @ref require_tensors_close for any tensor types that expose their TensorImpl through ``impl()``.
template <typename GotType, typename WantType>
    requires requires(GotType const &g, WantType const &w) {
        g.impl();
        w.impl();
    }
void require_tensors_close(GotType const &got, WantType const &want, Tolerance tol) {
    require_tensors_close(got.impl(), want.impl(), tol);
}

/**
 * @brief The most a correct computation of an element may differ from its reference.
 *
 * ``c (K + 2) u M``, from the reference's term count K and term magnitude M, with u the unit
 * roundoff of the type under test: the rounding of a K-term sum in that type, of the oracle's own
 * sum, and of storing the result. c is 2 for real types and 4 for complex ones, whose multiply-add
 * rounds more. The smallest normal number per term keeps an element whose terms underflow from
 * demanding exactness.
 */
template <typename TG>
double reference_bound(std::size_t terms, double magnitude) {
    using R             = RemoveComplexT<TG>;
    double const u      = static_cast<double>(std::numeric_limits<R>::epsilon()) / 2.0;
    double const c      = IsComplexV<TG> ? 4.0 : 2.0;
    double const rounds = static_cast<double>(terms) + 2.0;
    return c * rounds * u * magnitude + rounds * static_cast<double>(std::numeric_limits<R>::min());
}

namespace detail {
/// The type whose rounding bounds a result of type @p TG computed in @p Arith: the coarser of the
/// two, complex when either is. ``void`` for @p Arith means the result's own type.
template <typename TG, typename Arith>
struct BoundType {
    using RG   = RemoveComplexT<TG>;
    using RA   = RemoveComplexT<Arith>;
    using Real = std::conditional_t<(std::numeric_limits<RA>::epsilon() > std::numeric_limits<RG>::epsilon()), RA, RG>;
    using type = std::conditional_t<IsComplexV<TG> || IsComplexV<Arith>, std::complex<Real>, Real>;
};
template <typename TG>
struct BoundType<TG, void> {
    using type = TG;
};
} // namespace detail

/**
 * @brief Compare @p got against an oracle's result, each element to the bound its own terms allow.
 *
 * The bound is @ref reference_bound for @p got's element type, so one reference serves every dtype
 * and an element whose terms cancel is held to what its terms allow rather than to its own size.
 * When the code under test does its arithmetic in a coarser type than it stores, as a mixed-precision
 * contraction of two float operands into a double does, name that type as @p Arith; the bound is
 * then the coarser type's. A reference with no output index (rank 0) matches a @p got of one
 * element of any rank.
 */
template <typename Arith = void, typename TG, typename W>
TensorComparison compare_tensors(einsums::detail::TensorImpl<TG> const &got, ReferenceResult<W> const &want) {
    using BoundT = typename detail::BoundType<TG, Arith>::type;
    TensorComparison result;
    auto const      &want_dims = want.dims();
    std::size_t      want_size = 1;
    for (std::size_t const d : want_dims) {
        want_size *= d;
    }
    // A scalar on either side matches one element on the other, whatever its rank.
    bool const same_shape =
        (want.rank() == 0 || got.rank() == 0) ? got.size() == 1 && want_size == 1 : std::ranges::equal(got.dims(), want_dims);
    if (!same_shape) {
        result.shape_mismatch = fmt::format("got extents ({}) but want ({})", fmt::join(got.dims(), ", "), fmt::join(want_dims, ", "));
        return result;
    }

    auto const    values     = want.impl();
    auto const    magnitudes = want.magnitude();
    W const      *value      = values.data();
    double const *magnitude  = magnitudes.data();
    detail::for_each_element(got, [&](std::size_t flat, std::vector<std::size_t> const &index, TG const &g) {
        // Both are column-major, so the reference's storage is in for_each_element's order.
        auto const   w     = detail::widen(value[flat]);
        double const diff  = std::abs(detail::widen(g) - w);
        double const bound = reference_bound<BoundT>(want.terms(), magnitude[flat]);
        ++result.checked;
        if (!(diff <= bound)) { // written this way round so a NaN on either side fails
            if (result.failures++ == 0) {
                result.first_failure =
                    fmt::format("is at index ({}): got {} want {}, |diff| {:.3e} > bound {:.3e} ({} terms of total magnitude {:.3e})",
                                fmt::join(index, ", "), detail::widen(g), w, diff, bound, want.terms(), magnitude[flat]);
            }
        }
    });
    return result;
}

/// A reference carries its own bound; comparing it with a hand-picked tolerance is refused.
template <typename GotType, typename W>
TensorComparison compare_tensors(GotType const &got, ReferenceResult<W> const &want, Tolerance tol) = delete;
/// A reference carries its own bound; comparing it with a hand-picked tolerance is refused.
template <typename GotType, typename W>
void require_tensors_close(GotType const &got, ReferenceResult<W> const &want, Tolerance tol) = delete;

/// @ref compare_tensors against a reference for any tensor type that exposes its TensorImpl through ``impl()``.
template <typename Arith = void, typename GotType, typename W>
    requires requires(GotType const &g) { g.impl(); }
TensorComparison compare_tensors(GotType const &got, ReferenceResult<W> const &want) {
    return compare_tensors<Arith>(got.impl(), want);
}

/// @ref compare_tensors for a scalar result, such as an energy or a dot product, against a one-element reference.
template <typename S, typename W>
    requires(std::is_arithmetic_v<S> || IsComplexV<S>)
TensorComparison compare_tensors(S got, ReferenceResult<W> const &want) {
    einsums::detail::TensorImpl<S> const view(&got, std::vector<std::size_t>{}, false);
    return compare_tensors(view, want);
}

/// Require @p got to match the oracle's result within the bound its terms allow. See @ref compare_tensors.
template <typename Arith = void, typename TG, typename W>
void require_tensors_close(einsums::detail::TensorImpl<TG> const &got, ReferenceResult<W> const &want) {
    auto const comparison = compare_tensors<Arith>(got, want);
    INFO(comparison.describe());
    REQUIRE(comparison.close());
}

/// @ref require_tensors_close for any tensor type that exposes its TensorImpl through ``impl()``.
template <typename Arith = void, typename GotType, typename W>
    requires requires(GotType const &g) { g.impl(); }
void require_tensors_close(GotType const &got, ReferenceResult<W> const &want) {
    require_tensors_close<Arith>(got.impl(), want);
}

/**
 * @brief Catch2 matcher form of @ref compare_tensors against a reference.
 *
 * ``CHECK_THAT(C, close_to(reference_einsum("ij <- ik ; kj", A, B)))``. The description names the
 * first element out of bound, so the failure message says where and by how much.
 */
template <typename W>
class CloseToReferenceMatcher : public Catch::Matchers::MatcherGenericBase {
  public:
    explicit CloseToReferenceMatcher(ReferenceResult<W> want) : _want(std::move(want)) {}

    template <typename GotType>
        requires requires(GotType const &g) { g.impl(); }
    bool match(GotType const &got) const {
        _last = compare_tensors(got.impl(), _want);
        return _last.close();
    }

    /// A scalar result against a one-element reference.
    template <typename S>
        requires(std::is_arithmetic_v<S> || IsComplexV<S>)
    bool match(S got) const {
        _last = compare_tensors(got, _want);
        return _last.close();
    }

  private:
    std::string describe() const override { return "is within the reference's rounding bound: " + _last.describe(); }

    ReferenceResult<W>       _want;
    mutable TensorComparison _last;
};

/// See @ref CloseToReferenceMatcher.
template <typename W>
CloseToReferenceMatcher<W> close_to(ReferenceResult<W> want) {
    return CloseToReferenceMatcher<W>(std::move(want));
}

/**
 * @brief A tensor's element bytes, in logical index order, for a bit-identity comparison.
 *
 * Walks the strides, so a view gives its own elements rather than whatever lies after its first
 * one in memory. Two tensors compare equal exactly when every element is bitwise identical, which
 * tells -0.0 from 0.0 and one NaN payload from another where ``==`` would not.
 */
template <typename T>
std::vector<unsigned char> bytes_of(einsums::detail::TensorImpl<T> const &t) {
    std::vector<unsigned char> out(t.size() * sizeof(T));
    detail::for_each_element(
        t, [&](std::size_t flat, auto const &, T const &value) { std::memcpy(out.data() + flat * sizeof(T), &value, sizeof(T)); });
    return out;
}

/// @ref bytes_of for any tensor type that exposes its TensorImpl through ``impl()``.
template <typename TensorType>
    requires requires(TensorType const &t) { t.impl(); }
std::vector<unsigned char> bytes_of(TensorType const &t) {
    return bytes_of(t.impl());
}

EINSUMS_NAMESPACE_END(testing)
