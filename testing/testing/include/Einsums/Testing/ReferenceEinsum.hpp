//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file ReferenceEinsum.hpp
/// @brief A deliberately naive einsum and permute, for tests to check the real ones against.
///
/// The library has two einsum engines, and a test that compares one of them with the other, or
/// the string engine's eager path with its own graph replay, checks an engine against itself. This
/// is the oracle instead: nested loops over every assignment of the index letters, element access
/// through the strides, no fast paths, no BLAS, and its own spec parser. It shares no code with
/// either engine, so a bug in one of them cannot hide behind the same code here. It is slow on
/// purpose; keep the tensors small.
///
/// Semantics, for C = c_pf * C + ab_pf * sum A * B:
///
/// - A letter that appears in C is a free index; every other letter is summed.
/// - A letter repeated within one input takes that input's diagonal.
/// - A letter present in only one input and absent from C is summed over that input alone.
/// - A zero extent is valid: a summed zero extent makes the sum empty, so C = c_pf * C; a free zero
///   extent leaves C with no elements.
/// - c_pf == 0 overwrites C without reading it, as BLAS does with beta == 0.
/// - A letter repeated in C writes only C's diagonal along those axes. As in the engines' generic
///   loops, every element of C is first scaled by c_pf (zeroed when c_pf == 0), and the diagonal
///   then accumulates ab_pf * sum.
///
/// Specs are written as ``"ij <- ik ; kj"`` or ``"ik ; kj -> ij"``. An operand's letters are single
/// characters, or comma-separated names for multi-character indices (``"mu,nu <- mu,rho ; rho,nu"``).
/// Operators such as ``conj(...)`` or the antisymmetrizers are not part of the grammar; pass
/// conjugation as the flags.

#include <Einsums/Config.hpp>

#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <fmt/ranges.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(testing)

/// The index names of the three operands of one spec, as the reference parses it.
struct ReferenceSpec {
    std::vector<std::string> c, a, b;
};

namespace detail {

inline std::string_view trim(std::string_view text) {
    auto const first = text.find_first_not_of(" \t\n");
    if (first == std::string_view::npos) {
        return {};
    }
    auto const last = text.find_last_not_of(" \t\n");
    return text.substr(first, last - first + 1);
}

inline std::vector<std::string> parse_operand(std::string_view text, std::string_view spec) {
    text = trim(text);
    std::vector<std::string> names;
    if (text.empty()) {
        return names;
    }
    auto const check = [&](std::string_view name) {
        if (name.empty()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: empty index name in '{}'", spec);
        }
        for (char const ch : name) {
            if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_')) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                        "reference_einsum: '{}' in '{}' is not an index name; operators are not supported", ch, spec);
            }
        }
        names.emplace_back(name);
    };
    if (text.find(',') != std::string_view::npos) {
        while (true) {
            auto const comma = text.find(',');
            check(trim(text.substr(0, comma)));
            if (comma == std::string_view::npos) {
                break;
            }
            text = text.substr(comma + 1);
        }
    } else {
        for (char const ch : text) {
            if (ch != ' ' && ch != '\t') {
                check(std::string_view(&ch, 1));
            }
        }
    }
    return names;
}

/// The type a contraction of A with B is summed in: complex if either is complex, at the wider of
/// the two precisions. Written out here rather than taken from the library, so a mistake in the
/// library's rule cannot hide behind the same rule in its oracle.
template <typename TA, typename TB>
struct Accumulator {
  private:
    template <typename T>
    struct Real {
        using type = T;
    };
    template <typename T>
    struct Real<std::complex<T>> {
        using type = T;
    };
    template <typename T>
    static constexpr bool complex = !std::is_same_v<typename Real<T>::type, T>;
    using RA                      = typename Real<TA>::type;
    using RB                      = typename Real<TB>::type;
    using R                       = std::conditional_t<(sizeof(RA) >= sizeof(RB)), RA, RB>;

  public:
    using type = std::conditional_t<complex<TA> || complex<TB>, std::complex<R>, R>;
};

template <typename TA, typename TB>
using AccumulatorT = typename Accumulator<TA, TB>::type;

template <typename T>
T maybe_conj(T value, bool conjugate) {
    if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
        return conjugate ? std::conj(value) : value;
    } else {
        return value;
    }
}

} // namespace detail

/// Parse a spec into the index names of C, A and B.
inline ReferenceSpec parse_reference_spec(std::string_view spec) {
    std::string_view output, inputs;
    if (auto const at = spec.find("<-"); at != std::string_view::npos) {
        output = spec.substr(0, at);
        inputs = spec.substr(at + 2);
    } else if (auto const at2 = spec.find("->"); at2 != std::string_view::npos) {
        inputs = spec.substr(0, at2);
        output = spec.substr(at2 + 2);
    } else {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' has no '<-' or '->'", spec);
    }
    auto const semicolon = inputs.find(';');
    if (semicolon == std::string_view::npos || inputs.find(';', semicolon + 1) != std::string_view::npos) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' needs exactly two inputs separated by ';'", spec);
    }
    return ReferenceSpec{.c = detail::parse_operand(output, spec),
                         .a = detail::parse_operand(inputs.substr(0, semicolon), spec),
                         .b = detail::parse_operand(inputs.substr(semicolon + 1), spec)};
}

namespace detail {

/// |x| as a double, for the magnitude of a term.
template <typename T>
double magnitude_of(T value) {
    return static_cast<double>(std::abs(value));
}

/**
 * @brief The brute-force contraction behind every form of reference_einsum and the returning reference_permute.
 *
 * C = c_pf * C + ab_pf * sum A * B, summed in @p TR. When @p c_mag is given it is updated alongside C
 * to |c_pf| * c_mag + |ab_pf| * sum |A| * |B|: the magnitude of the terms that went into each
 * element. @p a_mag and @p b_mag give the magnitude of each operand element, laid out with that
 * operand's strides; null means the element's own absolute value. @p c_mag uses C's strides.
 *
 * @returns The number of products summed into each element of C: the product of the summed
 * extents, zero for an empty sum.
 */
template <typename TR, typename TC, typename TA, typename TB>
std::size_t reference_contract(ReferenceSpec const &parsed, std::string_view spec, TC c_pf, einsums::detail::TensorImpl<TC> *C,
                               double *c_mag, TR ab_pf, einsums::detail::TensorImpl<TA> const &A, double const *a_mag,
                               einsums::detail::TensorImpl<TB> const &B, double const *b_mag, bool conj_a, bool conj_b) {
    if (parsed.a.size() != A.rank() || parsed.b.size() != B.rank()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_einsum: '{}' names {} axes of A (rank {}) and {} of B (rank {})", spec,
                                parsed.a.size(), A.rank(), parsed.b.size(), B.rank());
    }
    // A spec with no output letters writes one element: a rank-0 C, or a rank-1 C of extent one.
    bool const scalar_output = parsed.c.empty();
    if (scalar_output ? C->size() != 1 : parsed.c.size() != C->rank()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_einsum: '{}' names {} axes of C (rank {})", spec, parsed.c.size(), C->rank());
    }

    // Every distinct name, with its extent, checked for agreement wherever it appears.
    std::vector<std::string> names;
    std::vector<size_t>      extents;
    auto id_of  = [&](std::string const &name) -> size_t { return static_cast<size_t>(std::ranges::find(names, name) - names.begin()); };
    auto record = [&](std::vector<std::string> const &operand, auto const &tensor, char const *which) {
        for (size_t axis = 0; axis < operand.size(); ++axis) {
            size_t const id = id_of(operand[axis]);
            if (id == names.size()) {
                names.push_back(operand[axis]);
                extents.push_back(tensor.dim(static_cast<int>(axis)));
            } else if (extents[id] != tensor.dim(static_cast<int>(axis))) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "reference_einsum: '{}' has extent {} in {} but {} elsewhere", operand[axis],
                                        tensor.dim(static_cast<int>(axis)), which, extents[id]);
            }
        }
    };
    record(parsed.a, A, "A");
    record(parsed.b, B, "B");
    size_t const input_names     = names.size();
    bool         repeated_output = false;
    for (size_t axis = 0; axis < parsed.c.size(); ++axis) {
        repeated_output |= std::ranges::count(parsed.c, parsed.c[axis]) != 1;
    }
    if (!scalar_output) {
        record(parsed.c, *C, "C");
    }
    if (names.size() != input_names) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' has an output index in neither input", spec);
    }

    std::vector<size_t> free_ids, summed_ids;
    for (auto const &name : parsed.c) {
        if (std::ranges::find(free_ids, id_of(name)) == free_ids.end()) {
            free_ids.push_back(id_of(name));
        }
    }
    for (size_t id = 0; id < names.size(); ++id) {
        if (std::ranges::find(free_ids, id) == free_ids.end()) {
            summed_ids.push_back(id);
        }
    }
    std::size_t terms = 1;
    for (size_t const id : summed_ids) {
        terms *= extents[id];
    }

    auto ids_of = [&](std::vector<std::string> const &operand) {
        std::vector<size_t> ids;
        for (auto const &name : operand) {
            ids.push_back(id_of(name));
        }
        return ids;
    };
    std::vector<size_t> const a_ids = ids_of(parsed.a), b_ids = ids_of(parsed.b), c_ids = ids_of(parsed.c);

    std::vector<size_t> value(names.size(), 0);
    auto                offset = [&](std::vector<size_t> const &ids, auto const &tensor) {
        size_t off = 0;
        for (size_t axis = 0; axis < ids.size(); ++axis) {
            off += value[ids[axis]] * tensor.stride(static_cast<int>(axis));
        }
        return off;
    };
    // Advance the letters in `ids` like an odometer; false once every assignment has been seen.
    auto advance = [&](std::vector<size_t> const &ids) {
        for (size_t k = ids.size(); k-- > 0;) {
            if (++value[ids[k]] < extents[ids[k]]) {
                return true;
            }
            value[ids[k]] = 0;
        }
        return false;
    };
    auto any_empty = [&](std::vector<size_t> const &ids) { return std::ranges::any_of(ids, [&](size_t id) { return extents[id] == 0; }); };

    if (any_empty(free_ids)) {
        return terms;
    }
    double const c_pf_mag  = magnitude_of(c_pf);
    double const ab_pf_mag = magnitude_of(ab_pf);
    if (repeated_output) {
        // Scale every element of C first; the loop below then only accumulates onto the diagonal.
        std::vector<size_t> at(C->rank(), 0);
        do {
            size_t off = 0;
            for (size_t axis = 0; axis < at.size(); ++axis) {
                off += at[axis] * C->stride(static_cast<int>(axis));
            }
            TC &element = C->data()[off];
            element     = (c_pf == TC{0}) ? TC{0} : c_pf * element;
            if (c_mag != nullptr) {
                c_mag[off] = (c_pf == TC{0}) ? 0.0 : c_pf_mag * c_mag[off];
            }
        } while ([&] {
            for (size_t k = at.size(); k-- > 0;) {
                if (++at[k] < C->dim(static_cast<int>(k))) {
                    return true;
                }
                at[k] = 0;
            }
            return false;
        }());
    }
    // One step of a letter moves an operand by the sum of the strides of the axes that letter names,
    // so a letter repeated within an operand walks its diagonal. The sum below still visits every
    // assignment of the summed letters; it moves the two offsets by these steps as the odometer turns
    // instead of recomputing them for each term, which is what keeps a 400^3 product to a fraction of
    // a second.
    std::vector<size_t> step_a(names.size(), 0), step_b(names.size(), 0);
    for (size_t axis = 0; axis < a_ids.size(); ++axis) {
        step_a[a_ids[axis]] += A.stride(static_cast<int>(axis));
    }
    for (size_t axis = 0; axis < b_ids.size(); ++axis) {
        step_b[b_ids[axis]] += B.stride(static_cast<int>(axis));
    }
    TA const *const a_data = A.data();
    TB const *const b_data = B.data();
    bool const      track  = c_mag != nullptr;

    bool const empty_sum = any_empty(summed_ids);
    if (empty_sum) {
        terms = 0;
    }
    do {
        TR     sum{0};
        double sum_mag = 0.0;
        if (!empty_sum) {
            // Only the summed letters restart; the free ones say which element of C this is.
            for (size_t const id : summed_ids) {
                value[id] = 0;
            }
            size_t oa   = offset(a_ids, A);
            size_t ob   = offset(b_ids, B);
            bool   more = true;
            while (more) {
                TR const a = maybe_conj(static_cast<TR>(a_data[oa]), conj_a);
                TR const b = maybe_conj(static_cast<TR>(b_data[ob]), conj_b);
                sum += a * b;
                if (track) {
                    sum_mag += (a_mag != nullptr ? a_mag[oa] : magnitude_of(a)) * (b_mag != nullptr ? b_mag[ob] : magnitude_of(b));
                }
                more = false;
                for (size_t k = summed_ids.size(); k-- > 0;) {
                    size_t const id = summed_ids[k];
                    if (++value[id] < extents[id]) {
                        oa += step_a[id];
                        ob += step_b[id];
                        more = true;
                        break;
                    }
                    oa -= (extents[id] - 1) * step_a[id];
                    ob -= (extents[id] - 1) * step_b[id];
                    value[id] = 0;
                }
            }
        }
        // The addition happens in a type holding both C's value and the sum, then rounds to C once.
        using TS               = AccumulatorT<TR, TC>;
        size_t const out_index = scalar_output ? 0 : offset(c_ids, *C);
        TC          &out       = C->data()[out_index];
        if (repeated_output) {
            out = static_cast<TC>(static_cast<TS>(out) + static_cast<TS>(ab_pf * sum));
        } else if (c_pf == TC{0}) {
            out = static_cast<TC>(static_cast<TS>(ab_pf * sum));
        } else {
            out = static_cast<TC>(static_cast<TS>(c_pf * out) + static_cast<TS>(ab_pf * sum));
        }
        if (track) {
            double &m = c_mag[out_index];
            if (repeated_output) {
                m += ab_pf_mag * sum_mag;
            } else if (c_pf == TC{0}) {
                m = ab_pf_mag * sum_mag;
            } else {
                m = c_pf_mag * m + ab_pf_mag * sum_mag;
            }
        }
    } while (advance(free_ids));
    return terms;
}

} // namespace detail

/// C = c_pf * C + ab_pf * contract(A, B) over the rank-erased tensors, by brute force.
///
/// The operands may have different element types: A and B are read as the accumulator type (see
/// Accumulator), the sum is formed there, and the result is rounded to C's type once.
template <typename TC, typename TA, typename TB>
void reference_einsum(std::string_view spec, TC c_pf, einsums::detail::TensorImpl<TC> *C, detail::AccumulatorT<TA, TB> ab_pf,
                      einsums::detail::TensorImpl<TA> const &A, einsums::detail::TensorImpl<TB> const &B, bool conj_a = false,
                      bool conj_b = false) {
    (void)detail::reference_contract<detail::AccumulatorT<TA, TB>>(parse_reference_spec(spec), spec, c_pf, C, nullptr, ab_pf, A, nullptr, B,
                                                                   nullptr, conj_a, conj_b);
}

/// The same, for any tensor type that exposes its TensorImpl through ``impl()``.
template <typename CType, typename AType, typename BType>
    requires requires(CType &c, AType const &a, BType const &b) {
        c.impl();
        a.impl();
        b.impl();
    }
void reference_einsum(std::string_view spec, typename CType::ValueType c_pf, CType *C,
                      detail::AccumulatorT<typename AType::ValueType, typename BType::ValueType> ab_pf, AType const &A, BType const &B,
                      bool conj_a = false, bool conj_b = false) {
    reference_einsum(spec, c_pf, &C->impl(), ab_pf, A.impl(), B.impl(), conj_a, conj_b);
}

/// C = contract(A, B), overwriting C.
template <typename CType, typename AType, typename BType>
    requires requires(CType &c, AType const &a, BType const &b) {
        c.impl();
        a.impl();
        b.impl();
    }
void reference_einsum(std::string_view spec, CType *C, AType const &A, BType const &B) {
    using TC = typename CType::ValueType;
    using TR = detail::AccumulatorT<typename AType::ValueType, typename BType::ValueType>;
    reference_einsum(spec, TC{0}, &C->impl(), TR{1}, A.impl(), B.impl());
}

namespace detail {

/// The type a reference value is formed in: complex<double> if complex, else double, so the oracle's
/// own rounding is negligible next to a float32 computation's.
template <typename T>
using WideT = std::conditional_t<IsComplexV<T>, std::complex<double>, double>;

} // namespace detail

/**
 * @brief An oracle's value together with the rounding bound a correct computation of it must meet.
 *
 * A computed sum of K terms is within about K u sum|term| of the exact sum, whatever order it was
 * added in, where u is the unit roundoff of the arithmetic. A result that cancels to near zero is
 * therefore only as accurate as its terms are large, and a tolerance relative to the result cannot
 * say so. This carries, per element, the magnitude of the terms that went into it (the same
 * computation over the operands' absolute values) and the number of products along the way, and
 * @ref compare_tensors turns them into the bound for the type under test.
 *
 * It exposes ``impl()`` and ``ValueType``, so it can be an operand of the next reference call: the
 * magnitudes and term counts then carry through the chain. Storage is column-major.
 */
template <typename T>
class ReferenceResult {
  public:
    using ValueType = T;

    ReferenceResult() = default;
    explicit ReferenceResult(std::vector<std::size_t> dims) : _dims(std::move(dims)) {
        std::size_t size = 1;
        for (std::size_t const d : _dims) {
            size *= d;
        }
        _value.assign(size, T{0});
        _magnitude.assign(size, 0.0);
    }

    /// The reference values. The view is writable only because TensorImpl has no const form.
    [[nodiscard]] einsums::detail::TensorImpl<T> impl() const { return {const_cast<T *>(_value.data()), _dims, false}; }
    /// The magnitude of the terms summed into each element, laid out as @ref impl.
    [[nodiscard]] einsums::detail::TensorImpl<double> magnitude() const { return {const_cast<double *>(_magnitude.data()), _dims, false}; }
    /// The number of products summed into each element along the whole chain.
    [[nodiscard]] std::size_t                     terms() const { return _terms; }
    [[nodiscard]] std::vector<std::size_t> const &dims() const { return _dims; }
    [[nodiscard]] std::size_t                     rank() const { return _dims.size(); }

    /**
     * @brief The values as a new tensor, for a test that builds an input with the oracle.
     *
     * ``auto half = ref.to_tensor<Tensor<double, 3>>("half")`` or ``to_tensor<RuntimeTensor<float>>``:
     * a static-rank tensor of the same rank or a runtime tensor, each element converted to its type.
     * Compare a result with @ref close_to instead; this is for feeding values to the code under test.
     */
    template <typename TensorType>
    [[nodiscard]] TensorType to_tensor(std::string name) const {
        auto out = [&] {
            if constexpr (std::is_constructible_v<TensorType, std::string, std::vector<std::size_t>, bool>) {
                return TensorType(std::move(name), _dims, false);
            } else {
                static_assert(requires { TensorType::Rank; }, "to_tensor needs a static-rank or runtime tensor type");
                if (_dims.size() != TensorType::Rank) {
                    EINSUMS_THROW_EXCEPTION(RankError, "to_tensor: the reference has rank {} but the tensor type has rank {}", _dims.size(),
                                            TensorType::Rank);
                }
                return [&]<std::size_t... I>(std::index_sequence<I...>) {
                    return TensorType(std::move(name), _dims[I]...);
                }(std::make_index_sequence<TensorType::Rank>{});
            }
        }();
        using V                       = typename TensorType::ValueType;
        auto                     dest = out.impl();
        std::size_t              flat = 0;
        std::vector<std::size_t> index(_dims.size(), 0);
        for (std::size_t n = 0; n < _value.size(); ++n) {
            std::size_t off = 0;
            for (std::size_t d = 0; d < index.size(); ++d) {
                off += index[d] * dest.stride(static_cast<int>(d));
            }
            dest.data()[off] = static_cast<V>(_value[flat++]);
            for (std::size_t d = 0; d < index.size(); ++d) {
                if (++index[d] < _dims[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
        return out;
    }

    /**
     * @brief The block of extents @p extents starting at @p start, with its magnitudes and term count.
     *
     * For a result that holds only part of the output, such as one rank's tile of a distributed
     * tensor: ``require_tensors_close(local, ref.block({row0, col0}, {rows, cols}))``.
     */
    [[nodiscard]] ReferenceResult block(std::vector<std::size_t> const &start, std::vector<std::size_t> const &extents) const {
        if (start.size() != _dims.size() || extents.size() != _dims.size()) {
            EINSUMS_THROW_EXCEPTION(RankError, "block: the reference has rank {} but the block is given {} starts and {} extents",
                                    _dims.size(), start.size(), extents.size());
        }
        for (std::size_t d = 0; d < _dims.size(); ++d) {
            if (start[d] + extents[d] > _dims[d]) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "block: axis {} runs [{}, {}) past the reference's extent {}", d, start[d],
                                        start[d] + extents[d], _dims[d]);
            }
        }
        ReferenceResult out(extents);
        out._terms = _terms;
        std::vector<std::size_t> index(extents.size(), 0);
        for (std::size_t n = 0; n < out._value.size(); ++n) {
            std::size_t off = 0, stride = 1;
            for (std::size_t d = 0; d < index.size(); ++d) {
                off += (start[d] + index[d]) * stride;
                stride *= _dims[d];
            }
            out._value[n]     = _value[off];
            out._magnitude[n] = _magnitude[off];
            for (std::size_t d = 0; d < index.size(); ++d) {
                if (++index[d] < extents[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
        return out;
    }

    /// For the reference functions that build one.
    [[nodiscard]] T            *value_data() { return _value.data(); }
    [[nodiscard]] double       *magnitude_data() { return _magnitude.data(); }
    [[nodiscard]] double const *magnitude_data() const { return _magnitude.data(); }
    void                        set_terms(std::size_t terms) { _terms = terms; }

  private:
    std::vector<std::size_t> _dims;
    std::vector<T>           _value;
    std::vector<double>      _magnitude;
    std::size_t              _terms{0};
};

namespace detail {

template <typename T>
inline constexpr bool IsReferenceResultV = false;
template <typename T>
inline constexpr bool IsReferenceResultV<ReferenceResult<T>> = true;

/// An operand's magnitudes: a ReferenceResult's own, or null for a plain tensor (its absolute values).
template <typename X>
double const *magnitudes_of(X const &x) {
    if constexpr (IsReferenceResultV<X>) {
        return x.magnitude_data();
    } else {
        return nullptr;
    }
}

/// An operand's term count: a ReferenceResult's own, or zero for a plain tensor, which is exact.
template <typename X>
std::size_t terms_of(X const &x) {
    if constexpr (IsReferenceResultV<X>) {
        return x.terms();
    } else {
        return 0;
    }
}

/// The extents of C that @p parsed implies from A's and B's.
template <typename AImpl, typename BImpl>
std::vector<std::size_t> output_dims(ReferenceSpec const &parsed, std::string_view spec, AImpl const &A, BImpl const &B) {
    std::vector<std::size_t> dims;
    for (auto const &name : parsed.c) {
        if (auto const at = std::ranges::find(parsed.a, name); at != parsed.a.end() && parsed.a.size() == A.rank()) {
            dims.push_back(A.dim(static_cast<int>(at - parsed.a.begin())));
        } else if (auto const bt = std::ranges::find(parsed.b, name); bt != parsed.b.end() && parsed.b.size() == B.rank()) {
            dims.push_back(B.dim(static_cast<int>(bt - parsed.b.begin())));
        } else {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_einsum: '{}' has an output index in neither input", spec);
        }
    }
    return dims;
}

/// The returning forms' common body: C = c_pf * C0 + ab_pf * contract(A, B), C0 optional.
template <typename W, typename C0Type, typename AType, typename BType>
ReferenceResult<W> reference_result(ReferenceSpec const &parsed, std::string_view spec, W c_pf, C0Type const *C0, W ab_pf, AType const &A,
                                    BType const &B, bool conj_a, bool conj_b) {
    auto const a = A.impl();
    auto const b = B.impl();

    ReferenceResult<W> result(output_dims(parsed, spec, a, b));
    std::size_t        c0_terms = 0;
    if (C0 != nullptr && c_pf != W{0}) {
        auto const c0 = C0->impl();
        // A scalar output takes its start from any one-element C0, as compare_tensors matches a
        // rank-0 result against one element.
        bool const scalar_c0 = result.rank() == 0 && c0.size() == 1;
        if (!scalar_c0 && (c0.rank() != result.rank() ||
                           !std::ranges::equal(std::vector<std::size_t>(c0.dims().begin(), c0.dims().end()), result.dims()))) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "reference_einsum: '{}' gives C extents ({}) but C0 has ({})", spec,
                                    fmt::join(result.dims(), ", "), fmt::join(c0.dims(), ", "));
        }
        // Copy C0 in, column-major, with its magnitudes; the contraction then scales both by c_pf.
        double const            *c0_mag = magnitudes_of(*C0);
        std::size_t              flat   = 0;
        std::vector<std::size_t> index(c0.rank(), 0);
        for (std::size_t n = 0; n < c0.size(); ++n) {
            std::size_t off = 0;
            for (std::size_t d = 0; d < index.size(); ++d) {
                off += index[d] * c0.stride(static_cast<int>(d));
            }
            result.value_data()[flat]     = static_cast<W>(c0.data()[off]);
            result.magnitude_data()[flat] = c0_mag != nullptr ? c0_mag[off] : magnitude_of(c0.data()[off]);
            ++flat;
            for (std::size_t d = 0; d < index.size(); ++d) {
                if (++index[d] < c0.dim(static_cast<int>(d))) {
                    break;
                }
                index[d] = 0;
            }
        }
        c0_terms = terms_of(*C0);
    } else {
        c_pf = W{0};
    }

    auto              c     = result.impl();
    std::size_t const terms = reference_contract<W>(parsed, spec, c_pf, &c, result.magnitude_data(), ab_pf, a, magnitudes_of(A), b,
                                                    magnitudes_of(B), conj_a, conj_b);
    // Every product along both operands' chains and this sum, one rounding to store, and C0's chain
    // when it is added in. Summing the counts is conservative; the bound has room for it.
    result.set_terms(terms_of(A) + terms_of(B) + terms + 1 + c0_terms);
    return result;
}

template <typename AType, typename BType>
using ResultTypeT = WideT<AccumulatorT<typename AType::ValueType, typename BType::ValueType>>;

} // namespace detail

/**
 * @brief A tensor's own values as a reference: exact, so its magnitude is |x| and it carries no roundings.
 *
 * For an oracle that keeps evolving state in one container, such as a program interpreted
 * statement by statement: the starting values go in as these, and each statement replaces its
 * output with the reference that consumed them.
 */
template <typename XType>
    requires requires(XType const &x) { x.impl(); }
ReferenceResult<detail::WideT<typename XType::ValueType>> reference_of(XType const &x) {
    using W                    = detail::WideT<typename XType::ValueType>;
    auto const               v = x.impl();
    ReferenceResult<W>       result(std::vector<std::size_t>(v.dims().begin(), v.dims().end()));
    std::vector<std::size_t> index(v.rank(), 0);
    for (std::size_t flat = 0; flat < v.size(); ++flat) {
        std::size_t off = 0;
        for (std::size_t d = 0; d < index.size(); ++d) {
            off += index[d] * v.stride(static_cast<int>(d));
        }
        result.value_data()[flat]     = static_cast<W>(v.data()[off]);
        result.magnitude_data()[flat] = detail::magnitude_of(v.data()[off]);
        for (std::size_t d = 0; d < index.size(); ++d) {
            if (++index[d] < v.dim(static_cast<int>(d))) {
                break;
            }
            index[d] = 0;
        }
    }
    return result;
}

/**
 * @brief @p x added onto zero @p times times, as a loop body that accumulates it does.
 *
 * Each addition rounds, so the term count grows with every one on top of @p x's own, counted as a
 * chain of @ref reference_permute additions counts it: scaling @p x by @p times instead would
 * credit a loop of additions with one rounding.
 */
template <typename W>
ReferenceResult<W> reference_accumulated(ReferenceResult<W> const &x, std::size_t times) {
    ReferenceResult<W> sum(x.dims());
    auto const        *value     = x.impl().data();
    auto const        *magnitude = x.magnitude().data();
    std::size_t const  size      = x.impl().size();
    for (std::size_t n = 0; n < times; ++n) {
        for (std::size_t flat = 0; flat < size; ++flat) {
            sum.value_data()[flat] += value[flat];
            sum.magnitude_data()[flat] += magnitude[flat];
        }
    }
    sum.set_terms(times * (x.terms() + 2)); // x's own, the permute's one product, the addition
    return sum;
}

/**
 * @brief contract(A, B), returned with its rounding bound. See @ref ReferenceResult.
 *
 * C's extents follow from A's and B's. A and B may be tensors or earlier ReferenceResults.
 */
template <typename AType, typename BType>
    requires requires(AType const &a, BType const &b) {
        a.impl();
        b.impl();
    }
ReferenceResult<detail::ResultTypeT<AType, BType>> reference_einsum(std::string_view spec, AType const &A, BType const &B) {
    using W = detail::ResultTypeT<AType, BType>;
    return detail::reference_result<W, AType>(parse_reference_spec(spec), spec, W{0}, nullptr, W{1}, A, B, false, false);
}

/// ab_pf * contract(A, B), returned with its rounding bound.
template <typename AType, typename BType>
    requires requires(AType const &a, BType const &b) {
        a.impl();
        b.impl();
    }
ReferenceResult<detail::ResultTypeT<AType, BType>> reference_einsum(std::string_view spec, detail::ResultTypeT<AType, BType> ab_pf,
                                                                    AType const &A, BType const &B, bool conj_a = false,
                                                                    bool conj_b = false) {
    using W = detail::ResultTypeT<AType, BType>;
    return detail::reference_result<W, AType>(parse_reference_spec(spec), spec, W{0}, nullptr, ab_pf, A, B, conj_a, conj_b);
}

/// c_pf * C0 + ab_pf * contract(A, B), returned with its rounding bound. C0 is read, never written.
template <typename C0Type, typename AType, typename BType>
    requires requires(C0Type const &c, AType const &a, BType const &b) {
        c.impl();
        a.impl();
        b.impl();
    }
ReferenceResult<detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>>>
reference_einsum(std::string_view                                                                                   spec,
                 detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>> c_pf, C0Type const &C0,
                 detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>> ab_pf, AType const &A,
                 BType const &B, bool conj_a = false, bool conj_b = false) {
    using W = detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, detail::ResultTypeT<AType, BType>>>;
    return detail::reference_result<W>(parse_reference_spec(spec), spec, c_pf, &C0, ab_pf, A, B, conj_a, conj_b);
}

namespace detail {

/// The index names of a permute spec's two sides, checked to be a permutation: one input, each name
/// once on each side, the same names on both.
inline std::pair<std::vector<std::string>, std::vector<std::string>> parse_permute_spec(std::string_view spec) {
    std::string_view c_text, a_text;
    if (auto const at = spec.find("<-"); at != std::string_view::npos) {
        c_text = spec.substr(0, at);
        a_text = spec.substr(at + 2);
    } else if (auto const at2 = spec.find("->"); at2 != std::string_view::npos) {
        a_text = spec.substr(0, at2);
        c_text = spec.substr(at2 + 2);
    } else {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' has no '<-' or '->'", spec);
    }
    if (a_text.find(';') != std::string_view::npos) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' takes one input", spec);
    }
    auto c_names = parse_operand(c_text, spec);
    auto a_names = parse_operand(a_text, spec);
    if (c_names.size() != a_names.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_permute: '{}' names {} axes of C but {} of A", spec, c_names.size(), a_names.size());
    }
    for (size_t axis = 0; axis < c_names.size(); ++axis) {
        if (std::ranges::count(c_names, c_names[axis]) != 1 || std::ranges::count(a_names, a_names[axis]) != 1) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' repeats an index", spec);
        }
        if (std::ranges::find(a_names, c_names[axis]) == a_names.end()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "reference_permute: '{}' has '{}' in C but not in A", spec, c_names[axis]);
        }
    }
    return {std::move(c_names), std::move(a_names)};
}

/// The returning permute forms' common body: a contraction of A with a rank-0 one, so the oracle has
/// one summation loop to trust.
template <typename W, typename C0Type, typename AType>
ReferenceResult<W> reference_permute_result(std::string_view spec, W beta, C0Type const *C0, W alpha, AType const &A, bool conj_a) {
    auto [c_names, a_names] = parse_permute_spec(spec);
    ReferenceSpec const parsed{.c = std::move(c_names), .a = std::move(a_names), .b = {}};

    W                                    one{1};
    einsums::detail::TensorImpl<W> const unit(&one, std::vector<std::size_t>{}, false);
    struct Unit {
        using ValueType = W;
        einsums::detail::TensorImpl<W>               view;
        [[nodiscard]] einsums::detail::TensorImpl<W> impl() const { return view; }
    } const unit_operand{unit};
    return reference_result<W>(parsed, spec, beta, C0, alpha, A, unit_operand, conj_a, false);
}

} // namespace detail

/// C = beta * C + alpha * permute(A), by brute force, for tests to check permutations against.
///
/// The spec is ``"ji <- ij"`` or ``"ij -> ji"``: one operand on each side, the same letters
/// (single characters, or comma-separated names), each appearing once. It shares no code with
/// the permute kernels: one loop over every index of A, element access through the strides.
/// beta == 0 overwrites C without reading it; an empty operand leaves nothing to do.
template <typename T>
void reference_permute(std::string_view spec, T beta, einsums::detail::TensorImpl<T> *C, T alpha, einsums::detail::TensorImpl<T> const &A,
                       bool conj_a = false) {
    auto const [c_names, a_names] = detail::parse_permute_spec(spec);

    if (c_names.size() != C->rank() || a_names.size() != A.rank()) {
        EINSUMS_THROW_EXCEPTION(RankError, "reference_permute: '{}' names {} axes of C (rank {}) and {} of A (rank {})", spec,
                                c_names.size(), C->rank(), a_names.size(), A.rank());
    }
    // Where each axis of C sits in A.
    std::vector<size_t> c_from_a(c_names.size());
    for (size_t axis = 0; axis < c_names.size(); ++axis) {
        c_from_a[axis] = static_cast<size_t>(std::ranges::find(a_names, c_names[axis]) - a_names.begin());
        if (C->dim(static_cast<int>(axis)) != A.dim(static_cast<int>(c_from_a[axis]))) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "reference_permute: '{}' has extent {} in C but {} in A", c_names[axis],
                                    C->dim(static_cast<int>(axis)), A.dim(static_cast<int>(c_from_a[axis])));
        }
    }
    if (A.size() == 0) {
        return;
    }

    std::vector<size_t> index(A.rank(), 0);
    do {
        size_t a_off = 0, c_off = 0;
        for (size_t axis = 0; axis < A.rank(); ++axis) {
            a_off += index[axis] * A.stride(static_cast<int>(axis));
        }
        for (size_t axis = 0; axis < C->rank(); ++axis) {
            c_off += index[c_from_a[axis]] * C->stride(static_cast<int>(axis));
        }
        T const value = detail::maybe_conj(A.data()[a_off], conj_a);
        T      &out   = C->data()[c_off];
        out           = (beta == T{0}) ? alpha * value : beta * out + alpha * value;
    } while ([&] {
        for (size_t k = index.size(); k-- > 0;) {
            if (++index[k] < A.dim(static_cast<int>(k))) {
                return true;
            }
            index[k] = 0;
        }
        return false;
    }());
}

/// The same, for any tensor type that exposes its TensorImpl through ``impl()``.
template <typename CType, typename AType>
    requires requires(CType &c, AType const &a) {
        c.impl();
        a.impl();
    }
void reference_permute(std::string_view spec, typename AType::ValueType beta, CType *C, typename AType::ValueType alpha, AType const &A,
                       bool conj_a = false) {
    reference_permute(spec, beta, &C->impl(), alpha, A.impl(), conj_a);
}

/// permute(A), returned with its rounding bound. See @ref ReferenceResult.
template <typename AType>
    requires requires(AType const &a) { a.impl(); }
ReferenceResult<detail::WideT<typename AType::ValueType>> reference_permute(std::string_view spec, AType const &A, bool conj_a = false) {
    using W = detail::WideT<typename AType::ValueType>;
    return detail::reference_permute_result<W, AType>(spec, W{0}, nullptr, W{1}, A, conj_a);
}

/// beta * C0 + alpha * permute(A), returned with its rounding bound. C0 is read, never written.
template <typename C0Type, typename AType>
    requires requires(C0Type const &c, AType const &a) {
        c.impl();
        a.impl();
    }
ReferenceResult<detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>>>
reference_permute(std::string_view spec, detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>> beta,
                  C0Type const &C0, detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>> alpha,
                  AType const &A, bool conj_a = false) {
    using W = detail::WideT<detail::AccumulatorT<typename C0Type::ValueType, typename AType::ValueType>>;
    return detail::reference_permute_result<W>(spec, beta, &C0, alpha, A, conj_a);
}

EINSUMS_NAMESPACE_END(testing)
