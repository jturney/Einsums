//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file DenominatorEinsumKernels.hpp
/// @brief An einsum whose divided operand is divided by a separable denominator formed per element.

#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/Config/CompilerSpecific.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "StridedWalk.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief The walk a denominator einsum takes, planned against one set of operands.
 *
 * Letters are numbered output letters first, in C's order, then summed letters in order of first
 * appearance. Each letter carries its stride in every operand (zero where the operand lacks it),
 * summed over the positions that name it.
 */
template <typename T>
struct DenominatorEinsumWalk {
    std::size_t              out_count{0}; ///< How many letters C names; the rest are summed.
    std::vector<std::size_t> extents;      ///< Each letter's extent.
    std::vector<std::size_t> c_strides;    ///< Each letter's stride in C.
    std::vector<std::size_t> a_strides;    ///< Each letter's stride in A.
    std::vector<std::size_t> b_strides;    ///< Each letter's stride in B, all zero without B.

    /// For each energy vector, the letter it runs along and ``coefficient * e[x]`` for every x.
    /// The products are the ones ``cg::outer_sum`` forms, so the denominator matches it bit for bit.
    std::vector<std::size_t>    term_letters;
    std::vector<std::vector<T>> terms;
};

/**
 * @brief Plan the walk for @p desc over @p C, @p A, optional @p B and the energy vectors.
 * @throws RankError When a rank differs from its index count.
 * @throws DimensionError When two axes a letter names disagree on its extent.
 * @throws std::invalid_argument When the descriptor is malformed.
 */
template <typename T>
[[nodiscard]] DenominatorEinsumWalk<T>
plan_denominator_einsum(DenominatorEinsumDescriptor const &desc, ::einsums::detail::TensorImpl<T> const &C,
                        ::einsums::detail::TensorImpl<T> const &A, ::einsums::detail::TensorImpl<T> const *B,
                        std::vector<::einsums::detail::TensorImpl<T> const *> const &energies) {
    if (A.rank() != desc.a_indices.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "denominator einsum: A has rank {} but the spec names {} indices", A.rank(),
                                desc.a_indices.size());
    }
    if ((B == nullptr) != desc.b_indices.empty() || (B != nullptr && B->rank() != desc.b_indices.size())) {
        EINSUMS_THROW_EXCEPTION(RankError, "denominator einsum: B's rank does not match the {} indices the spec names",
                                desc.b_indices.size());
    }
    bool const scalar_sink = desc.c_indices.empty() && C.rank() == 1 && C.dim(0) == 1;
    if (C.rank() != desc.c_indices.size() && !scalar_sink) {
        EINSUMS_THROW_EXCEPTION(RankError, "denominator einsum: C has rank {} but the spec names {} indices", C.rank(),
                                desc.c_indices.size());
    }
    if (energies.size() != desc.denominator_indices.size() || desc.denominator_coefficients.size() != desc.denominator_indices.size()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "denominator einsum: {} energy vectors for {} denominator letters and {} coefficients", energies.size(),
                                desc.denominator_indices.size(), desc.denominator_coefficients.size());
    }
    if (desc.divided_operand > (B == nullptr ? 0U : 1U)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "denominator einsum: divided operand {} does not exist", desc.divided_operand);
    }

    DenominatorEinsumWalk<T> walk;
    std::vector<std::string> letters(desc.c_indices.begin(), desc.c_indices.end());
    walk.out_count = letters.size();
    for (auto const *list : {&desc.a_indices, &desc.b_indices}) {
        for (auto const &letter : *list) {
            if (std::ranges::find(letters, letter) == letters.end()) {
                letters.push_back(letter);
            }
        }
    }

    std::size_t const count = letters.size();
    if (count == 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "denominator einsum: the operands name no index, so there is nothing to divide");
    }
    walk.extents.assign(count, 0);
    walk.c_strides.assign(count, 0);
    walk.a_strides.assign(count, 0);
    walk.b_strides.assign(count, 0);
    std::vector<bool> seen(count, false);

    auto letter_of = [&](std::string const &letter) -> std::size_t {
        auto const it = std::ranges::find(letters, letter);
        if (it == letters.end()) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "denominator einsum: index '{}' appears in no operand", letter);
        }
        return static_cast<std::size_t>(it - letters.begin());
    };
    auto visit = [&](std::vector<std::string> const &indices, ::einsums::detail::TensorImpl<T> const &tensor,
                     std::vector<std::size_t> &strides, char const *what) {
        for (std::size_t p = 0; p < indices.size(); ++p) {
            std::size_t const l = letter_of(indices[p]);
            if (seen[l] && walk.extents[l] != tensor.dim(p)) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "denominator einsum: index '{}' has extent {} in {} and {} elsewhere", indices[p],
                                        tensor.dim(p), what, walk.extents[l]);
            }
            walk.extents[l] = tensor.dim(p);
            seen[l]         = true;
            strides[l] += tensor.stride(p);
        }
    };
    visit(desc.a_indices, A, walk.a_strides, "A");
    if (B != nullptr) {
        visit(desc.b_indices, *B, walk.b_strides, "B");
    }
    for (std::size_t k = 0; k < desc.c_indices.size(); ++k) {
        std::size_t const l = k;
        if (!seen[l]) {
            EINSUMS_THROW_EXCEPTION(std::invalid_argument, "denominator einsum: output index '{}' appears in no operand",
                                    desc.c_indices[k]);
        }
        if (C.dim(k) != walk.extents[l]) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "denominator einsum: index '{}' has extent {} in C and {} in the operands",
                                    desc.c_indices[k], C.dim(k), walk.extents[l]);
        }
        walk.c_strides[l] = C.stride(k);
    }

    for (std::size_t k = 0; k < energies.size(); ++k) {
        std::size_t const l = letter_of(desc.denominator_indices[k]);
        auto const       &e = *energies[k];
        if (e.rank() != 1 || e.dim(0) != walk.extents[l]) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "denominator einsum: energy vector {} must be a vector of length {} for index '{}'", k,
                                    walk.extents[l], desc.denominator_indices[k]);
        }
        T const        coefficient = static_cast<T>(desc.denominator_coefficients[k]);
        std::vector<T> term(walk.extents[l]);
        for (std::size_t x = 0; x < term.size(); ++x) {
            term[x] = coefficient * e.data()[x * e.stride(0)];
        }
        walk.term_letters.push_back(l);
        walk.terms.push_back(std::move(term));
    }
    return walk;
}

/**
 * @brief ``C := c_pf*C + pf*einsum(operands, divided operand / D)`` as @p desc describes it.
 *
 * Every output element is summed by one thread in a fixed order, so the result does not depend on
 * the team size. With @p c_pf zero, C is overwritten without being read. A zero extent in C makes
 * the call a no-op, and a zero summed extent scales C by @p c_pf exactly once.
 *
 * @throws RankError, DimensionError, std::invalid_argument As @ref plan_denominator_einsum.
 */
template <typename T>
void run_denominator_einsum(DenominatorEinsumDescriptor const &desc, T c_pf, ::einsums::detail::TensorImpl<T> &C, T pf,
                            ::einsums::detail::TensorImpl<T> const *A, ::einsums::detail::TensorImpl<T> const *B,
                            std::vector<::einsums::detail::TensorImpl<T> const *> const &energies) {
    DenominatorEinsumWalk<T> const walk = plan_denominator_einsum<T>(desc, C, *A, B, energies);

    std::size_t const count     = walk.extents.size();
    std::size_t const out_count = walk.out_count;
    bool const        summed    = count > out_count;
    // The innermost loop runs along the first summed letter, or along C's first letter when
    // nothing is summed, so the common cases are a tight strided loop.
    std::size_t const inner    = summed ? out_count : 0;
    std::size_t const inner_n  = walk.extents[inner];
    bool const        two      = B != nullptr;
    bool const        divide_b = desc.divided_operand == 1;
    bool const        keep     = c_pf != T{0};

    // The work items are C's elements, or C's lines along its first letter when nothing is summed.
    std::size_t items = 1;
    for (std::size_t l = summed ? 0 : 1; l < out_count; ++l) {
        items *= walk.extents[l];
    }
    std::size_t sum_outer = 1; // summed positions outside the inner loop
    for (std::size_t l = out_count + 1; l < count; ++l) {
        sum_outer *= walk.extents[l];
    }
    if (items == 0 || (!summed && inner_n == 0)) {
        return;
    }

    T       *c_data = C.data();
    T const *a_data = A->data();
    T const *b_data = two ? B->data() : nullptr;

    auto run_item = [&](std::size_t item, std::vector<std::size_t> &idx) {
        // Decode the item's output letters, first letter fastest.
        std::size_t rest = item;
        for (std::size_t l = summed ? 0 : 1; l < out_count; ++l) {
            idx[l] = rest % walk.extents[l];
            rest /= walk.extents[l];
        }
        auto offset = [&](std::vector<std::size_t> const &strides, std::size_t from, std::size_t to) {
            std::size_t off = 0;
            for (std::size_t l = from; l < to; ++l) {
                off += idx[l] * strides[l];
            }
            return off;
        };
        // One term at the current indices, the inner letter at x.
        auto term = [&](std::size_t oa, std::size_t ob, std::size_t x) -> T {
            idx[inner] = x;
            T d{};
            for (std::size_t k = 0; k < walk.terms.size(); ++k) {
                d += walk.terms[k][idx[walk.term_letters[k]]];
            }
            T const a = a_data[oa + x * walk.a_strides[inner]];
            if (!two) {
                return a / d;
            }
            T const b = b_data[ob + x * walk.b_strides[inner]];
            return divide_b ? a * (b / d) : (a / d) * b;
        };

        if (!summed) {
            idx[inner]             = 0;
            std::size_t const oc   = offset(walk.c_strides, 0, count);
            std::size_t const oa   = offset(walk.a_strides, 0, count);
            std::size_t const ob   = offset(walk.b_strides, 0, count);
            std::size_t const step = walk.c_strides[inner];
            for (std::size_t x = 0; x < inner_n; ++x) {
                T const value = pf * term(oa, ob, x);
                T      &dst   = c_data[oc + x * step];
                dst           = keep ? c_pf * dst + value : value;
            }
            return;
        }

        std::size_t const oc = offset(walk.c_strides, 0, out_count);
        T                 sum{0};
        for (std::size_t outer = 0; outer < sum_outer; ++outer) {
            std::size_t pos = outer;
            for (std::size_t l = out_count + 1; l < count; ++l) {
                idx[l] = pos % walk.extents[l];
                pos /= walk.extents[l];
            }
            idx[inner]           = 0;
            std::size_t const oa = offset(walk.a_strides, 0, count);
            std::size_t const ob = offset(walk.b_strides, 0, count);
            for (std::size_t x = 0; x < inner_n; ++x) {
                sum += term(oa, ob, x);
            }
        }
        T &dst = c_data[oc];
        dst    = keep ? c_pf * dst + pf * sum : pf * sum;
    };

    std::size_t const work = items * inner_n * sum_outer;
#ifdef _OPENMP
    if (items > 1 && walk_wants_threads(work, elementwise_fork_floor())) {
        EINSUMS_OMP_PARALLEL {
            std::vector<std::size_t> idx(count, 0);
            auto const               team  = static_cast<std::size_t>(omp_get_num_threads());
            auto const               me    = static_cast<std::size_t>(omp_get_thread_num());
            std::size_t const        chunk = (items + team - 1) / team;
            std::size_t const        begin = std::min(items, me * chunk);
            std::size_t const        end   = std::min(items, begin + chunk);
            for (std::size_t item = begin; item < end; ++item) {
                run_item(item, idx);
            }
        }
        return;
    }
#endif
    std::vector<std::size_t> idx(count, 0);
    for (std::size_t item = 0; item < items; ++item) {
        run_item(item, idx);
    }
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
