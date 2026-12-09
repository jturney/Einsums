//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file UnaryEinsumKernels.hpp
/// @brief The one-operand einsum: a diagonal, trace, partial trace or axis sum of one tensor.

#include <Einsums/ComputeGraph/Detail/OperandOverlap.hpp>
#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

#include "StridedWalk.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief The walk a one-operand einsum takes: C's index space outside, the summed letters inside.
 *
 * Each letter's stride in A is the SUM of A's strides over every position that names it, which is
 * what makes ``"i <- i,i"`` step along the diagonal: one step of i moves both axes at once.
 */
struct UnaryEinsumWalk {
    std::vector<std::size_t> out_dims;      ///< C's extents, one per output letter.
    std::vector<std::size_t> out_c_strides; ///< C's strides.
    std::vector<std::size_t> out_a_strides; ///< A's combined stride for each output letter.
    std::vector<std::size_t> sum_dims;      ///< The extent of each summed letter.
    std::vector<std::size_t> sum_a_strides; ///< A's combined stride for each summed letter.
    std::size_t              sum_count{1};  ///< How many terms each output element sums.
};

/**
 * @brief Plan the walk for @p c_indices and @p a_indices over @p C and @p A.
 * @throws RankError When a rank differs from its index count.
 * @throws DimensionError When the axes a letter names disagree on its extent.
 */
template <typename T>
[[nodiscard]] UnaryEinsumWalk plan_unary_einsum(std::vector<std::string> const &c_indices, std::vector<std::string> const &a_indices,
                                                ::einsums::detail::TensorImpl<T> const &C, ::einsums::detail::TensorImpl<T> const &A) {
    if (A.rank() != a_indices.size()) {
        EINSUMS_THROW_EXCEPTION(RankError, "one-operand einsum: the operand has rank {} but the spec names {} indices", A.rank(),
                                a_indices.size());
    }
    // A scalar output may be a rank-0 tensor or a one-element rank-1 one, as for the two-operand einsum.
    bool const scalar_sink = c_indices.empty() && C.rank() == 1 && C.dim(0) == 1;
    if (C.rank() != c_indices.size() && !scalar_sink) {
        EINSUMS_THROW_EXCEPTION(RankError, "one-operand einsum: the output has rank {} but the spec names {} indices", C.rank(),
                                c_indices.size());
    }

    // The extent and combined A stride of one letter, checking every axis that names it agrees.
    auto letter_walk = [&](std::string const &letter, std::size_t &extent, std::size_t &stride) {
        bool seen = false;
        stride    = 0;
        for (std::size_t p = 0; p < a_indices.size(); ++p) {
            if (a_indices[p] != letter) {
                continue;
            }
            if (seen && A.dim(p) != extent) {
                EINSUMS_THROW_EXCEPTION(DimensionError,
                                        "one-operand einsum: index '{}' has extent {} on one axis of the operand and {} on another", letter,
                                        extent, A.dim(p));
            }
            extent = A.dim(p);
            stride += A.stride(p);
            seen = true;
        }
    };

    UnaryEinsumWalk walk;
    for (std::size_t k = 0; k < c_indices.size(); ++k) {
        std::size_t extent = 0;
        std::size_t stride = 0;
        letter_walk(c_indices[k], extent, stride);
        if (C.dim(k) != extent) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "one-operand einsum: index '{}' has extent {} in the output and {} in the operand",
                                    c_indices[k], C.dim(k), extent);
        }
        walk.out_dims.push_back(extent);
        walk.out_c_strides.push_back(C.stride(k));
        walk.out_a_strides.push_back(stride);
    }
    for (std::size_t p = 0; p < a_indices.size(); ++p) {
        auto const &letter = a_indices[p];
        // Summed, and planned at its first position only: a repeated summed letter, as in the full
        // trace " <- i,i", is one walk along the diagonal, not two nested ones.
        auto const first = std::ranges::find(a_indices, letter);
        if (std::ranges::find(c_indices, letter) != c_indices.end() || first != a_indices.begin() + static_cast<std::ptrdiff_t>(p)) {
            continue;
        }
        std::size_t extent = 0;
        std::size_t stride = 0;
        letter_walk(letter, extent, stride);
        walk.sum_dims.push_back(extent);
        walk.sum_a_strides.push_back(stride);
        walk.sum_count *= extent;
    }
    return walk;
}

/**
 * @brief ``C := c_pf*C + a_pf*einsum(A)``, the one-operand einsum @p c_indices, @p a_indices.
 *
 * Every output element is summed by one thread, in a fixed order, so the result does not depend
 * on the team size. With @p c_pf zero, C is overwritten without being read. A zero extent in C
 * makes the call a no-op; a zero summed extent makes every sum zero, so C is scaled by @p c_pf
 * exactly once.
 *
 * @throws RankError, DimensionError As @ref plan_unary_einsum.
 */
template <typename T>
void run_unary_einsum(std::vector<std::string> const &c_indices, std::vector<std::string> const &a_indices, bool conj_a, T c_pf,
                      ::einsums::detail::TensorImpl<T> &C, T a_pf, ::einsums::detail::TensorImpl<T> const &A) {
    // Each output element is written once, after its whole sum is read, so only an identity on the
    // very same layout may run in place. Checked here, where both operands have storage: a tensor
    // declared on a graph has none when the statement is captured.
    if (provably_overlap(C, A) && !(same_layout(C, A) && c_indices == a_indices)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "einsum '{} <- {}': the output overlaps the operand; a one-operand einsum runs in place only as the "
                                "identity on the very same tensor",
                                fmt::join(c_indices, ","), fmt::join(a_indices, ","));
    }
    UnaryEinsumWalk const walk = plan_unary_einsum<T>(c_indices, a_indices, C, A);

    T         *c_data = C.data();
    T const   *a_data = A.data();
    bool const conj   = IsComplexV<T> && conj_a;
    bool const keep   = c_pf != T{0};

    auto load = [a_data, conj](std::size_t offset) -> T {
        if constexpr (IsComplexV<T>) {
            return conj ? std::conj(a_data[offset]) : a_data[offset];
        } else {
            return a_data[offset];
        }
    };
    auto store = [c_data, c_pf, a_pf, keep](std::size_t offset, T sum) {
        c_data[offset] = keep ? c_pf * c_data[offset] + a_pf * sum : a_pf * sum;
    };

    // Each output element costs sum_count reads, so a small C over a long sum still forks.
    std::size_t const floor = std::max<std::size_t>(1, elementwise_fork_floor() / std::max<std::size_t>(1, walk.sum_count));
    std::array<std::vector<std::size_t> const *, 2> const strides{&walk.out_c_strides, &walk.out_a_strides};

    if (walk.sum_dims.empty()) {
        // A diagonal or a relabeling: one read per output element.
        walk_elements<2>(walk.out_dims, strides, floor, [&](std::array<std::size_t, 2> const &o) { store(o[0], load(o[1])); });
    } else if (walk.sum_dims.size() == 1) {
        // One summed letter, the common partial trace: a plain strided loop.
        std::size_t const n      = walk.sum_dims[0];
        std::size_t const stride = walk.sum_a_strides[0];
        walk_elements<2>(walk.out_dims, strides, floor, [&](std::array<std::size_t, 2> const &o) {
            T sum{0};
            for (std::size_t s = 0; s < n; ++s) {
                sum += load(o[1] + s * stride);
            }
            store(o[0], sum);
        });
    } else {
        std::array<std::vector<std::size_t> const *, 1> const sum_strides{&walk.sum_a_strides};
        walk_elements<2>(walk.out_dims, strides, floor, [&](std::array<std::size_t, 2> const &o) {
            T sum{0};
            walk_range<1>(walk.sum_dims, sum_strides, {o[1]}, 0, walk.sum_count,
                          [&](std::array<std::size_t, 1> const &a) { sum += load(a[0]); });
            store(o[0], sum);
        });
    }
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
