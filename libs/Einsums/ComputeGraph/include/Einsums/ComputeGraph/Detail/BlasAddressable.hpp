//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/ComputeGraphTypes/Descriptors.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/LinearAlgebra/Bases/layout_flag.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <cctype>
#include <compare>
#include <cstddef>
#include <optional>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/// The storage order and leading dimension that address a rank-2 operand as a BLAS matrix.
struct MatrixAddress {
    MatrixLayout layout{MatrixLayout::Column};
    /// The stride of the major axis. For @ref MatrixLayout::Either it is the column-major value;
    /// @ref normalize_gemm works out the other from the extents.
    int lead{1};

    auto operator<=>(MatrixAddress const &) const = default; ///< Field-wise.
};

/**
 * @brief How BLAS can address @p impl as a matrix, or nothing when it cannot.
 *
 * BLAS takes one base pointer and one leading dimension, so one axis has to step by a single
 * element and the other by at least the first one's extent. An axis of extent one is never
 * traversed and constrains nothing: a single row of a larger matrix is addressable whatever its
 * row stride. A matrix with such an axis and a unit stride along the other reads the same in
 * both orders, which is what @ref MatrixLayout::Either says.
 *
 * This reads strides only, never ``is_row_major()``: the flag says how a tensor was asked to be
 * stored, and a view can present strides in another order.
 *
 * The answer has to be exact in both directions. A false positive is a wrong product, and a false
 * negative refuses a call that works.
 */
template <typename T>
[[nodiscard]] std::optional<MatrixAddress> matrix_address(::einsums::detail::TensorImpl<T> const &impl) {
    if (impl.rank() != 2) {
        return std::nullopt;
    }
    std::size_t const rows = impl.dim(0), cols = impl.dim(1);
    std::size_t const row_step = impl.stride(0), col_step = impl.stride(1);
    bool const        column = (rows <= 1 || row_step == 1) && (cols <= 1 || col_step >= std::max<std::size_t>(rows, 1));
    bool const        row    = (cols <= 1 || col_step == 1) && (rows <= 1 || row_step >= std::max<std::size_t>(cols, 1));
    // An empty operand has no element to address, so its strides mean nothing.
    if ((column && row) || rows == 0 || cols == 0) {
        return MatrixAddress{.layout = MatrixLayout::Either, .lead = static_cast<int>(std::max<std::size_t>(rows, 1))};
    }
    if (column) {
        return MatrixAddress{.layout = MatrixLayout::Column, .lead = static_cast<int>(col_step)};
    }
    if (row) {
        return MatrixAddress{.layout = MatrixLayout::Row, .lead = static_cast<int>(row_step)};
    }
    return std::nullopt;
}

/// A live matrix operand: its first element, and how BLAS can address it, if it can.
template <typename T>
struct MatrixRef {
    T                           *data{nullptr};
    std::optional<MatrixAddress> address;
};

/// The operand @p impl, or the block of it that starts @p offset elements in.
template <typename T>
[[nodiscard]] MatrixRef<T> matrix_ref(::einsums::detail::TensorImpl<T> &impl, std::ptrdiff_t offset = 0) {
    return {.data = impl.data() + offset, .address = matrix_address(impl)};
}

/// @copydoc matrix_ref
template <typename T>
[[nodiscard]] MatrixRef<T const> matrix_ref(::einsums::detail::TensorImpl<T> const &impl, std::ptrdiff_t offset = 0) {
    return {.data = impl.data() + offset, .address = matrix_address(impl)};
}

/// The same operand, read only.
template <typename T>
[[nodiscard]] MatrixRef<T const> as_const_ref(MatrixRef<T> const &ref) {
    return {.data = ref.data, .address = ref.address};
}

/// The arguments one column-major BLAS call takes for a product, minus pointers and prefactors.
struct ColumnMajorGemm {
    char trans_a{'N'}, trans_b{'N'}; ///< Flags of the first and second BLAS operand.
    int  m{0}, n{0}, k{0};
    int  lda{1}, ldb{1}, ldc{1};
    bool swap_ab{false}; ///< The product's B goes first and its A second.

    bool operator==(ColumnMajorGemm const &) const = default; ///< Field-wise.
};

/**
 * @brief Express ``C = op(A) op(B)`` over operands in any storage order as one column-major call.
 *
 * To BLAS a row-major matrix is its transpose. A product with a row-major C is therefore computed as
 * ``C^T = op(B)^T op(A)^T``, with A and B trading places and @p m and @p n with them. Either way an
 * operand stored in the other order than C has its flag flipped, and one that matches keeps it.
 *
 * An operand addressable in both orders takes C's, so a vector never forces a flip. When C is the
 * one addressable in both, column-major is tried first.
 *
 * @return Nothing when a complex operand would need a conjugate without a transpose, for which
 *         BLAS has no flag.
 */
template <typename T>
[[nodiscard]] std::optional<ColumnMajorGemm> normalize_gemm(char trans_a, char trans_b, int m, int n, int k, MatrixAddress a,
                                                            MatrixAddress b, MatrixAddress c) {
    struct Operand {
        char flag; ///< 0 when no flag expresses it.
        int  lead;
    };
    auto const attempt = [&](MatrixLayout target) -> std::optional<ColumnMajorGemm> {
        auto const lead_as_target = [target](MatrixAddress x, int rows, int cols) {
            return x.layout == MatrixLayout::Either ? std::max(target == MatrixLayout::Column ? rows : cols, 1) : x.lead;
        };
        auto const operand = [&](char flag, MatrixAddress x, int op_rows, int op_cols) -> Operand {
            char const lower = static_cast<char>(std::tolower(static_cast<unsigned char>(flag)));
            char const out   = x.layout == MatrixLayout::Either || x.layout == target
                                   ? lower
                                   : ::einsums::linear_algebra::detail::flipped_layout_flag<T>(lower);
            int const  rows  = lower == 'n' ? op_rows : op_cols;
            int const  cols  = lower == 'n' ? op_cols : op_rows;
            return {.flag = static_cast<char>(std::toupper(static_cast<unsigned char>(out))), .lead = lead_as_target(x, rows, cols)};
        };
        Operand const left  = operand(trans_a, a, m, k);
        Operand const right = operand(trans_b, b, k, n);
        if (left.flag == 0 || right.flag == 0) {
            return std::nullopt;
        }
        int const ldc = lead_as_target(c, m, n);
        if (target == MatrixLayout::Row) {
            return ColumnMajorGemm{.trans_a = right.flag,
                                   .trans_b = left.flag,
                                   .m       = n,
                                   .n       = m,
                                   .k       = k,
                                   .lda     = right.lead,
                                   .ldb     = left.lead,
                                   .ldc     = ldc,
                                   .swap_ab = true};
        }
        return ColumnMajorGemm{
            .trans_a = left.flag, .trans_b = right.flag, .m = m, .n = n, .k = k, .lda = left.lead, .ldb = right.lead, .ldc = ldc};
    };

    if (c.layout != MatrixLayout::Either) {
        return attempt(c.layout);
    }
    auto const as_columns = attempt(MatrixLayout::Column);
    return as_columns ? as_columns : attempt(MatrixLayout::Row);
}

/// @overload Over live operands: nothing also when BLAS cannot address one of them.
template <typename T>
[[nodiscard]] std::optional<ColumnMajorGemm> normalize_gemm(char trans_a, char trans_b, int m, int n, int k, MatrixRef<T const> const &a,
                                                            MatrixRef<T const> const &b, MatrixRef<T> const &c) {
    if (!a.address || !b.address || !c.address) {
        return std::nullopt;
    }
    return normalize_gemm<T>(trans_a, trans_b, m, n, k, *a.address, *b.address, *c.address);
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
