//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file RowMajorBatchedGemm.cpp
/// @brief Batched products over row-major operands, and over operands whose layout moves after capture.
///
/// `blas::gemm_batch` is column-major only. A row-major operand handed to it with its row stride as
/// the leading dimension aborts inside BLAS when the matrix is not square, and when it is square
/// computes a different product without a word. So every case here compares numbers, and every
/// layout case runs a square shape beside a non-square one.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Detail/BatchedGemm.hpp>
#include <Einsums/ComputeGraph/Detail/BlasAddressable.hpp>
#include <Einsums/ComputeGraph/GraphIR.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <array>
#include <complex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
using einsums::testing::reference_einsum;
using einsums::testing::require_tensors_close;
namespace cg = einsums::compute_graph;

namespace {

struct Shape {
    size_t m, n, k;
};

/// A random @p rows x @p cols matrix stored in the asked-for order.
template <typename T>
RuntimeTensor<T> random_matrix(std::string const &name, size_t rows, size_t cols, bool row_major) {
    auto const       values = create_random_tensor<T>(name, rows, cols);
    RuntimeTensor<T> out(name, std::vector<size_t>{rows, cols}, row_major);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            out(i, j) = values(i, j);
        }
    }
    return out;
}

/// Which operands are row-major.
struct Layouts {
    bool a, b, c;
};

template <typename T>
struct Batch {
    std::vector<RuntimeTensor<T>> a, b, c;

    void add(Shape s, Layouts rows, bool trans_a = false, bool trans_b = false) {
        a.push_back(random_matrix<T>("a", trans_a ? s.k : s.m, trans_a ? s.m : s.k, rows.a));
        b.push_back(random_matrix<T>("b", trans_b ? s.n : s.k, trans_b ? s.k : s.n, rows.b));
        c.push_back(random_matrix<T>("c", s.m, s.n, rows.c));
    }

    [[nodiscard]] std::vector<RuntimeTensor<T> const *> a_list() const { return pointers(a); }
    [[nodiscard]] std::vector<RuntimeTensor<T> const *> b_list() const { return pointers(b); }
    [[nodiscard]] std::vector<RuntimeTensor<T> *>       c_list() {
        std::vector<RuntimeTensor<T> *> out;
        for (auto &t : c) {
            out.push_back(&t);
        }
        return out;
    }

    /// What `c = 1.5 op(a) op(b) + 0.5 c` leaves in every destination, by the brute-force oracle.
    [[nodiscard]] auto expected(bool trans_a = false, bool trans_b = false) const {
        std::string const spec = std::string("ij <- ") + (trans_a ? "ki" : "ik") + " ; " + (trans_b ? "jk" : "kj");
        std::vector<decltype(reference_einsum(spec, T{0.5}, c[0], T{1.5}, a[0], b[0]))> out;
        for (size_t i = 0; i < a.size(); ++i) {
            out.push_back(reference_einsum(spec, T{0.5}, c[i], T{1.5}, a[i], b[i]));
        }
        return out;
    }

    template <typename Refs>
    void require(Refs const &refs) const {
        for (size_t i = 0; i < c.size(); ++i) {
            INFO("member " << i);
            require_tensors_close(c[i], refs[i]);
        }
    }

  private:
    static std::vector<RuntimeTensor<T> const *> pointers(std::vector<RuntimeTensor<T>> const &from) {
        std::vector<RuntimeTensor<T> const *> out;
        for (auto const &t : from) {
            out.push_back(&t);
        }
        return out;
    }
};

template <typename T>
void capture_products(cg::Graph &graph, Batch<T> &batch, std::string const &spec = "ij <- ik ; kj") {
    cg::CaptureGuard const guard(graph);
    for (size_t i = 0; i < batch.a.size(); ++i) {
        cg::einsum(std::string_view{spec}, T{0.5}, &batch.c[i], T{1.5}, batch.a[i], batch.b[i]);
    }
}

size_t count_kind(cg::Graph const &graph, cg::OpKind kind) {
    size_t n = 0;
    for (auto const &node : graph.nodes()) {
        n += node.kind == kind ? 1 : 0;
    }
    return n;
}

Shape shape_of(int which) {
    return std::array<Shape, 3>{Shape{5, 3, 4}, Shape{6, 6, 6}, Shape{2, 7, 3}}[static_cast<size_t>(which)];
}

} // namespace

TEMPLATE_LIST_TEST_CASE("GEMMBatching: row-major products batch under the default passes and stay exact",
                        "[ComputeGraph][GEMMBatching][RowMajor]", testing::AllScalarTypes) {
    using T          = TestType;
    auto const shape = shape_of(GENERATE(0, 1, 2));
    INFO("shape " << shape.m << "x" << shape.n << "x" << shape.k);

    Batch<T> batch;
    for (int i = 0; i < 3; ++i) {
        batch.add(shape, {true, true, true});
    }
    auto const refs = batch.expected();

    cg::Graph graph("row_major");
    capture_products(graph, batch);
    auto manager = cg::PassManager::create_default();
    graph.apply(manager);
    CHECK(count_kind(graph, cg::OpKind::BatchedGemm) == 1);
    graph.execute();
    batch.require(refs);
}

TEMPLATE_LIST_TEST_CASE("grouped_batched_gemm: a rebind to another leading dimension is read from the live operand",
                        "[ComputeGraph][GroupedBatchedGemm][Rebind]", testing::AllScalarTypes) {
    // The plan used to keep the leading dimensions of the capture, so a slice of a wider store was
    // strided as if it were dense.
    using T = TestType;
    Batch<T> batch;
    batch.add({5, 3, 4}, {false, false, false});
    batch.add({5, 3, 4}, {false, false, false});
    batch.add({6, 6, 6}, {false, false, false});

    cg::Graph graph("grouped_rebind_lda");
    {
        cg::CaptureGuard const guard(graph);
        cg::grouped_batched_gemm(1.5, batch.a_list(), batch.b_list(), 0.5, batch.c_list());
    }

    // One member of the first shape group moves and the other does not, so the group no longer
    // shares a leading dimension.
    auto store_a = random_matrix<T>("store_a", 11, 4, false);
    auto store_c = random_matrix<T>("store_c", 13, 6, false);
    auto new_a   = store_a(Range{1, 6}, AllT{});
    auto new_c   = store_c(Range{1, 7}, AllT{});

    auto refs = batch.expected();
    refs[1]   = reference_einsum("ij <- ik ; kj", T{0.5}, batch.c[1], T{1.5}, new_a, batch.b[1]);
    refs[2]   = reference_einsum("ij <- ik ; kj", T{0.5}, new_c, T{1.5}, batch.a[2], batch.b[2]);

    auto const a_id = graph.nodes()[0].inputs[2];
    auto const c_id = graph.nodes()[0].outputs[2];
    graph.rebind(a_id, new_a);
    graph.rebind(c_id, new_c);
    graph.execute();

    require_tensors_close(batch.c[0], refs[0]);
    require_tensors_close(batch.c[1], refs[1]);
    require_tensors_close(new_c, refs[2]);
}

// ── The layout rule itself ──────────────────────────────────────────────────

TEST_CASE("matrix_address: strides decide the storage order, and extent-one axes constrain nothing", "[ComputeGraph][RowMajor]") {
    using cg::MatrixLayout;
    using cg::detail::matrix_address;
    using cg::detail::MatrixAddress;
    using Impl = einsums::detail::TensorImpl<double>;
    using Dims = ShapeVector<size_t>;

    std::vector<double> buffer(256);
    auto const          address = [&](size_t rows, size_t cols, size_t row_step, size_t col_step) {
        return matrix_address(Impl(buffer.data(), Dims{rows, cols}, Dims{row_step, col_step}));
    };

    CHECK(address(5, 3, 1, 5) == MatrixAddress{MatrixLayout::Column, 5});
    CHECK(address(5, 3, 1, 9) == MatrixAddress{MatrixLayout::Column, 9});
    CHECK(address(5, 3, 3, 1) == MatrixAddress{MatrixLayout::Row, 3});
    CHECK(address(5, 3, 7, 1) == MatrixAddress{MatrixLayout::Row, 7});
    // Square and dense: nothing but the strides tells the two apart.
    CHECK(address(4, 4, 1, 4) == MatrixAddress{MatrixLayout::Column, 4});
    CHECK(address(4, 4, 4, 1) == MatrixAddress{MatrixLayout::Row, 4});

    // One row or one column stored contiguously reads the same either way.
    CHECK(address(1, 6, 1, 1)->layout == MatrixLayout::Either);
    CHECK(address(6, 1, 1, 6)->layout == MatrixLayout::Either);
    CHECK(address(1, 1, 9, 9)->layout == MatrixLayout::Either);
    CHECK(address(0, 4, 1, 0)->layout == MatrixLayout::Either);
    // One that is not contiguous is a slice of a matrix stored the other way.
    CHECK(address(1, 6, 1, 8) == MatrixAddress{MatrixLayout::Column, 8});
    CHECK(address(6, 1, 8, 1) == MatrixAddress{MatrixLayout::Row, 8});

    // No unit stride, and strides that overlap.
    CHECK_FALSE(address(5, 4, 3, 15).has_value());
    CHECK_FALSE(address(5, 4, 1, 3).has_value());
}

TEMPLATE_LIST_TEST_CASE("run_batched_gemm: every storage order, flag and shape", "[ComputeGraph][RowMajor]", testing::AllScalarTypes) {
    using T = TestType;
    using cg::detail::MatrixRef;
    auto const flag = [](int i) { return "NTC"[i]; };

    for (Shape const s :
         {Shape{5, 3, 4}, Shape{4, 4, 4}, Shape{1, 3, 4}, Shape{5, 1, 4}, Shape{5, 3, 1}, Shape{1, 1, 1}, Shape{20, 17, 18}}) {
        for (int mix = 0; mix < 8; ++mix) {
            for (int fa = 0; fa < 3; ++fa) {
                for (int fb = 0; fb < 3; ++fb) {
                    Layouts const rows{(mix & 1) != 0, (mix & 2) != 0, (mix & 4) != 0};
                    INFO(s.m << "x" << s.n << "x" << s.k << " rows " << rows.a << rows.b << rows.c << " flags " << flag(fa) << flag(fb));
                    Batch<T> batch;
                    batch.add(s, rows, fa != 0, fb != 0);
                    batch.add(s, rows, fa != 0, fb != 0);

                    // The oracle takes a conjugated operand as a conjugated copy.
                    Batch<T> plain;
                    plain.c              = batch.c;
                    auto const conj_copy = [](std::vector<RuntimeTensor<T>> const &from, bool conj) {
                        std::vector<RuntimeTensor<T>> out = from;
                        if constexpr (IsComplexV<T>) {
                            for (auto &t : out) {
                                for (size_t i = 0; conj && i < t.size(); ++i) {
                                    t.data()[i] = std::conj(t.data()[i]);
                                }
                            }
                        }
                        return out;
                    };
                    plain.a         = conj_copy(batch.a, fa == 2);
                    plain.b         = conj_copy(batch.b, fb == 2);
                    auto const refs = plain.expected(fa != 0, fb != 0);

                    cg::BatchedGemmDescriptor d;
                    d.m            = static_cast<int>(s.m);
                    d.n            = static_cast<int>(s.n);
                    d.k            = static_cast<int>(s.k);
                    d.trans_a      = flag(fa);
                    d.trans_b      = flag(fb);
                    d.alpha        = 1.5;
                    d.beta         = 0.5;
                    d.batch_count  = 2;
                    d.scalar       = cg::blas_scalar_of<T>();
                    auto const run = [&] {
                        cg::detail::run_batched_gemm<T>(
                            d, [&](int i) { return cg::detail::matrix_ref(std::as_const(batch.a[i]).impl()); },
                            [&](int i) { return cg::detail::matrix_ref(std::as_const(batch.b[i]).impl()); },
                            [&](int i) { return cg::detail::matrix_ref(batch.c[i].impl()); });
                    };

                    // A conjugate without a transpose is what BLAS has no flag for. A vector is never
                    // in the way, since it reads the same in both orders.
                    bool const matrices   = s.m > 1 && s.n > 1 && s.k > 1;
                    bool const impossible = IsComplexV<T> && ((fa == 2 && rows.a != rows.c) || (fb == 2 && rows.b != rows.c));
                    if (impossible && matrices) {
                        REQUIRE_THROWS_AS(run(), std::invalid_argument);
                    } else if (!impossible) {
                        run();
                        batch.require(refs);
                    }
                }
            }
        }
    }
}

// ── The entry points ────────────────────────────────────────────────────────

TEMPLATE_LIST_TEST_CASE("batched and grouped gemm: row-major operands, eager and captured", "[ComputeGraph][GroupedBatchedGemm][RowMajor]",
                        testing::AllScalarTypes) {
    using T            = TestType;
    bool const trans_a = GENERATE(false, true);
    bool const trans_b = GENERATE(false, true);
    int const  mix     = GENERATE(range(0, 8));
    Layouts    rows{(mix & 1) != 0, (mix & 2) != 0, (mix & 4) != 0};
    bool const captured = GENERATE(false, true);
    INFO("rows " << rows.a << rows.b << rows.c << " trans " << trans_a << trans_b << " captured " << captured);

    auto const run = [captured](auto const &call) {
        if (!captured) {
            call();
            return;
        }
        cg::Graph graph("batched");
        {
            cg::CaptureGuard const guard(graph);
            call();
        }
        REQUIRE(graph.num_nodes() == 1);
        graph.execute();
    };

    for (int which = 0; which < 3; ++which) {
        Batch<T> uniform;
        uniform.add(shape_of(which), rows, trans_a, trans_b);
        uniform.add(shape_of(which), rows, trans_a, trans_b);
        auto const refs = uniform.expected(trans_a, trans_b);
        run([&] { cg::batched_gemm(1.5, uniform.a_list(), uniform.b_list(), 0.5, uniform.c_list(), trans_a, trans_b); });
        uniform.require(refs);
    }

    // The grouped form takes members of different shapes and different storage orders together.
    Batch<T> mixed;
    for (int which = 0; which < 3; ++which) {
        mixed.add(shape_of(which), rows, trans_a, trans_b);
        mixed.add(shape_of(which), {!rows.a, !rows.b, !rows.c}, trans_a, trans_b);
        mixed.add(shape_of(which), rows, trans_a, trans_b);
    }
    auto const refs = mixed.expected(trans_a, trans_b);
    run([&] { cg::grouped_batched_gemm(1.5, mixed.a_list(), mixed.b_list(), 0.5, mixed.c_list(), trans_a, trans_b); });
    mixed.require(refs);
}

TEST_CASE("batched_gemm: members of different storage orders are refused by name", "[ComputeGraph][GEMMBatching][RowMajor]") {
    Batch<double> batch;
    batch.add({6, 6, 6}, {false, false, false});
    batch.add({6, 6, 6}, {false, true, false});
    REQUIRE_THROWS_WITH(cg::batched_gemm(1.0, batch.a_list(), batch.b_list(), 0.0, batch.c_list()),
                        Catch::Matchers::ContainsSubstring("member 1 disagrees on the storage order of B"));
}

TEMPLATE_LIST_TEST_CASE("blocked gemm: row blocks of a row-major base", "[ComputeGraph][GroupedBatchedGemm][RowMajor]",
                        testing::AllScalarTypes) {
    using T            = TestType;
    constexpr size_t m = 5, n = 3, k = 4, count = 4;
    bool const       grouped  = GENERATE(false, true);
    bool const       captured = GENERATE(false, true);

    Batch<T> batch;
    for (size_t i = 0; i < count; ++i) {
        batch.add({m, n, k}, {i % 2 == 0 && grouped, true, true});
    }
    // Two blocks side by side in each row of blocks would interleave, so the base is one block wide
    // and two columns wider than the block: the leading dimension is not the block's.
    auto       base  = random_matrix<T>("base", m * count, n + 2, true);
    auto const start = base;

    std::vector<size_t> offsets;
    for (size_t i = 0; i < count; ++i) {
        offsets.push_back((count - 1 - i) * m * (n + 2) + 1);
    }
    std::vector<decltype(reference_einsum("ij <- ik ; kj", T{0.5}, batch.c[0], T{1.5}, batch.a[0], batch.b[0]))> refs;
    for (size_t i = 0; i < count; ++i) {
        size_t const top = (count - 1 - i) * m;
        refs.push_back(
            reference_einsum("ij <- ik ; kj", T{0.5}, start(Range{top, top + m}, Range{1, 1 + n}), T{1.5}, batch.a[i], batch.b[i]));
    }

    auto const call = [&] {
        if (grouped) {
            cg::grouped_batched_gemm_blocked(1.5, batch.a_list(), batch.b_list(), 0.5, std::vector<RuntimeTensor<T> *>(count, &base),
                                             offsets);
        } else {
            cg::batched_gemm_blocked(1.5, batch.a_list(), batch.b_list(), 0.5, &base, offsets, m, n);
        }
    };
    if (captured) {
        cg::Graph graph("blocked");
        {
            cg::CaptureGuard const guard(graph);
            call();
        }
        graph.execute();
    } else {
        call();
    }

    for (size_t i = 0; i < count; ++i) {
        size_t const top = (count - 1 - i) * m;
        INFO("block " << i);
        require_tensors_close(base(Range{top, top + m}, Range{1, 1 + n}), refs[i]);
    }
    // The columns either side of the blocks are untouched.
    for (size_t row = 0; row < m * count; ++row) {
        REQUIRE(base(row, 0) == start(row, 0));
        REQUIRE(base(row, n + 1) == start(row, n + 1));
    }
}

TEST_CASE("blocked gemm: bounds and overlap follow the base's storage order", "[ComputeGraph][GroupedBatchedGemm][RowMajor]") {
    // 2 x 6 products: legal in a row-major base of 6 columns, though its 6 columns would not fit a
    // column-major base's leading dimension of 4 rows read the wrong way round.
    Batch<double> batch;
    batch.add({2, 6, 3}, {true, true, true});
    batch.add({2, 6, 3}, {true, true, true});
    RuntimeTensor<double> base("base", std::vector<size_t>{4, 6}, /*row_major=*/true);
    base.zero();
    std::vector<RuntimeTensor<double> *> const bases(2, &base);

    REQUIRE_NOTHROW(cg::grouped_batched_gemm_blocked(1.0, batch.a_list(), batch.b_list(), 0.0, bases, {0, 12}));
    REQUIRE_NOTHROW(cg::batched_gemm_blocked(1.0, batch.a_list(), batch.b_list(), 0.0, &base, {0, 12}, 2, 6));
    // One row short of fitting.
    REQUIRE_THROWS_AS(cg::batched_gemm_blocked(1.0, batch.a_list(), batch.b_list(), 0.0, &base, {0, 18}, 2, 6), std::out_of_range);
    REQUIRE_THROWS_AS(cg::grouped_batched_gemm_blocked(1.0, batch.a_list(), batch.b_list(), 0.0, bases, {0, 18}), std::out_of_range);
    // Rows [0, 2) and [1, 3) share row 1.
    REQUIRE_THROWS_WITH(cg::grouped_batched_gemm_blocked(1.0, batch.a_list(), batch.b_list(), 0.0, bases, {0, 6}),
                        Catch::Matchers::ContainsSubstring("overlap (rows [0, 2) and [1, 3))"));
}

// ── The pass, and layouts that move after it ────────────────────────────────

TEMPLATE_LIST_TEST_CASE("GEMMBatching: products of different storage orders form separate batches",
                        "[ComputeGraph][GEMMBatching][RowMajor]", testing::AllScalarTypes) {
    using T = TestType;
    // Square, so that every leading dimension is the same and only the layout tells members apart.
    Batch<T> batch;
    for (int mix = 0; mix < 8; ++mix) {
        Layouts const rows{(mix & 1) != 0, (mix & 2) != 0, (mix & 4) != 0};
        batch.add({6, 6, 6}, rows, false, true);
        batch.add({6, 6, 6}, rows, false, true);
    }
    auto const refs = batch.expected(false, true);

    cg::Graph graph("mixed_layouts");
    capture_products(graph, batch, "ij <- ik ; jk");
    auto [modified, pass] = graph.template apply<cg::passes::GEMMBatching>();
    REQUIRE(modified);
    CHECK(pass.num_batches() == 8);
    CHECK(pass.total_batched() == 16);
    graph.execute();
    batch.require(refs);
}

TEMPLATE_LIST_TEST_CASE("GEMMBatching: a batch follows a rebind of every member to the other storage order",
                        "[ComputeGraph][GEMMBatching][RowMajor][Rebind]", testing::AllScalarTypes) {
    using T = TestType;
    Batch<T> columns, rows;
    for (int i = 0; i < 2; ++i) {
        columns.add({5, 3, 4}, {false, false, false});
        rows.add({5, 3, 4}, {true, true, true});
    }
    auto const refs = rows.expected();

    cg::Graph graph("rebind_layout");
    capture_products(graph, columns);
    graph.template apply<cg::passes::GEMMBatching>();
    REQUIRE(count_kind(graph, cg::OpKind::BatchedGemm) == 1);
    for (size_t i = 0; i < 2; ++i) {
        graph.rebind(columns.a[i], rows.a[i]);
        graph.rebind(columns.b[i], rows.b[i]);
        graph.rebind(columns.c[i], rows.c[i]);
    }
    graph.execute();
    rows.require(refs);
}

TEST_CASE("GEMMBatching: a rebind that splits a batch is refused at execution, naming the member",
          "[ComputeGraph][GEMMBatching][RowMajor][Rebind]") {
    Batch<double> batch;
    for (int i = 0; i < 3; ++i) {
        batch.add({6, 6, 6}, {false, false, false});
    }
    cg::Graph graph("rebind_split");
    capture_products(graph, batch);
    graph.apply<cg::passes::GEMMBatching>();
    REQUIRE(count_kind(graph, cg::OpKind::BatchedGemm) == 1);

    // Square, so BLAS would accept the row-major tensor and multiply by its transpose.
    auto other = random_matrix<double>("other", 6, 6, true);
    graph.rebind(batch.b[1], other);
    REQUIRE_THROWS_WITH(graph.execute(), Catch::Matchers::ContainsSubstring("member 1 does not share the storage order"));
}

TEMPLATE_LIST_TEST_CASE("GEMMBatching: a saved row-major graph batches and computes as the captured one does",
                        "[ComputeGraph][GEMMBatching][RowMajor][SaveLoad]", testing::AllScalarTypes) {
    using T = TestType;
    Batch<T> batch;
    batch.add({6, 6, 6}, {true, true, true});
    batch.add({6, 6, 6}, {true, true, true});
    for (size_t i = 0; i < 2; ++i) {
        batch.a[i].set_name("a" + std::to_string(i));
        batch.b[i].set_name("b" + std::to_string(i));
        batch.c[i].set_name("c" + std::to_string(i));
    }
    auto const refs = batch.expected();

    cg::Graph graph("saved_rows");
    capture_products(graph, batch);
    auto const text = cg::save_graph_string(graph);
    REQUIRE(text.has_value());
    auto loaded = cg::load_graph_string(*text);
    REQUIRE(loaded.has_value());

    loaded->bind("a0", batch.a[0], "b0", batch.b[0], "c0", batch.c[0], "a1", batch.a[1], "b1", batch.b[1], "c1", batch.c[1]);
    auto [modified, pass] = loaded->template apply<cg::passes::GEMMBatching>();
    REQUIRE(modified);
    CHECK(pass.num_batches() == 1);
    loaded->execute();
    batch.require(refs);
}
