//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/ComputeGraph/BoundExpr.hpp>
#include <Einsums/ComputeGraph/EinsumSpec.hpp>
#include <Einsums/ComputeGraph/ElementExpr.hpp>
#include <Einsums/ComputeGraph/PredExpr.hpp>
#include <Einsums/ComputeGraph/TensorHandle.hpp>
#include <Einsums/ComputeGraph/TensorSlot.hpp>
#include <Einsums/ComputeGraphTypes/Descriptors.hpp>
#include <Einsums/ComputeGraphTypes/Enums.hpp>
#include <Einsums/ComputeGraphTypes/Ids.hpp>
#include <Einsums/ComputeGraphTypes/Spaces.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

class Graph; // Forward declaration for ConditionalDescriptor/LoopDescriptor

// NodeId, OpKind, Target, and simple descriptor types are now defined in
// <Einsums/ComputeGraphTypes/Enums.hpp>, <Einsums/ComputeGraphTypes/Ids.hpp>,
// and <Einsums/ComputeGraphTypes/Descriptors.hpp>.

/**
 * @brief One operand of a GEMM-shaped einsum, recorded as data.
 *
 * @par Why the leading dimension is only a hint
 * @ref leading_dim is a SNAPSHOT, taken when the hint was derived. It exists
 * so a planning pass can compare operand layouts across candidate nodes
 * *before* anything executes, which is what @ref passes::GEMMBatching does to
 * decide whether one ``gemm_batch`` call can address a whole group.
 *
 * It is never what the batch actually runs on. ``Graph::rebind`` accepts any
 * tensor of matching rank and dims, so a rebind to a column slice of a larger
 * store legitimately changes the leading dimension without changing anything
 * the hint records; the batched executor therefore re-derives every leading
 * dimension and storage order from the live @c TensorImpl at execute time and
 * the snapshot is not consulted again. A rebind that moves every member of a
 * formed batch to another layout therefore still computes correctly. One that
 * moves only some leaves no single call for the batch, and executing it throws.
 *
 * The identity that survives a rebind is @ref id, which is why the operand is
 * recorded as an id rather than as a pointer or a closure over one.
 */
struct GemmOperand {
    TensorId id{0};          ///< The operand's tensor id. Resolution happens at execute, through the graph's slot.
    int      leading_dim{0}; ///< Capture-time leading dimension. A PLANNING HINT; see the class note.
    /// Capture-time storage order, the one @ref leading_dim belongs to. Not written to a saved
    /// graph: the loader takes it from the operands.
    MatrixLayout layout{MatrixLayout::Column};

    bool operator==(GemmOperand const &) const = default; ///< Field-wise.
};

/**
 * @brief BLAS-level batching hint for 2D×2D→2D einsums.
 *
 * Populated when a contraction matches the GEMM pattern (two rank-2 inputs,
 * one rank-2 output, one link index, and strides BLAS can address in row- or
 * column-major order). The GEMMBatching pass reads this to decide which einsums
 * can be collapsed into a single `blas::gemm_batch` call, and ThreadPlanning
 * reads m/n/k to size a node. Non-GEMM contractions leave
 * ``gemm_hint == nullptr``.
 *
 * Every field is DATA, so an einsum node stays reconstructible
 * (@ref is_reconstructible). The batched executor resolves live geometry
 * through the graph's slots, so ``rebind`` and ``redirect_slot`` are honored.
 *
 * @see derive_gemm_hint, the single derivation both capture and
 *      @ref Graph::make_einsum_node use.
 */
struct GemmHint {
    BlasScalar  scalar;       ///< Element type for gemm_batch dispatch.
    int         m{0};         ///< Rows of C (and A if trans_a=='N').
    int         n{0};         ///< Cols of C (and B if trans_b=='N').
    int         k{0};         ///< Link dimension.
    char        trans_a{'N'}; ///< Transpose flag for A derived from its index order.
    char        trans_b{'N'}; ///< Transpose flag for B.
    GemmOperand a;            ///< Left input.
    GemmOperand b;            ///< Right input.
    GemmOperand c;            ///< Destination.

    bool operator==(GemmHint const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for Einsum nodes, enabling optimization passes.
 *
 * Stores the contraction pattern (which indices belong to A, B, C, which are
 * link/target indices) and the scalar prefactors. This metadata is used by:
 * - ScaleAbsorption to spot dead scales (einsum with c_prefactor == 0 overwrites them)
 * - CSE to detect duplicate computations
 * - ContractionPlanning to detect and restructure GEMM chains
 *
 * @see packed_gemm::ContractionSpec for the contraction topology format
 */
struct EinsumDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "EinsumDescriptor";
    packed_gemm::ContractionSpec      spec;                    ///< Contraction topology: index lists, link/target classification
    PrefactorScalar                   c_prefactor{double{0}};  ///< C prefactor
    PrefactorScalar                   ab_prefactor{double{1}}; ///< AB prefactor
    bool                              conj_a{false};           ///< Whether to conjugate A (for complex types)
    bool                              conj_b{false};           ///< Whether to conjugate B (for complex types)

    /// Permutation (antisymmetrizer) operators this contraction is wrapped in,
    /// as the spec wrote them. Empty for every contraction that names none.
    ///
    /// The GROUPS are stored rather than the expanded terms, because what a pass
    /// wants to ask is "is this the full antisymmetrizer over {i,j,k}", which is
    /// a one-line check against a partition and a tedious reconstruction from
    /// six permutation vectors. @ref expand_permutation_operators turns them
    /// into terms, deterministically, wherever terms are what is needed.
    /// @versionadded{2.0.0}
    std::vector<PermutationOperator> operators;

    /// BLAS-level batching hint; present only for 2D×2D→2D contractions
    /// with one link index. Read by the GEMMBatching pass.
    std::optional<GemmHint> gemm_hint;

    /// This node's packed-GEMM memo, the same object the executor lambda holds. Shared, unlike
    /// every other field: it is a cache of how to run the contraction, not part of what the node
    /// computes, so a node and its executor may both write it.
    ///
    /// A plan-time pass needs somewhere to write the node's kernel route (@ref
    /// packed_gemm::KernelRoute), and the site is where the dispatch already
    /// looks. One site per node, so writing a route through this handle settles
    /// it for this node and no other.
    std::shared_ptr<packed_gemm::ContractionSite> site;

    /// Index space bound to each index letter of THIS contraction, sorted by letter.
    ///
    /// Derived at capture (and rebuilt whenever a pass reconstructs the node) by walking every
    /// operand's index letters against that operand's @ref TensorHandle::spaces. A space is a
    /// property of a tensor SLOT, not of a letter globally, so the same letter may legitimately
    /// range over different spaces in different contractions of one program; this field is the
    /// per-node resolution of that, which is why it sits beside the index lists rather than in
    /// @ref spec.
    ///
    /// Empty when no operand of the node carries an annotation, which is every node of an
    /// unannotated program. A letter that only ever met unannotated slots gets no entry, so a
    /// partially annotated program yields a partial map rather than a wrong one.
    ///
    /// Deliberately NOT part of @ref packed_gemm::ContractionSpec: that type's ``operator==`` is
    /// a plan-cache key, and a semantic annotation must never split a cache entry.
    ///
    /// @see space_for_letter
    std::vector<std::pair<std::string, SpaceId>> letter_spaces;

    /**
     * @brief The space bound to one index letter of this contraction.
     * @param[in] letter The index letter to look up.
     * @return The bound space, or an empty optional when the letter carries no annotation.
     */
    [[nodiscard]] EINSUMS_EXPORT std::optional<SpaceId> space_for_letter(std::string_view letter) const;

    /// Field-wise; the packed-GEMM memo compares by identity.
    bool operator==(EinsumDescriptor const &) const = default;
};

/// The scalars of every kind whose operation is ``dst = alpha*<source> + beta*dst``.
///
/// A tiled element-wise descriptor holds one, and its executor a copy of it. Not every kind uses
/// both halves: a tiled Scale or Axpy is an in-place update with no destination prefactor, so
/// @ref beta stays at its default there.
struct ElementwiseParams {
    PrefactorScalar alpha{double{1}}; ///< Prefactor on the source operand(s).
    PrefactorScalar beta{double{0}};  ///< Prefactor on the destination (0 = pure overwrite).

    bool operator==(ElementwiseParams const &) const = default; ///< Field-wise.
};

/// Metadata for Axpby nodes (Y = alpha*X + beta*Y). Prefactors are type-erased
/// (PrefactorScalar) so complex axpby folds exactly, matching EinsumDescriptor.
struct AxpbyDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "AxpbyDescriptor";
    PrefactorScalar                   alpha{double{1}}; ///< Prefactor on X.
    PrefactorScalar                   beta{double{0}};  ///< Prefactor on Y.

    bool operator==(AxpbyDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::Scale nodes: ``A *= factor``.
 *
 * Used by ScaleAbsorption to detect scales a following overwrite makes dead,
 * and by ElementWiseFusion to merge consecutive scales of one tensor.
 *
 * @ref factor is a @ref PrefactorScalar, not a @c double, so a complex scale
 * records exactly what the executor applies (CSE and ScaleAbsorption compare
 * and fold it).
 */
struct ScaleDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "ScaleDescriptor";
    PrefactorScalar                   factor{double{1}}; ///< The scaling factor.

    bool operator==(ScaleDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::Permute nodes.
 *
 * Stores the alpha/beta prefactors: C = beta * C + alpha * permute(A).
 *
 * The scalars are @ref PrefactorScalar, as for every other prefactor-bearing
 * descriptor, so a complex permute records exactly what its executor will apply.
 * They were once @c double, filled from @c alpha.real() at capture, which made
 * `alpha = 1+3i` read back as a plain `1.0`: PermuteFusion saw a pure axis
 * reorder and fused the permute away, dropping the imaginary part, and CSE
 * merged permutes that differ only in it.
 */
struct PermuteDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "PermuteDescriptor";
    PrefactorScalar                   alpha{double{1}}; ///< Prefactor for the source tensor.
    PrefactorScalar                   beta{double{0}};  ///< Prefactor for the destination tensor (0 = overwrite).
    std::vector<std::string>          c_indices;        ///< Output index names (e.g., {"j","i"}).
    std::vector<std::string>          a_indices;        ///< Input index names (e.g., {"i","j"}).

    /// Permutation (antisymmetrizer) operators this permute is wrapped in.
    /// @see EinsumDescriptor::operators
    /// @versionadded{2.0.0}
    std::vector<PermutationOperator> operators;

    bool operator==(PermuteDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::UnaryEinsum: ``C = c_prefactor*C + a_prefactor*einsum(A)``.
 *
 * A one-operand einsum: a letter repeated in @ref a_indices walks those axes together (a
 * diagonal), and a letter of A absent from @ref c_indices is summed (a trace or partial trace).
 *
 * Its own type rather than a @ref PermuteDescriptor with repeated letters: passes probe
 * ``get_if<PermuteDescriptor>`` and treat what they find as a bijection on elements, which a
 * diagonal or a trace is not.
 * @versionadded{2.0.0}
 */
struct UnaryEinsumDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "UnaryEinsumDescriptor";
    PrefactorScalar                   c_prefactor{double{0}}; ///< Prefactor on the destination (0 = overwrite).
    PrefactorScalar                   a_prefactor{double{1}}; ///< Prefactor on the reduced operand.
    std::vector<std::string>          c_indices;              ///< Output index names, each once.
    std::vector<std::string>          a_indices;              ///< Operand index names, repeats allowed.
    bool                              conj_a{false};          ///< Whether to conjugate A (a no-op for real types).

    bool operator==(UnaryEinsumDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::DenominatorEinsum, an einsum whose divided operand is divided
 *        element by element by a separable denominator it never stores.
 *
 * With one operand it computes ``C = c_prefactor*C + prefactor*einsum(A / D)``, and with two
 * ``C = c_prefactor*C + prefactor*einsum(A ; B / D)`` (or ``A / D ; B`` when @ref divided_operand
 * is 0), where ``D = sum_k denominator_coefficients[k] * e_k[denominator_indices[k]]`` and e_k is
 * the k-th energy vector the node reads after its operands. D is formed per element in the order
 * ``cg::outer_sum`` forms it, so each quotient matches the stored chain's.
 *
 * Only the DenominatorFusion pass writes one, in the resource phase, so the kind is built but
 * never saved: a saved graph holds the outer sum, the division and the consumer it replaced.
 * @versionadded{2.0.0}
 */
struct DenominatorEinsumDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData.
    static constexpr std::string_view descriptor_name = "DenominatorEinsumDescriptor";
    PrefactorScalar                   c_prefactor{double{0}};   ///< Prefactor on the destination (0 = overwrite).
    PrefactorScalar                   prefactor{double{1}};     ///< Prefactor on the weighted sum.
    std::vector<std::string>          c_indices;                ///< Output index names, each once.
    std::vector<std::string>          a_indices;                ///< A's index names, each once.
    std::vector<std::string>          b_indices;                ///< B's index names; empty for the one-operand form.
    std::size_t                       divided_operand{0};       ///< Which operand D divides: 0 for A, 1 for B.
    std::vector<std::string>          denominator_indices;      ///< The letter each energy vector runs along, one per vector.
    std::vector<double>               denominator_coefficients; ///< The signed weight of each energy vector.

    bool operator==(DenominatorEinsumDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for the DENSE element-wise binary kinds,
 *        @ref OpKind::DirectProduct and @ref OpKind::DirectDivision.
 *
 * Both compute ``C = alpha * (A op B) + beta * C`` over three operands of one
 * shape, differing only in the per-element operation, which @ref Node::kind
 * already names. One descriptor for the two rather than a near-duplicate pair,
 * for the same reason @ref GroupedElementwiseDescriptor serves three grouped
 * kinds: there is nothing to record beyond the scalars, and a second type
 * would only be a second thing to keep in step.
 *
 * The cost of sharing is the usual one: a pass that probes
 * ``get_if<ElementwiseBinaryDescriptor>`` without also checking
 * @ref Node::kind cannot tell a product from a quotient. Check the kind.
 *
 * The TILED direct division is a different node despite sharing the kind: it
 * carries a @ref TiledElementwiseDescriptor, because its operands have no
 * single contiguous buffer. @ref build_executor rejects it, and
 * @ref Graph::serializability_report names it.
 */
struct ElementwiseBinaryDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "ElementwiseBinaryDescriptor";
    PrefactorScalar                   alpha{double{1}}; ///< Prefactor on the A-op-B product.
    PrefactorScalar                   beta{double{0}};  ///< Prefactor on the destination (0 = overwrite).

    bool operator==(ElementwiseBinaryDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::Compare: ``out = (A op B) ? 1 : 0`` element by element.
 *
 * The comparison is a @ref CmpOp, the one loop and branch predicates use, with the same
 * spellings. IEEE semantics, as NumPy's operators have: every comparison involving a NaN is false
 * except ``ne``. With @ref scalar empty the node's inputs are A and B; with it set the node's one
 * input is A and B is that number, converted to the element type. The one output is the mask,
 * overwritten with exactly 1 or 0. Real element types only.
 * @versionadded{2.0.0}
 */
struct CompareDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "CompareDescriptor";
    CmpOp                             op{CmpOp::Gt}; ///< Which comparison.
    std::optional<double>             scalar;        ///< The right-hand side, for the scalar form.

    bool operator==(CompareDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::Select: ``out = (mask != 0) ? A : B`` element by element.
 *
 * Records nothing beyond the kind: the node's inputs are the mask, A and B, in that order, and its
 * one output is overwritten. It is required anyway, so that a node holding the wrong descriptor is
 * refused rather than run. Real element types only.
 * @versionadded{2.0.0}
 */
struct SelectDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "SelectDescriptor";

    bool operator==(SelectDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for @ref OpKind::Elementwise: a formula computed for each element of the output.
 *
 * The node's inputs are the formula's operands, one per entry of @ref operand_indices and in that
 * order; a tensor read with two index lists is listed twice. An index the operand lacks repeats it
 * along that axis of the output, and nothing is summed. The output is overwritten; a formula that reads
 * it lists it among the operands.
 * @versionadded{2.0.0}
 */
struct ElementwiseDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view     descriptor_name = "ElementwiseDescriptor";
    std::vector<std::string>              c_indices;       ///< Output index names, each once.
    std::vector<std::vector<std::string>> operand_indices; ///< Each operand's index names, all from @ref c_indices.
    ElementExpr                           expr;            ///< The formula.

    bool operator==(ElementwiseDescriptor const &) const = default; ///< Field-wise.
};

/// @brief An einsum's index lists and operators, gathered.
///
/// References into the descriptor, valid while it is.
struct EinsumIndexLists {
    std::vector<std::string> const         &c;         ///< The output's indices.
    std::vector<std::string> const         &a;         ///< The first operand's indices.
    std::vector<std::string> const         &b;         ///< The second operand's indices.
    std::vector<std::string> const         &link;      ///< The contracted indices (in A and B, not in C).
    std::vector<PermutationOperator> const &operators; ///< The permutation operators wrapping the term.
};

/// @brief An einsum's index lists and operators.
/// @param[in] desc The descriptor to read.
/// @return References to its lists.
[[nodiscard]] EINSUMS_EXPORT EinsumIndexLists einsum_index_lists(EinsumDescriptor const &desc) noexcept;

/// @brief Which operand of an einsum an index list belongs to.
enum class EinsumOperand : std::uint8_t {
    C, ///< The output.
    A, ///< The first operand.
    B  ///< The second operand.
};

/// @brief Rewrite one operand's index list.
///
/// Re-derives the link and target lists from the new lists, which a rewriter would otherwise have
/// to remember to do.
/// @param[in,out] desc The descriptor to rewrite.
/// @param[in] operand Which list to replace.
/// @param[in] indices The new list.
EINSUMS_EXPORT void set_operand_indices(EinsumDescriptor &desc, EinsumOperand operand, std::vector<std::string> indices);

/**
 * @brief Metadata for the DENSE @ref OpKind::Dot nodes.
 *
 * A dot reduces two same-shaped operands to one scalar. There is exactly one
 * choice to record, and @ref conjugated is it: ``dot`` sums @f$A_i B_i@f$ while
 * ``dotc`` sums @f$\overline{A_i} B_i@f$, which for a complex operand are
 * different numbers and for a real one are the same. Neither form carries a
 * prefactor -- there is no scalar to scale, since the destination is written
 * rather than accumulated into -- so recording one would invent an operation
 * the kernel does not perform.
 *
 * The TILED dot is a different node despite sharing the kind, exactly as the
 * tiled direct division is: it carries a @ref TiledDotDescriptor, whose
 * per-tile reduction has no builder entry. Check @ref Node::kind AND the
 * alternative, or ask @ref reconstruction_blocker.
 */
struct DotDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "DotDescriptor";
    bool                              conjugated{false}; ///< true for ``dotc`` (sum conj(A)*B), false for the bilinear ``dot``.
};

/**
 * @brief Metadata for the DENSE @ref OpKind::Trace nodes: ``result = sum_i A(i,i)``.
 *
 * Deliberately EMPTY, and present anyway. A trace is fully described by its
 * kind, dtype and operand ids -- there is no prefactor, no index list and no
 * variant of the operation to choose between -- so the type records nothing.
 *
 * What it buys is the per-node verdict. @ref OpKind::Trace also carries the
 * TILED trace, which reduces over a grid rather than over one buffer and has no
 * builder entry; without a descriptor to hold, "dense or tiled" would not be a
 * question @ref reconstruction_blocker could answer from the node alone. The
 * empty type is that answer, and it is the same argument @ref build_executor
 * makes in reverse for @ref OpKind::Transpose, where the alternative that would
 * be recorded already exists and would say something false.
 */
struct TraceDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TraceDescriptor";
};

/**
 * @brief Metadata for the @ref OpKind::Custom node ``cg::outer_sum`` records:
 *        ``result(i_0,...,i_{N-1}) = sum_k c_k v_k(i_k)``.
 *
 * The node keeps its capture-baked executor and is not reconstructible, so this
 * is not a step towards saving one. It exists because a PASS has to be able to
 * read what the node computes: `LaplaceTransform` accepts a denominator its
 * graph writes only when it can verify the recipe, and one coefficient per axis
 * with a sign is the whole of the recipe. Without the numbers on the node they
 * live inside a lambda, and "the caller says the signs are these" is exactly the
 * trust a verification is supposed to replace.
 */
struct OuterSumDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "OuterSumDescriptor";
    std::vector<double>               coefficients; ///< One per axis of the destination, in axis order.
};

/**
 * @brief Metadata for @ref OpKind::Gemm nodes: ``C = alpha*op(A)*op(B) + beta*C``.
 *
 * @ref trans_a and @ref trans_b are the BLAS transpose characters -- ``'n'``,
 * ``'t'`` or ``'c'``, lower or upper case -- rather than the pair of bools two
 * of the three capture overloads take, because the third overload accepts
 * ``Transpose::C`` and a bool cannot spell a conjugate transpose. Recording
 * chars loses nothing and lets one descriptor serve all three.
 *
 * The prefactors are SNAPSHOTS, with no live params block beside them, which is
 * the one place this descriptor departs from @ref AxpbyDescriptor and
 * @ref ElementwiseBinaryDescriptor. Nothing rewrites a gemm's prefactors today:
 * ``ScaleAbsorption::fold_site`` folds into Einsum and Axpby only, and
 * @ref Graph::update_prefactors refuses any node that is not an einsum. A
 * shared block exists to be written between replays, and an unwritten one is
 * only a second place for the same number to live. A pass that wants to fold
 * into a gemm adds the block then, and the rule of ``ExecutorBuilder.hpp``
 * applies until it does: rewrite these fields and call @ref build_executor
 * again.
 */
struct GemmDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GemmDescriptor";
    PrefactorScalar                   alpha{double{1}}; ///< Prefactor on the matrix product (at-capture snapshot).
    PrefactorScalar                   beta{double{0}};  ///< Prefactor on the destination (0 = overwrite).
    char                              trans_a{'n'};     ///< BLAS transpose character for A: 'n', 't' or 'c'.
    char                              trans_b{'n'};     ///< BLAS transpose character for B: 'n', 't' or 'c'.
};

/**
 * @brief Metadata for the DENSE @ref OpKind::Syev nodes: the real symmetric
 *        eigendecomposition @f$A = V \operatorname{diag}(W) V^T@f$, in place.
 *
 * One field, and it is the only part of the capture site that was not already
 * data. ``cg::syev`` takes ``ComputeEigenvectors`` as a TEMPLATE parameter, so
 * the choice between LAPACK's eigenvalues-only job and its full one lived in the
 * type of the baked lambda and nowhere in the node. A file cannot carry a
 * template argument, and a loader guessing it would not merely pick a slower
 * kernel: the eigenvalues-only job leaves ``A`` holding the tridiagonal
 * reduction's scratch rather than the eigenvectors, so every consumer of ``A``
 * downstream would read a different matrix.
 *
 * Nothing else needs recording. The operand roles are fixed by the operation
 * (``A`` is an input AND an output because it is decomposed in place, ``W`` is
 * the second output), the triangle the kernel reads is fixed, and there is no
 * prefactor to fold, so kind, dtype and operand ids carry the rest.
 *
 * The TILED syev shares the kind and records NO descriptor, which is the same
 * split @ref TraceDescriptor describes: it diagonalizes each diagonal block of a
 * block-diagonal operator and has no builder entry, so a missing alternative
 * here is what a per-block decomposition looks like rather than a dropped field.
 * Ask @ref reconstruction_blocker for the per-node answer.
 *
 * @versionadded{2.0.0}
 */
struct SyevDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "SyevDescriptor";
    /// Whether the eigenvectors are written into ``A`` (LAPACK ``jobz='v'``) or
    /// only the eigenvalues are computed (``jobz='n'``).
    bool compute_eigenvectors{true};
};

/**
 * @brief Metadata for the DENSE @ref OpKind::Heev nodes: the Hermitian
 *        eigendecomposition @f$A = V \operatorname{diag}(W) V^H@f$, in place.
 *
 * The complex counterpart of @ref SyevDescriptor, and a separate type for the
 * reason the kinds are separate: a Hermitian decomposition takes a complex ``A``
 * and writes a REAL ``W``, so the node's operands do not share one element type,
 * and a pass that probed ``get_if<SyevDescriptor>`` would otherwise reason about
 * a complex node as if both operands were real.
 *
 * The one field is the same job flag, for the same reason: ``cg::heev`` takes
 * ``ComputeEigenvectors`` as a TEMPLATE parameter, so the choice between
 * LAPACK's eigenvalues-only job and its full one lived in the type of the baked
 * lambda. A file has to carry it, because the eigenvalues-only job leaves ``A``
 * holding the reduction's scratch rather than the eigenvectors.
 *
 * The TILED heev shares the kind and records NO descriptor, exactly as the
 * tiled syev does; @ref reconstruction_blocker gives the per-node answer.
 *
 * @versionadded{2.0.0}
 */
struct HeevDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "HeevDescriptor";
    /// Whether the eigenvectors are written into ``A`` (LAPACK ``jobz='v'``) or
    /// only the eigenvalues are computed (``jobz='n'``).
    bool compute_eigenvectors{true};
};

/**
 * @brief Metadata for @ref OpKind::Gesv nodes: solve ``A X = B`` in place.
 *
 * Deliberately EMPTY, as @ref TraceDescriptor is. A solve has no prefactor, no
 * transpose and no variant to choose between: ``B`` is overwritten with ``X``
 * and ``A`` with its LU factors, so the kind, dtype and operand ids carry the
 * whole operation. There is no info code to record either: a singular ``A``
 * throws at replay.
 *
 * What the empty type buys is that the node HOLDS a descriptor: a node with
 * none is one whose executor is an opaque closure, and @ref reconstruction_blocker
 * refuses it rather than guessing.
 *
 * @versionadded{2.0.0}
 */
struct GesvDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GesvDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Getrf nodes: the LU factorization
 *        ``A = P L U`` in place, with the row interchanges written to a pivot array.
 *
 * Deliberately EMPTY, as @ref GesvDescriptor is. The pivot array is not a field
 * here but the node's second OUTPUT: an LU pivot operand (see
 * @ref TensorHandle::lu_pivots), so the getrs that reads it is ordered after this
 * node by the node lists rather than by a pointer both executors hold. The node
 * lists A as its input and A and the pivots as its outputs.
 *
 * A singular A is an error at replay. LAPACK still completes the factorization and
 * reports ``info > 0``, and the eager call returns that code to its caller, but a
 * replay has no caller to return it to and a solve against the result is
 * meaningless, so the built executor throws, as a singular gesv does.
 *
 * @versionadded{2.0.0}
 */
struct GetrfDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GetrfDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Getrs nodes: solve ``A X = B`` in place against
 *        a factorization @ref OpKind::Getrf produced.
 *
 * Empty: the solve has no transpose or prefactor to record. It reads the
 * factorization A and the pivot operand, and it overwrites B, so it lists A, the
 * pivots and then B as inputs (B last, because the solve reads it, per the
 * destination rule) and B as its one output.
 *
 * @versionadded{2.0.0}
 */
struct GetrsDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GetrsDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Posv nodes: solve ``A X = B`` in place for a positive-definite A.
 *
 * Empty, and with the operand lists of @ref GesvDescriptor: ``B`` is overwritten with ``X`` and ``A``
 * with its lower Cholesky factor. Only A's lower triangle is read. An A that is not positive definite
 * is an error at replay.
 *
 * @versionadded{2.0.0}
 */
struct PosvDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "PosvDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Potrf nodes: the Cholesky factorization ``A = L L^H`` in place.
 *
 * Empty. The factor is always the lower one and its strict upper triangle is set to zero, so A holds
 * ``L`` itself and may be read by any later node, not only by a @ref OpKind::Potrs. There is no pivot
 * operand. An A that is not positive definite is an error at replay, where nobody would read the code
 * the eager call returns.
 *
 * @versionadded{2.0.0}
 */
struct PotrfDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "PotrfDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Potrs nodes: solve ``A X = B`` in place against the factor
 *        @ref OpKind::Potrf produced.
 *
 * Empty. The node lists the factor and then B as inputs (B last, because the solve reads it, per the
 * destination rule) and B as its one output.
 *
 * @versionadded{2.0.0}
 */
struct PotrsDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "PotrsDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Trtrs nodes: solve ``op(A) X = B`` in place for a triangular A.
 *
 * The operand lists are those of @ref PotrsDescriptor. A zero on the diagonal is an error at replay.
 *
 * @versionadded{2.0.0}
 */
struct TrtrsDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TrtrsDescriptor";

    /// Whether A is lower triangular; the other triangle is not read.
    bool lower{true};
    /// A BLAS transpose character, ``'n'``, ``'t'`` or ``'c'`` in either case, as @ref GemvDescriptor has.
    char trans{'n'};
    /// Whether A's diagonal is taken to be one and not read.
    bool unit{false};
};

/**
 * @brief Metadata for @ref OpKind::Invert nodes: ``A := A^{-1}``, in place.
 *
 * Empty for the reason @ref GesvDescriptor is: the inversion is fully described
 * by its kind, dtype and the one operand it overwrites.
 *
 * @versionadded{2.0.0}
 */
struct InvertDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "InvertDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Pow nodes: ``C = A^alpha`` for a symmetric or Hermitian A.
 *
 * Both numbers are real for a complex matrix too. The node lists A as its input and C as its output,
 * which may be the same tensor.
 *
 * @versionadded{2.0.0}
 */
struct PowDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "PowDescriptor";

    /// The exponent.
    double alpha{1.0};
    /// With a negative exponent, eigenvalues below this times the largest one are left out.
    double cutoff{0.0};
};

/**
 * @brief Metadata for @ref OpKind::Qr nodes: ``A = Q R``, with Q and R the node's outputs in that order.
 *
 * Empty: whether the decomposition is thin or full is what the shape of Q says, read at each replay.
 *
 * @versionadded{2.0.0}
 */
struct QrDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "QrDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Svd nodes: ``A = U diag(S) V^H``, with U, S and V^H the node's outputs.
 *
 * Empty, for the reason @ref QrDescriptor is. S is real whatever the element type of A.
 *
 * @versionadded{2.0.0}
 */
struct SvdDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "SvdDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Det nodes: the determinant of A into one scalar.
 *
 * Empty, as @ref TraceDescriptor is, and with the same two destinations: element 0 of a tensor or a
 * registered scalar.
 *
 * @versionadded{2.0.0}
 */
struct DetDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "DetDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Sygv nodes: ``A V = B V diag(W)`` for a positive-definite B, in place.
 *
 * One kind for the real and the Hermitian problem; the element type of A says which. A and B are
 * overwritten, so both are inputs and outputs. W, which is real, is the third output.
 *
 * @versionadded{2.0.0}
 */
struct SygvDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "SygvDescriptor";

    /// Whether A receives the eigenvectors. Without them its contents are unspecified.
    bool compute_eigenvectors{true};
};

/**
 * @brief Metadata for @ref OpKind::Gels nodes: the least-squares or minimum-norm solution of ``A X = B``, in place.
 *
 * Empty: the shape of A says which of the two it is. A and B are overwritten, so the node lists both as
 * inputs and as outputs.
 *
 * @versionadded{2.0.0}
 */
struct GelsDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GelsDescriptor";
};

/**
 * @brief Metadata for @ref OpKind::Gemv nodes: ``y = alpha*op(A)*x + beta*y``.
 *
 * @ref trans is a BLAS transpose character, ``'n'``, ``'t'`` or ``'c'`` in either
 * case, for the reason @ref GemmDescriptor gives: the runtime-flag capture
 * overload accepts ``Transpose::C``, and a bool cannot spell a conjugate
 * transpose.
 *
 * The prefactors are SNAPSHOTS with no live params block, as for
 * @ref GemmDescriptor and under the same rule: no pass rewrites a gemv's
 * prefactors, so a pass that changes one rewrites these fields and calls
 * @ref build_executor again. ``beta`` also decides whether the node lists ``y``
 * as a trailing input, so such a pass keeps that list in step too.
 *
 * @versionadded{2.0.0}
 */
struct GemvDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GemvDescriptor";
    PrefactorScalar                   alpha{double{1}}; ///< Prefactor on the matrix-vector product (at-capture snapshot).
    PrefactorScalar                   beta{double{0}};  ///< Prefactor on the destination (0 = overwrite).
    char                              trans{'n'};       ///< BLAS transpose character for A: 'n', 't' or 'c'.
};

/**
 * @brief Metadata for @ref OpKind::SymmGemm nodes: the congruence
 *        ``C = op(B)^T op(A) op(B)``, or ``op(B)^H op(A) op(B)`` when @ref conjugate.
 *
 * @ref trans_a and @ref trans_b are ``'n'`` or ``'t'``: the capture site takes
 * them as template bools, and a file cannot carry a template argument. They are
 * chars rather than bools to match @ref GemmDescriptor, whose fields mean the
 * same thing. @ref conjugate chooses the Hermitian congruence over the bilinear
 * one, which for a complex B is a different matrix.
 *
 * What the descriptor deliberately does not carry is B's declared symmetry. An
 * eager call hands it to the conjugating product, which may then run as
 * ``symm`` or ``hemm``; a built node does not, as a built @ref OpKind::Gemm
 * does not, because a declaration is a property of the tensor bound at the
 * time rather than of the operation.
 *
 * There is no prefactor and C is overwritten, so the node lists A and B as
 * inputs and C as its one output.
 *
 * @versionadded{2.0.0}
 */
struct SymmGemmDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "SymmGemmDescriptor";
    char                              trans_a{'n'};     ///< 't' when op(A) is A^T.
    char                              trans_b{'n'};     ///< 't' when op(B) is B^T.
    bool                              conjugate{false}; ///< true for op(B)^H, false for op(B)^T.
};

/**
 * @brief Metadata for the DENSE @ref OpKind::Norm nodes: ``result = ||A||``.
 *
 * @ref norm_type is the LAPACK norm character the capture site was given:
 * ``'M'`` (largest absolute element), ``'1'`` (largest column sum), ``'I'``
 * (largest row sum), ``'F'`` (Frobenius) or ``'2'`` (spectral). It selects a
 * different number rather than a different route to the same one, so a file
 * has to carry it.
 *
 * The result is REAL for a complex operand, so this is the one kind whose
 * destination does not share its operand's element type. The node's dtype,
 * which is read off its destination, is therefore the REAL type, and the
 * builder takes the operand's element type from the operand itself.
 *
 * The TILED and block-sparse norms share the kind and record NO descriptor:
 * they reduce over a grid of buffers and have no builder entry. Ask
 * @ref reconstruction_blocker for the per-node answer.
 *
 * @versionadded{2.0.0}
 */
struct NormDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "NormDescriptor";
    char                              norm_type{'F'}; ///< LAPACK norm character: 'M', '1', 'I', 'F' or '2'.
};

/**
 * @brief Metadata for @ref OpKind::Ger nodes: the rank-1 update
 *        ``A += alpha * x * y^T``, or ``A += alpha * x * y^H`` when @ref conjugated.
 *
 * @ref conjugated is the whole difference between ``ger`` and ``gerc``, and it
 * has to be recorded for the reason @ref DotDescriptor records its flag: for a
 * complex operand the two are different updates, and both record under one
 * kind. There is no destination prefactor, since the update always accumulates
 * into ``A``, so the node always lists ``A`` as a trailing input.
 *
 * @ref alpha is a snapshot, as @ref GemvDescriptor's prefactors are.
 *
 * @versionadded{2.0.0}
 */
struct GerDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GerDescriptor";
    PrefactorScalar                   alpha{double{1}};  ///< Prefactor on the outer product (at-capture snapshot).
    bool                              conjugated{false}; ///< true for ``gerc`` (conjugate y), false for ``ger``.
};

/**
 * @brief Metadata for @ref OpKind::GroupedDot nodes.
 *
 * A grouped dot is a run of independent `result_i = sum(A_i * B_i)` reductions
 * issued as one node. Unlike @ref GroupedBatchedGemmDescriptor there is nothing
 * to group ON: the entries are not sorted, merged or reshaped, so the only thing
 * a pass or a report needs from the node beyond its operand lists is how many
 * entries it holds.
 *
 * The parent @ref Node carries the inputs interleaved A_0, B_0, A_1, B_1, ...
 * and the outputs in entry order, so entry `i` indexes both.
 */
struct GroupedDotDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GroupedDotDescriptor";
    int                               total{0}; ///< How many dot products the node holds.
};

/**
 * @brief Metadata for @ref OpKind::GroupedAxpby nodes.
 *
 * The prefactors are PER ENTRY, which is the whole difference from
 * @ref AxpbyDescriptor: a grouped call exists to merge accumulations that
 * disagree on their coefficients. Snapshots only, and there is deliberately no
 * shared-params handle: ScaleAbsorption and friends fold a scale into a single
 * axpby by rewriting one live scalar, and doing that to one entry of a run would
 * need the pass to know which entry, which no pass does yet.
 */
struct GroupedAxpbyDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GroupedAxpbyDescriptor";
    int                               total{0}; ///< How many axpby operations the node holds.
    std::vector<PrefactorScalar>      alphas;   ///< Per-entry alpha, in entry order.
    std::vector<PrefactorScalar>      betas;    ///< Per-entry beta, in entry order.
};

/**
 * @brief Metadata for the grouped element-wise kinds: @ref
 * OpKind::GroupedPermute, @ref OpKind::GroupedDirectProduct and @ref
 * OpKind::GroupedDirectDivision.
 *
 * One type for the three because the cost model prices them the same way -
 * every member touches its operands once, so the node's serial time is the
 * traffic the parent @ref Node's operand lists already describe. What is
 * recorded here is what those lists cannot carry: how many members there are
 * and the per-member prefactors, so a pass can read the node instead of
 * re-deriving it from the closure.
 *
 * Deliberately distinct from @ref GroupedAxpbyDescriptor even though the two
 * hold the same fields. A pass that probes ``get_if<GroupedAxpbyDescriptor>``
 * without checking the node kind would otherwise find a permute and reason
 * about it as an AXPBY over one buffer.
 *
 * The parent @ref Node carries the inputs interleaved per member and the
 * outputs in member order.
 */
struct GroupedElementwiseDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GroupedElementwiseDescriptor";
    int                               total{0}; ///< How many members the node holds.
    std::vector<PrefactorScalar>      alphas;   ///< Per-member prefactor on the sources.
    std::vector<PrefactorScalar>      betas;    ///< Per-member prefactor on the destination.

    /// @ref OpKind::GroupedPermute only: the one permutation every member runs
    /// under, as @ref PermuteDescriptor spells it. Empty for the grouped
    /// element-wise product and quotient, which have no index lists.
    ///
    /// Recorded rather than left in the closure because a permutation is
    /// ALGEBRA: a region rewrite has to read what a member computes and to
    /// rebuild the node from it, and a spec only the executor knows is a spec
    /// the rewrite would have to invent. That is the same argument
    /// @ref PermuteDescriptor already makes for the ungrouped node.
    /// @{
    std::vector<std::string> c_indices; ///< Output index names, e.g. ``{"j","i"}``.
    std::vector<std::string> a_indices; ///< Input index names, e.g. ``{"i","j"}``.
    /// @}
};

/**
 * @brief Metadata for @ref OpKind::GroupedSandwich nodes.
 *
 * A grouped sandwich is a run of independent
 * ``C_i += sum_q B_q S_i B_q^T`` accumulations with the dressed slice
 * ``B_q = A_i[q] - P_i^T M_i[q]`` built in cache per auxiliary slice, one
 * entry per (pair) member. The per-member extents are recorded so the cost
 * model can price the node as the batched arithmetic it is - the same lesson
 * @ref GroupedBatchedGemmDescriptor carries - without re-deriving them from
 * the operand lists.
 *
 * The parent @ref Node carries the inputs interleaved
 * A_0, M_0, P_0, S_0, A_1, ... and the outputs in entry order.
 */
struct GroupedSandwichDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GroupedSandwichDescriptor";
    int                               total{0}; ///< How many sandwich accumulations the node holds.
    std::vector<std::int64_t>         nq;       ///< Per-entry auxiliary extent.
    std::vector<std::int64_t>         nk;       ///< Per-entry dressing (LMO) extent.
    std::vector<std::int64_t>         na;       ///< Per-entry PNO extent.
};

/**
 * @brief Metadata for @ref OpKind::GroupedGatherRotate nodes.
 *
 * A grouped gather-rotate is a run of independent
 * ``C_i[q, a, b] = sum_uv src[Q_i[q], U_i[u], U_i[v]] X_i[u, a] X_i[v, b]``
 * blocks, one entry per (triplet, pair) member, with the gathered block
 * existing only one q tile at a time.
 *
 * The per-member extents are recorded so the cost model can price the node
 * without re-deriving them from the index lists, which the node does not
 * carry. Unlike its sibling kinds this one is not arithmetic alone: it also
 * streams ``nq * nu * nu`` elements out of the shared parent, and that traffic
 * is the reason the node exists, so @ref elem_bytes is here to let the model
 * charge for it.
 *
 * The parent @ref Node carries the shared source first and then the per-entry
 * transforms as inputs, and the destinations in entry order as outputs.
 */
struct GroupedGatherRotateDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "GroupedGatherRotateDescriptor";
    int                               total{0};      ///< How many gather-rotate blocks the node holds.
    std::vector<std::int64_t>         nq;            ///< Per-entry auxiliary extent.
    std::vector<std::int64_t>         nu;            ///< Per-entry source (PAO) extent.
    std::vector<std::int64_t>         nt;            ///< Per-entry rotated (TNO/PNO) extent.
    std::int64_t                      elem_bytes{0}; ///< Size of one element, for the streaming term.
};

/**
 * @brief Metadata for a TILED einsum node.
 *
 * A tiled contraction records as ``OpKind::Custom`` and executes per tile through
 * ``detail::tiled_runtime_einsum``. This carries what that executor computes,
 * so a pass can inspect the operation instead of treating the node as an opaque
 * closure. The executor holds its own copy; a pass that changes these must give
 * the node a new executor through NodeEdit::set_executor, since no builder entry
 * can make one.
 *
 * Deliberately a DISTINCT type from @ref EinsumDescriptor rather than a reuse of
 * it. A whole-tiled contraction is not a dense one -- its operands have no single
 * contiguous buffer -- and several passes probe ``get_if<EinsumDescriptor>``
 * without first checking the node kind, so handing the tiled node an
 * EinsumDescriptor would expose it to passes that assume one buffer per tensor.
 * With its own type it stays invisible to all of them, and only a pass that
 * explicitly asks for a tiled einsum finds it.
 *
 * The operand and output TensorIds are on the node itself; the element type comes
 * from the tensor handles.
 */
struct TiledEinsumDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TiledEinsumDescriptor";
    EinsumIndices                     indices; ///< The index lists the contraction runs with.
    EinsumParams                      params;  ///< Its prefactors and conjugation flags.

    bool operator==(TiledEinsumDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for a TILED one-operand einsum node (``OpKind::Custom``).
 *
 * ``C = c_prefactor*C + a_prefactor*einsum(A)`` over a tiled A records as ``OpKind::Custom`` and
 * runs tile by tile through ``detail::tiled_runtime_unary_einsum``. This carries what that executor
 * computes, so DestinationRead can tell whether the node reads C and TiledExpansion can lower it
 * into one dense @ref OpKind::UnaryEinsum per tile of A. C is tiled, or, with no output indices, a
 * dense tensor of one element. The executor holds its own copy; a pass that changes these must give
 * the node a new executor through NodeEdit::set_executor.
 *
 * The fields are @ref UnaryEinsumDescriptor's, but the type is distinct for the reason
 * @ref TiledEinsumDescriptor gives: passes probe ``get_if<UnaryEinsumDescriptor>`` without checking
 * the node kind and then reason about one buffer per operand, which a tiled operand does not have.
 *
 * The operand and output TensorIds are on the node itself.
 */
struct TiledUnaryEinsumDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TiledUnaryEinsumDescriptor";
    PrefactorScalar                   c_prefactor{double{0}}; ///< Prefactor on the destination (0 = overwrite).
    PrefactorScalar                   a_prefactor{double{1}}; ///< Prefactor on the reduced operand.
    std::vector<std::string>          c_indices;              ///< Output index names, each once.
    std::vector<std::string>          a_indices;              ///< Operand index names, repeats allowed.
    bool                              conj_a{false};          ///< Whether to conjugate A (a no-op for real types).

    bool operator==(TiledUnaryEinsumDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for a copy between a tiled view and a tiled tensor of its extents (``OpKind::Custom``).
 *
 * A captured contraction cannot take a TiledRuntimeTensorView as an operand: a view of a tile is an
 * alias the graph would have to resolve, and a tile's storage may move. So a view operand is
 * captured as a copy of its slices into a graph-owned tiled tensor, and a view output as a
 * contraction into such a tensor followed by a copy back into the parent's slices. Each copy reads
 * and writes whole tiled tensors, so the graph sees only ordinary tensors.
 *
 * The node's first input is the source. Copying into the parent writes only the view's sub-blocks,
 * so it reads its destination, which is its trailing input.
 */
struct TiledViewCopyDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TiledViewCopyDescriptor";
    /// Per axis, per irrep: the half-open range of the parent's tile the view selects.
    std::vector<std::vector<std::pair<int, int>>> ranges;
    /// False: the parent's slices into the copy. True: the copy into the parent's slices.
    bool into_parent{false};

    bool operator==(TiledViewCopyDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for a TILED permute node (``OpKind::Custom``).
 *
 * A tiled ``C = beta*C + alpha*P(A)`` records as Custom and executes through
 * ``detail::tiled_permute``; this descriptor is what lets TiledExpansion lower
 * it into per-tile dense Permute nodes instead of treating the node as an
 * opaque closure (which strands every tensor it touches out of expansion).
 *
 * A distinct type from @ref PermuteDescriptor for the same reason the tiled
 * einsum has its own: passes probe ``get_if<PermuteDescriptor>`` without
 * checking the node kind and then reason about a single dense buffer, which a
 * tiled operand does not have. The scalars are snapshots matching the baked
 * executor, exactly as the dense permute capture stores them.
 */
struct TiledPermuteDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TiledPermuteDescriptor";
    std::vector<std::string>          c_indices;        ///< Output index names
    std::vector<std::string>          a_indices;        ///< Input index names
    PrefactorScalar                   alpha{double{1}}; ///< Source prefactor
    PrefactorScalar                   beta{double{0}};  ///< Destination prefactor (0 = overwrite)
};

/**
 * @brief Metadata for a TILED dot / dotc node (``OpKind::Dot``).
 *
 * A tiled scalar reduction sums per-tile dense dots over the operands' shared
 * tiles into a dense 1-element result. Without a descriptor the node is an
 * opaque closure whose whole-tensor tiled reads strand every tensor it
 * touches out of TiledExpansion; with it, the pass can lower the node into a
 * single reduction over PER-TILE ids, freeing the whole-tensor ids entirely.
 */
struct TiledDotDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TiledDotDescriptor";
    bool                              conjugated{false}; ///< true for dotc (sum conj(A)*B), false for dot
};

/// Which elementwise operation a @ref TiledElementwiseDescriptor describes.
enum class TiledElementwiseOp : std::uint8_t {
    Scale,  ///< ``A = alpha * A``
    Axpy,   ///< ``Y = Y + alpha * X``
    Divide, ///< ``C = alpha * (A / B) + beta * C``
};

/// @copydoc ElementwiseParams
/// Spelled for a tiled elementwise node. Only @ref TiledElementwiseOp::Divide reads
/// @ref ElementwiseParams::beta; Scale and Axpy leave it at its default.
using TiledElementwiseParams = ElementwiseParams;

/**
 * @brief Metadata for a TILED elementwise node (scale or axpy).
 *
 * Like @ref TiledEinsumDescriptor, these record as ``OpKind::Custom`` and run
 * per tile, so without a descriptor the operation and its scalar are sealed
 * inside a closure. Carrying them lets TiledExpansion lower the node into one
 * dense op per populated tile.
 *
 * A distinct type from @ref ScaleDescriptor and @ref AxpbyDescriptor for the
 * same reason the tiled einsum has its own: passes probe ``get_if<...>`` for
 * those without checking the node kind, and a tiled operand has no single
 * buffer for them to work on.
 *
 * The operand TensorIds are on the node itself. A Scale reads and writes one
 * tensor, listed in both @ref Node::inputs and @ref Node::outputs; an Axpy
 * reads X and Y and writes Y, so Y appears in both lists too. A Divide reads A
 * and B, writes C, and additionally reads C when ``beta != 0``.
 */
struct TiledElementwiseDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "TiledElementwiseDescriptor";
    TiledElementwiseOp                op{TiledElementwiseOp::Scale};
    /// The scalars it applies. The executor holds its own copy; a pass that changes them must give
    /// the node a new executor through NodeEdit::set_executor.
    TiledElementwiseParams params;

    bool operator==(TiledElementwiseDescriptor const &) const = default; ///< Field-wise.
};

/**
 * @brief Metadata for conditional (if-then-else) nodes.
 *
 * Contains a predicate and two subgraphs. The predicate is evaluated at
 * execution time; if true, the then_branch executes, otherwise else_branch.
 *
 * The predicate is a @ref PredExpr rather than a bare ``std::function``, which
 * is what lets a conditional be data: a literal, a comparison over
 * @ref ParamTable entries, or one slot of a @ref GateFlags array all rebuild
 * from the descriptor, and only the callback arm does not. See
 * @ref reconstruction_blocker, which reports that arm per node.
 *
 * @code
 * auto [then_graph, else_graph] = graph.add_conditional("check", [&]() {
 *     return energy_diff < threshold;
 * });
 * @endcode
 */
struct ConditionalDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "ConditionalDescriptor";
    PredExpr                          predicate;   ///< Evaluated at runtime to select branch
    std::shared_ptr<Graph>            then_branch; ///< Executed if the predicate is true
    std::shared_ptr<Graph>            else_branch; ///< Executed if the predicate is false (may be empty)
};

/**
 * @brief Live state a @ref LoopDescriptor shares with its executor.
 *
 * Separate from the descriptor for the reason ``ExecutorBuilder.hpp`` states
 * once: nodes live in a ``std::vector`` that passes insert into, erase from and
 * reorder, so an executor cannot hold a pointer into one. Everything a replay
 * WRITES therefore lives in a shared block the executor holds by
 * ``shared_ptr``, exactly as @ref EinsumParams and @ref AxpbyParams do for
 * prefactors.
 */
struct LoopState {
    /// How many iterations the most recent execute() ran.
    size_t last_iteration_count{0};
};

/**
 * @brief Metadata for loop nodes.
 *
 * Contains a body subgraph executed repeatedly until the condition is false or
 * max_iterations is reached. The condition is evaluated AFTER each iteration
 * and can inspect tensor values for convergence checking.
 *
 * @code
 * auto &body = graph.add_loop("converge", 100, [&](size_t iter) {
 *     return std::abs(energy - energy_old) > 1e-8;
 * });
 * @endcode
 */
struct LoopDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "LoopDescriptor";
    std::shared_ptr<Graph>            body;                 ///< Subgraph to execute each iteration
    size_t                            max_iterations{1000}; ///< Safety limit

    /// After each iteration: true = continue, false = stop. A default-constructed
    /// @ref PredExpr is an unconditional true, which is what an absent condition
    /// has always meant: run to @ref max_iterations.
    PredExpr condition;

    /// Live loop state, shared with the executor. Null on a node some pass
    /// assembled by hand; @ref build_executor then synthesizes a private block,
    /// so the node still runs and simply reports no iteration count.
    std::shared_ptr<LoopState> state;

    /// @brief How many iterations the most recent execute() ran.
    /// @return The count, or 0 when the node has never run or carries no live state.
    [[nodiscard]] size_t last_iteration_count() const noexcept { return state ? state->last_iteration_count : 0; }
};

/**
 * @brief Live state a @ref SetupDescriptor shares with its executor.
 *
 * Held in a shared block for the reason @ref LoopState states: an executor cannot hold a
 * pointer into the node vector that passes insert into and reorder.
 *
 * The two keys are what makes the setup body skippable across a re-bind rather than only
 * across a replay. @ref pending_key is what the CALLER says the current problem is, written
 * by @ref Graph::set_setup_key; @ref computed_key is the problem the body last actually ran
 * for. A bind clears @ref computed, and the executor then reruns unless the two keys agree
 * and are non-empty, which is the caller stating that this is the same problem and the
 * factors on hand are still its factors.
 *
 * An empty @ref pending_key disables the cache, which is the default: refitting is always
 * correct, and a graph whose caller has said nothing about problem identity gets the
 * behavior that cannot be wrong.
 */
struct SetupState {
    /// Whether the body has run since the last @ref Graph::invalidate_setup.
    bool computed{false};

    /// The problem the body last ran for, or empty when it has never run or ran with no key.
    std::string computed_key;

    /// The problem the caller says is bound now, or empty when the caller has not said.
    std::string pending_key;
};

/**
 * @brief Metadata for setup nodes: a body computed once per bound problem.
 *
 * A setup body holds the computation that depends only on what a caller binds and not on
 * how many times the graph is replayed: a fitting, a metric inverse, an integral transform.
 * Structurally it is a sub-graph exactly as a loop body is, and everything that walks,
 * expands, or refuses a sub-graph reaches it through @ref is_control_flow. What differs is
 * when it runs: the executor skips the body entirely once it has computed, so the node
 * costs one boolean per replay, and a bind is what puts it back to work.
 *
 * Its outputs therefore live ACROSS replays and must not be freed between them, which
 * @ref passes::FreeInsertion is told about rather than left to infer.
 *
 * @see Graph::add_setup
 * @see SetupState
 */
struct SetupDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "SetupDescriptor";
    std::shared_ptr<Graph>            body;  ///< The subgraph computed once per bound problem.
    std::shared_ptr<SetupState>       state; ///< Live state shared with the executor.

    /// @brief Whether the body has run since the last bind.
    /// @return True when the outputs on hand are current; false on a node carrying no state.
    [[nodiscard]] bool computed() const noexcept { return state != nullptr && state->computed; }
};

/**
 * @brief Metadata for @ref OpKind::LaplaceQuadrature nodes.
 *
 * The node reads one orbital-energy vector per axis, works out the spectral range of the
 * signed sum they form, builds the exponential-grid rule for the reciprocal of that sum, and
 * writes the points, the weights, the measured relative error and one exponential matrix per
 * axis. It exists as a node rather than as a chain of captured element operations because the
 * range is a REDUCTION over bound data and the grid is a transcendental function of it,
 * neither of which the node set can express; and as a node rather than as a closure because a
 * closure has nothing a file can hold.
 *
 * Everything here is data, so a graph carrying one saves, loads and REFITS: a bind that moves
 * the energies moves the rule, at the point count this descriptor fixes.
 *
 * @see LaplaceQuadrature.hpp for the rule and its error bound
 * @see passes::LaplaceTransform for the rewrite that emits one
 * @versionadded{2.0.0}
 */
struct LaplaceQuadratureDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "LaplaceQuadratureDescriptor";
    /// The relative accuracy the rule was built for. Fixes where the grid is truncated, and
    /// therefore what @ref points buys.
    double epsilon{1.0e-6};

    /// How many quadrature points. STRUCTURE rather than a bind-time decision, because the
    /// node set the rewrite emits is sized by it; a bind refits the rule at this count.
    std::int64_t points{2};

    /// Per axis, whether that axis's energy enters the denominator added (@c +1) or subtracted
    /// (@c -1). One entry per input, in operand order.
    std::vector<std::int8_t> signs;
};

/**
 * @brief Per-axis specification for a @c View op.
 *
 * Each axis of the parent tensor maps to one of:
 * - Full: keep the entire axis (the result preserves this dimension).
 * - Range: half-open ``[lo, hi)`` slice; the result keeps this dimension
 *               with extent ``hi - lo``.
 * - Drop: pick a single index; the result loses this dimension
 *               (rank-reducing). Honored by the runtime-rank ``view_runtime``;
 *               the typed ``cg::view`` throws on it.
 *
 * Bounds are @ref BoundExpr values, so they may be compile-time constants
 * (``0``, ``5``), references to a Pipeline parameter (``"n_occ"``), or
 * arbitrary callbacks (interpreted-mode only).
 */
struct ViewAxis {
    enum class Kind : std::uint8_t { Full, Range, Drop };
    Kind      kind{Kind::Full};
    BoundExpr lo; ///< Range/Drop start (Drop reads only this).
    BoundExpr hi; ///< Range exclusive end. Unused for Full / Drop.
    /// Where the axis stays whatever its bounds resolve to: `[first, second)` of the parent axis.
    /// Set by a pass that knows it, such as AxisTiling for a slice of a box, so another pass can
    /// tell two views apart without their parameters' values. Resolving bounds outside it throws.
    std::optional<std::pair<std::int64_t, std::int64_t>> within;

    static ViewAxis full() { return ViewAxis{.kind = Kind::Full}; }
    static ViewAxis range(BoundExpr lo, BoundExpr hi) { return ViewAxis{.kind = Kind::Range, .lo = std::move(lo), .hi = std::move(hi)}; }
    static ViewAxis drop(BoundExpr i) { return ViewAxis{.kind = Kind::Drop, .lo = std::move(i)}; }
};

/**
 * @brief The window of a backing a @ref DiskIOMode::Window transfer moves.
 *
 * Exactly one of two shapes. A box is the region a parameter-bound view selects, resolved
 * against the graph's parameters each time the transfer runs. A slab is a run of the backing's
 * last axis that advances with a loop: position @c offset, then @c count positions @c step apart,
 * each @c length long, every other axis whole.
 *
 * @versionadded{2.0.0}
 */
struct BackingWindow {
    /// How a slab walks the backing's last axis.
    struct Slab {
        std::size_t count{1};  ///< Positions the loop visits.
        std::size_t step{1};   ///< Distance between two consecutive positions.
        std::size_t offset{0}; ///< The first position.
        std::size_t length{1}; ///< How much of the axis one position holds.
    };

    std::shared_ptr<TensorBacking const> backing; ///< The storage the window is part of.
    std::string                          name;    ///< The backed tensor's name, for errors.
    std::vector<ViewAxis>                axes;    ///< A box: one entry per backing axis. Empty for a slab.
    std::optional<Slab>                  slab;    ///< A slab: its walk. Empty for a box.
};

/**
 * @brief Metadata for @c View nodes, non-owning slice/alias of another tensor.
 *
 * The output tensor's ``TensorHandle::aliases`` is set to ``parent_id``.
 * Each iteration the executor resolves the per-axis @ref BoundExpr values
 * against the active Pipeline's @ref ParamTable and rebuilds the underlying
 * Einsums TensorView, rebinding the output handle's data/strides/dims.
 */
struct ViewDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "ViewDescriptor";
    TensorId                          parent_id{0};   ///< The tensor being sliced.
    std::vector<ViewAxis>             axes;           ///< One entry per parent-tensor axis.
    size_t                            result_rank{0}; ///< parent.rank - count(Drop). Cached for passes.
    /// Axis permutation: result axis ``i`` reads parent axis ``permutation[i]``
    /// (and ``axes[i]`` slices that parent axis). Empty == identity (no
    /// transpose). Used to express ``.T`` / transpose-via-view as a
    /// graph-registered, parent-aliasing view.
    std::vector<size_t> permutation;
};

/**
 * @brief The stored C++ type of a @c WriteParam node's source scalar.
 *
 * @c write_param accepts any arithmetic scalar and narrows it to the
 * @c std::int64_t a @ref ParamTable holds, so an executor rebuilt from data has
 * to be told the storage it is reading. One enumerator per arithmetic type
 * rather than a (size, signedness) pair, because a saved graph writes the NAME
 * and a name that spells the type is the one a reader can check against the
 * tensor it binds.
 */
enum class ParamSourceType : std::uint8_t {
    Bool,       ///< @c bool
    Char,       ///< @c char, whose signedness is implementation-defined
    SChar,      ///< @c signed char
    UChar,      ///< @c unsigned char
    Short,      ///< @c short
    UShort,     ///< @c unsigned short
    Int,        ///< @c int
    UInt,       ///< @c unsigned int
    Long,       ///< @c long
    ULong,      ///< @c unsigned long
    LongLong,   ///< @c long long
    ULongLong,  ///< @c unsigned long long
    Float,      ///< @c float
    Double,     ///< @c double
    LongDouble, ///< @c long double
    /// The width-named spellings the graph itself uses. @c std::int64_t is one
    /// of @c long / @c long long depending on the platform, so this is an alias
    /// for whichever of those it is rather than a fifteenth distinct type.
    /// Spelling it as either one outright is wrong on half the world: glibc's
    /// LP64 @c int64_t is @c long, libc++'s is @c long long, and a hardcoded
    /// alias disagrees with @ref param_source_type there.
    Int64 = std::is_same_v<std::int64_t, long> ? Long : LongLong,
};

/**
 * @brief The name of a @ref ParamSourceType, for diagnostics and the saved form.
 * @param[in] type The stored type to name.
 * @return Its C++ spelling ("bool", "char", "signed char", ... "long double").
 *
 * The spelling is the TYPE's own, which is the point of naming these at all: a
 * reader can check the name against the tensor it is about to bind, where a
 * numeric enumerator would only say "the fourteenth one".
 *
 * @ref ParamSourceType::Int64 is an alias for whichever of @c long /
 * @c long long is 64 bits on this platform, so it shares that one's name rather
 * than getting a spelling of its own; naming it separately would make the file
 * say something platform-dependent about a type that is not.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT std::string_view param_source_type_name(ParamSourceType type) noexcept;

/// @c fmt formats a @ref ParamSourceType as its name, so ``fmt::format("{}", value)`` needs no call to @ref param_source_type_name.
[[nodiscard]] inline std::string_view format_as(ParamSourceType value) noexcept {
    return param_source_type_name(value);
}

/**
 * @brief The @ref ParamSourceType spelled @p name, if there is one.
 * @param[in] name A spelling @ref param_source_type_name produces.
 * @return The enumerator, or an empty optional when nothing is spelled that way.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT std::optional<ParamSourceType> param_source_type_from_name(std::string_view name) noexcept;

/**
 * @brief The @ref ParamSourceType naming @p T.
 * @tparam T An arithmetic type.
 * @return Its enumerator.
 */
template <typename T>
    requires std::is_arithmetic_v<T>
constexpr ParamSourceType param_source_type() {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<U, bool>) {
        return ParamSourceType::Bool;
    } else if constexpr (std::is_same_v<U, char>) {
        return ParamSourceType::Char;
    } else if constexpr (std::is_same_v<U, signed char>) {
        return ParamSourceType::SChar;
    } else if constexpr (std::is_same_v<U, unsigned char>) {
        return ParamSourceType::UChar;
    } else if constexpr (std::is_same_v<U, short>) {
        return ParamSourceType::Short;
    } else if constexpr (std::is_same_v<U, unsigned short>) {
        return ParamSourceType::UShort;
    } else if constexpr (std::is_same_v<U, int>) {
        return ParamSourceType::Int;
    } else if constexpr (std::is_same_v<U, unsigned int>) {
        return ParamSourceType::UInt;
    } else if constexpr (std::is_same_v<U, long>) {
        return ParamSourceType::Long;
    } else if constexpr (std::is_same_v<U, unsigned long>) {
        return ParamSourceType::ULong;
    } else if constexpr (std::is_same_v<U, long long>) {
        return ParamSourceType::LongLong;
    } else if constexpr (std::is_same_v<U, unsigned long long>) {
        return ParamSourceType::ULongLong;
    } else if constexpr (std::is_same_v<U, float>) {
        return ParamSourceType::Float;
    } else if constexpr (std::is_same_v<U, double>) {
        return ParamSourceType::Double;
    } else {
        static_assert(std::is_same_v<U, long double>, "param_source_type: unhandled arithmetic type");
        return ParamSourceType::LongDouble;
    }
}

/// The alias and the mapping have to agree, or a descriptor written by
/// @ref param_source_type never compares equal to the alias a caller wrote.
/// The two are derived from the same platform question, so this only fires if
/// one of them stops asking it.
static_assert(param_source_type<std::int64_t>() == ParamSourceType::Int64,
              "ParamSourceType::Int64 must alias whichever of long / long long is std::int64_t here");

/**
 * @brief Metadata for @c WriteParam nodes, explicit dataflow write into a Pipeline parameter.
 *
 * Reads a scalar tensor's value (or evaluates a callback) and stores the
 * result into ``params[name]``. Makes the parameter dependency visible to
 * the scheduler so subsequent @c View nodes that reference the same
 * parameter are correctly ordered.
 */
struct WriteParamDescriptor {
    /// The descriptor's name: its identity inside an @ref OpData and in a saved graph.
    static constexpr std::string_view descriptor_name = "WriteParamDescriptor";
    std::string                       name; ///< Parameter name to write.

    /// Scalar tensor to read (0 when using @ref source_expr).
    ///
    /// A structural record, not the operand the executor reads: execution
    /// resolves the source through the node's own @ref Node::inputs, which is
    /// what every pass rewrites. The two agree at capture and the dataflow list
    /// is authoritative if they ever disagree.
    TensorId source_id{0};

    /// The C++ type of the scalar at @ref source_id.
    ///
    /// @ref TensorHandle::dtype cannot answer this: it names the four BLAS
    /// element types and reports ``Unknown`` for every integral one, and a loop
    /// bound written through @c write_param is an integer far more often than
    /// it is a double. A rebuilt executor has to know the width and the
    /// signedness of the storage it reads before it can narrow the value to the
    /// @c std::int64_t a @ref ParamTable holds.
    ///
    /// Meaningless on the callback arm, where there is no storage to decode.
    ParamSourceType source_type{ParamSourceType::Int64};

    /// Optional: compute the value from an expression rather than from a tensor.
    ///
    /// Unset means the tensor arm above. Set means the value comes from a
    /// @ref BoundExpr, which is a literal, a named @ref ParamTable entry, or a
    /// callback. Only the callback arm blocks a save, and
    /// @ref reconstruction_blocker inspects the arm to say so per node --
    /// @ref OpKind::WriteParam is a reconstructible KIND either way.
    ///
    /// An ``optional`` rather than a bare @ref BoundExpr because a default
    /// ``BoundExpr`` is the literal 0, which is a legitimate value and
    /// therefore cannot double as "no expression here".
    std::optional<BoundExpr> source_expr;
};

namespace detail {

/// Fill an EinsumDescriptor's fields from a parsed spec. Does NOT set the gemm
/// hint or the packed-GEMM site; callers that need a self-contained node should
/// use @ref Graph::make_einsum_node instead of assembling those by hand.
EINSUMS_EXPORT EinsumDescriptor build_einsum_descriptor(ParsedEinsumSpec const &parsed, PrefactorScalar c_pf, PrefactorScalar ab_pf,
                                                        bool conj_a = false, bool conj_b = false);

/// The scalars an einsum descriptor's fields describe: its prefactors and conjugation flags.
[[nodiscard]] EINSUMS_EXPORT EinsumParams einsum_params_of(EinsumDescriptor const &desc);

/// The index state an einsum descriptor's fields describe: its index lists, links, operators and
/// conjugation flags, with the spec rendered from them for diagnostics.
[[nodiscard]] EINSUMS_EXPORT EinsumIndices einsum_indices_of(EinsumDescriptor const &desc);

/// Set @p spec's link, target and all-index lists from its three index lists, which are the only
/// ones it states: the other three are derived, and every builder derives them this one way.
EINSUMS_EXPORT void derive_index_roles(packed_gemm::ContractionSpec &spec);

/**
 * @brief Name a space for a diagnostic, without trusting the id.
 * @param[in] registry Registry the id is expected to come from. May be null.
 * @param[in] id The id to name.
 * @return The registered name, or a ``#<value>`` placeholder when the id cannot be resolved.
 *
 * An id that does not resolve is a caller error the conflict message still has to be able to
 * print, so this never throws and never leaves the reader with nothing to go on.
 */
[[nodiscard]] EINSUMS_EXPORT std::string space_label(SpaceRegistry const *registry, SpaceId id);

/**
 * @brief One operand's contribution to a contraction's letter-to-space map.
 *
 * A plain pair of pointers rather than a copy: @ref build_letter_spaces reads both vectors and
 * keeps neither, and a contraction has exactly three of these.
 */
struct LetterSpaceOperand {
    char const                     *label{"A"};       ///< Operand name used in diagnostics.
    std::vector<std::string> const *indices{nullptr}; ///< This operand's index letters, in slot order.
    std::vector<SpaceId> const     *spaces{nullptr};  ///< This operand's per-slot annotation, possibly empty.
};

/**
 * @brief Resolve the index letters of one contraction against its operands' slot annotations.
 *
 * Walks A, then B, then C, binding each letter to the space annotated on the slot it occupies.
 * The rules are the strict ones of the design's section 1.3, and inheritance (writing a resolved
 * space back onto an unannotated slot) is deliberately NOT one of them: that is a propagation
 * pass's job, and doing it here would spread one wrong annotation silently.
 *
 * - A letter meeting only unannotated slots gets no entry at all.
 * - A letter meeting one annotated and one unannotated slot takes the annotated side, for THIS
 *   node's map only.
 * - A letter meeting two DIFFERENT spaces is a capture-time error, whether the two slots sit on
 *   different operands or are the two slots of a repeated (diagonal) letter within one operand.
 *
 * @param[in] operands The operands to walk, in the order their names should appear in a
 *            diagnostic.
 * @param[in] registry Registry the annotated ids belong to, used only to name spaces in the
 *            error message. May be null.
 * @param[in] context Caller name to prefix a diagnostic with, e.g. ``"cg::einsum"``.
 * @return The letter-to-space bindings, sorted by letter. Empty when no operand is annotated.
 * @throws std::invalid_argument when one letter binds two different spaces.
 *
 * An operand whose annotation is shorter than its index list (which a well-formed graph never
 * produces, since annotation is validated against the tensor's rank) contributes only the slots
 * it covers.
 */
[[nodiscard]] EINSUMS_EXPORT std::vector<std::pair<std::string, SpaceId>>
build_letter_spaces(std::span<LetterSpaceOperand const> operands, SpaceRegistry const *registry, std::string_view context);

/**
 * @brief Derive an output tensor's per-slot annotation from a contraction's letter map.
 * @param[in] c_indices The output operand's index letters, in slot order.
 * @param[in] letter_spaces The contraction's letter-to-space bindings.
 * @return One space per output slot, or an EMPTY vector when any output letter is unbound.
 *
 * All-or-nothing on purpose: a half-filled annotation would be indistinguishable from a
 * deliberately partial one, and the point of inferring here is that the result is as trustworthy
 * as a declaration.
 */
[[nodiscard]] EINSUMS_EXPORT std::vector<SpaceId> spaces_from_letters(std::vector<std::string> const                     &c_indices,
                                                                      std::vector<std::pair<std::string, SpaceId>> const &letter_spaces);

} // namespace detail

/**
 * @brief A type @ref OpData can hold: a copyable struct naming itself with a
 *        ``static constexpr std::string_view descriptor_name``.
 *
 * The name is the descriptor's identity, both inside an @ref OpData and in a
 * saved graph, so it must be unique; by convention it is the type's own name.
 * Nothing else is required, so a descriptor may be declared anywhere, including
 * outside this library.
 */
template <typename D>
concept NodeDescriptor = std::copy_constructible<D> && std::is_class_v<D> && requires {
    { D::descriptor_name } -> std::convertible_to<std::string_view>;
};

namespace detail {
/// The type-erased interface behind an @ref OpData: one owned descriptor, copied and named.
struct OpDataConcept {
    virtual ~OpDataConcept()                                                   = default;
    [[nodiscard]] virtual std::unique_ptr<OpDataConcept> clone() const         = 0;
    [[nodiscard]] virtual std::string_view               name() const noexcept = 0;
    /// Whether @p other, which holds the same descriptor type, holds an equal value; empty when
    /// the type has no ``operator==``.
    [[nodiscard]] virtual std::optional<bool> equals(OpDataConcept const &other) const = 0;
};

/// The @ref OpDataConcept holding a @p D.
template <typename D>
struct OpDataModel final : OpDataConcept {
    explicit OpDataModel(D d) : value(std::move(d)) {}
    [[nodiscard]] std::unique_ptr<OpDataConcept> clone() const override { return std::make_unique<OpDataModel>(value); }
    [[nodiscard]] std::string_view               name() const noexcept override { return D::descriptor_name; }
    [[nodiscard]] std::optional<bool>            equals(OpDataConcept const &other) const override {
        if constexpr (std::equality_comparable<D>) {
            return value == static_cast<OpDataModel const &>(other).value;
        } else {
            return std::nullopt;
        }
    }
    D value;
};
} // namespace detail

/**
 * @brief A node's operation-specific descriptor, or none.
 *
 * Each Node stores an OpData that may hold the metadata an optimization pass or
 * @ref build_executor reads: an @ref EinsumDescriptor, a @ref ScaleDescriptor and
 * so on. A node with no special metadata holds nothing (@ref empty).
 *
 * The set of descriptors is open: any @ref NodeDescriptor can be held, however
 * it was declared, which is what lets a tensor backend outside this library
 * describe operations of its own. The descriptor is owned by value - copying an
 * OpData copies it, and a pass that edits it through @ref get_if edits this
 * node's copy - and identified by its @c descriptor_name, which is also how a
 * saved graph names it. Comparing names rather than types is what keeps
 * identity correct across shared libraries.
 */
class EINSUMS_EXPORT OpData {
    template <NodeDescriptor D>
    [[nodiscard]] D *find() const noexcept {
        if (_model != nullptr && _model->name() == std::string_view{D::descriptor_name}) {
            return &static_cast<detail::OpDataModel<D> *>(_model.get())->value;
        }
        return nullptr;
    }

    /// Why get<D>() failed, as a message naming both descriptors.
    [[noreturn]] void throw_wrong_descriptor(std::string_view wanted) const;

  public:
    /// No descriptor.
    OpData() noexcept = default;

    /// Hold a copy of @p descriptor. Implicit, so a descriptor converts wherever an OpData is expected.
    template <typename D>
        requires(!std::is_same_v<std::remove_cvref_t<D>, OpData>) && NodeDescriptor<std::remove_cvref_t<D>>
    OpData(D &&descriptor) // NOLINT(google-explicit-constructor)
        : _model(std::make_unique<detail::OpDataModel<std::remove_cvref_t<D>>>(std::forward<D>(descriptor))) {}

    OpData(OpData const &other) : _model(other._model != nullptr ? other._model->clone() : nullptr) {}
    OpData(OpData &&) noexcept = default;
    OpData &operator=(OpData const &other) {
        if (this != &other) {
            _model = other._model != nullptr ? other._model->clone() : nullptr;
        }
        return *this;
    }
    OpData &operator=(OpData &&) noexcept = default;
    ~OpData()                             = default;

    /// The held descriptor if it is a @p D, else null.
    template <NodeDescriptor D>
    [[nodiscard]] D *get_if() noexcept {
        return find<D>();
    }

    /// The held descriptor if it is a @p D, else null.
    template <NodeDescriptor D>
    [[nodiscard]] D const *get_if() const noexcept {
        return find<D>();
    }

    /// Whether the held descriptor is a @p D. Ask @ref empty whether none is held.
    template <NodeDescriptor D>
    [[nodiscard]] bool holds() const noexcept {
        return find<D>() != nullptr;
    }

    /// The held descriptor, which must be a @p D.
    /// @throws std::logic_error naming both descriptors when it is not.
    template <NodeDescriptor D>
    [[nodiscard]] D &get() {
        if (D *d = find<D>()) {
            return *d;
        }
        throw_wrong_descriptor(D::descriptor_name);
    }

    /// The held descriptor, which must be a @p D.
    /// @throws std::logic_error naming both descriptors when it is not.
    template <NodeDescriptor D>
    [[nodiscard]] D const &get() const {
        if (D const *d = find<D>()) {
            return *d;
        }
        throw_wrong_descriptor(D::descriptor_name);
    }

    /// Whether @p other holds a descriptor of the same type as this one (both empty included).
    [[nodiscard]] bool same_type_as(OpData const &other) const noexcept { return name() == other.name(); }

    /**
     * @brief Whether @p other holds an equal descriptor.
     *
     * @return True or false when it can tell: two empty OpData are equal, and different
     *         descriptor types never are. Empty when both hold one type that defines no
     *         ``operator==``, which a descriptor declared outside this library may not.
     */
    [[nodiscard]] std::optional<bool> equals(OpData const &other) const {
        if (_model == nullptr || other._model == nullptr) {
            return _model == other._model;
        }
        if (!same_type_as(other)) {
            return false;
        }
        return _model->equals(*other._model);
    }

    /// Whether no descriptor is held.
    [[nodiscard]] bool empty() const noexcept { return _model == nullptr; }

    /// The held descriptor's @c descriptor_name, for diagnostics and serialization:
    /// ``"EinsumDescriptor"``, or ``"no descriptor"`` when @ref empty.
    [[nodiscard]] std::string_view name() const noexcept { return _model != nullptr ? _model->name() : std::string_view{"no descriptor"}; }

  private:
    std::unique_ptr<detail::OpDataConcept> _model;
};

/**
 * @brief What a node does that its tensor lists do not show.
 *
 * Hoisting, merging and dead-node elimination reason from a node's inputs and outputs. A
 * library operation declares every tensor it touches, so the defaults describe it. A
 * closure supplied by the caller can do anything: read a variable captured by reference,
 * read a loop parameter through the graph's @ref ParamTable, print, or write a file.
 * @c cg::custom therefore records @ref opaque_effects unless the caller declares the
 * operation pure.
 */
struct NodeEffects {
    /// The outputs are a function of the inputs and the descriptor alone, so running the
    /// node once in place of many, or once for two identical nodes, gives the same result.
    bool deterministic{true};
    /// The node acts outside its declared outputs, so it may not be removed when nothing
    /// reads them. Such a node writes @ref any_named_key, and one that is not deterministic
    /// reads it (see @ref named_writes).
    bool external_effects{false};

    friend bool operator==(NodeEffects const &, NodeEffects const &) = default;
};

/// @brief Nothing is known about the node beyond its tensor lists: neither hoisted, merged
///        nor removed, and ordered against every access to a named resource (it reads and
///        writes @ref any_named_key).
inline constexpr NodeEffects opaque_effects{.deterministic = false, .external_effects = true};

/**
 * @brief One place a node can run: the host, or the device with a given ordinal.
 *
 * What a placement policy answers with and what @ref EligiblePlaces is a set of. @ref Target names
 * the two places a placement pass plans between; @ref Place::of maps it, with
 * @c Target::CPU as the host and @c Target::GPU as device 0, the only device the runtime drives.
 *
 * @versionadded{2.0.0}
 */
class Place {
  public:
    /// @brief The host.
    [[nodiscard]] static constexpr Place host() noexcept { return Place{}; }

    /// @brief Device @p ordinal.
    [[nodiscard]] static constexpr Place device(int ordinal = 0) noexcept { return Place{ordinal}; }

    /// @brief The place a @ref Target names: the host for @c Target::CPU, device 0 for @c Target::GPU.
    [[nodiscard]] static constexpr Place of(Target target) noexcept { return target == Target::GPU ? device(0) : host(); }

    /// @brief Whether this is the host.
    [[nodiscard]] constexpr bool is_host() const noexcept { return _ordinal < 0; }

    /// @brief Whether this is a device.
    [[nodiscard]] constexpr bool is_device() const noexcept { return _ordinal >= 0; }

    /// @brief The device's ordinal; -1 for the host.
    [[nodiscard]] constexpr int ordinal() const noexcept { return _ordinal; }

    friend constexpr bool operator==(Place const &, Place const &) noexcept = default;

  private:
    constexpr Place() noexcept = default;
    constexpr explicit Place(int ordinal) noexcept : _ordinal(ordinal) {}

    int _ordinal{-1}; ///< -1: the host; k at or above 0: device k.
};

/**
 * @brief Which places a node can run on: always the host, and any number of devices.
 *
 * This answers "can", never "should". A node is eligible for a device when a kernel exists for
 * its shape and element type on this machine; whether running it there pays is a separate
 * question for a placement pass, which reads this set instead of re-deriving the capability.
 *
 * The set is a resource fact about this machine and this process. A pass writes it (see
 * @ref passes::DeviceEligibility), a saved graph never carries it, and a loaded graph starts
 * host-only until the pass runs again. Devices are named by ordinal so a machine with several
 * is expressible; today the runtime drives one, ordinal 0.
 *
 * @versionadded{2.0.0}
 */
class EligiblePlaces {
  public:
    /// @brief The most devices one set can name.
    static constexpr int max_devices = 32;

    /// @brief Host only, which is what a node starts as.
    constexpr EligiblePlaces() noexcept = default;

    /// @brief The host can run every node, so this is always true.
    [[nodiscard]] static constexpr bool host() noexcept { return true; }

    /// @brief Whether device @p ordinal can run the node. False for an ordinal outside the range.
    [[nodiscard]] constexpr bool device(int ordinal) const noexcept {
        return ordinal >= 0 && ordinal < max_devices && ((_devices >> ordinal) & 1U) != 0;
    }

    /// @brief Whether any device can run the node.
    [[nodiscard]] constexpr bool any_device() const noexcept { return _devices != 0; }

    /// @brief Add device @p ordinal to the set. An ordinal outside the range is ignored.
    constexpr void add_device(int ordinal) noexcept {
        if (ordinal >= 0 && ordinal < max_devices) {
            _devices |= std::uint32_t{1} << ordinal;
        }
    }

    /// @brief Whether @p place is in the set: the host always, a device when it was added.
    [[nodiscard]] constexpr bool contains(Place place) const noexcept { return place.is_host() || device(place.ordinal()); }

    /// @brief Drop every device, leaving the host.
    constexpr void clear_devices() noexcept { _devices = 0; }

    friend constexpr bool operator==(EligiblePlaces const &, EligiblePlaces const &) noexcept = default;

  private:
    std::uint32_t _devices{0}; ///< Bit k set: device k is eligible.
};

/**
 * @brief A single operation node in the computation graph.
 *
 * Each node represents one captured operation (einsum, scale, gemm, etc.).
 * It contains:
 * - A type-erased executor lambda that performs the actual computation
 * - Input/output tensor IDs expressing data dependencies
 * - Operation metadata for optimization passes
 *
 * Nodes are created automatically by the graph-aware operation wrappers
 * in the einsums::compute_graph namespace during capture.
 *
 * @see Graph::add_node()
 * @see CaptureContext::record()
 */
struct Node {
    NodeId id{unassigned_node_id}; ///< Unique within its graph, issued by the graph (see @ref unassigned_node_id)
    OpKind kind{OpKind::Custom};   ///< Operation type for pattern matching
    Target target{Target::CPU};    ///< Execution target (set by GPUPlacement pass)

    /// @brief The places this node can run on, set by the DeviceEligibility pass.
    ///
    /// Host only until that pass (or GPUPlacement, which calls the same function) has run. A fact
    /// about this machine, so it is never saved and a loaded graph recomputes it; see
    /// @ref EligiblePlaces.
    EligiblePlaces eligible{};

    /// @brief Threads this node's kernel is to execute with; 0 means unplanned
    ///        and is executed exactly as width 1.
    ///
    /// @ref DataflowExecutor guarantees a node with a width above 1 sees exactly
    /// that many threads in @c omp_get_max_threads(), for the duration of the
    /// node and on whichever thread runs it. The vendor BLAS sees the width
    /// only where the vendor supports per-caller widths (MKL); an
    /// OpenMP-threaded OpenBLAS does not, so vendor calls made under the width
    /// are clamped back to one thread (see @ref blas::set_moldable_width_scope)
    /// and the planner never assigns such a node a width to begin with
    /// (@ref blas_route_is_moldable).
    /// @ref SequentialExecutor and @ref OpenMPExecutor ignore the field, so a
    /// graph carrying widths behaves exactly as an unplanned one under them.
    ///
    /// A width is a tuning artifact of one machine and one process: it is chosen
    /// against the thread count the plan was made for and is deliberately never
    /// serialized with the graph. Sits in the padding after @c target rather
    /// than beside the other scheduling metadata so it costs the node nothing.
    std::uint16_t thread_width{0};

    /// @brief Admission urgency: the longest remaining path from this node to a
    ///        sink, in estimated NANOSECONDS under the planned widths.
    ///
    /// @ref DataflowExecutor admits ready nodes in decreasing order of this,
    /// ties broken by node position. 0 means unplanned, and then the executor
    /// derives a structural hop count instead, which is the same ordering
    /// without the times.
    ///
    /// Nanoseconds rather than a double because the budget's ordering key is an
    /// integer and an exact comparison is what makes admission order a function
    /// of the graph rather than of rounding. Written by the ThreadPlanning pass
    /// alongside @ref thread_width, and never serialized for the same reason.
    std::int64_t admission_priority{0};

    std::string label; ///< Human-readable label for profiling and debugging

    /**
     * @brief Type-erased executor that performs the captured operation.
     *
     * This lambda captures the fully-resolved template call at capture time.
     * All template parameters (types, ranks, indices) are baked into the lambda.
     * On execution, it simply calls the captured function, no re-dispatch needed.
     *
     * @warning The lambda captures tensor references. All referenced tensors must
     *          outlive the graph. Use Graph::create_tensor() for intermediates.
     */
    std::function<void()> execute;

    /**
     * @brief The CPU executor of a node GPUPlacement placed.
     *
     * GPUPlacement copies @ref execute here when it sets the target to GPU and
     * leaves @ref execute as it was, so the two are the same callable. The
     * serial replay runs @ref execute when its GPU dispatch declines; nothing
     * reads this field to execute.
     *
     * Empty for CPU nodes and transfer nodes.
     */
    std::function<void()> cpu_fallback;

    /**
     * @brief Asynchronous start phase for I/O nodes.
     *
     * When set, the DataflowExecutor calls async_start to begin an
     * asynchronous operation (e.g., initiate a disk read) as soon as
     * predecessors complete. Independent compute nodes can then overlap
     * with the I/O. The async_finish lambda is called before any consumer
     * of this node runs.
     *
     * Empty for non-async nodes. SequentialExecutor and OpenMPExecutor
     * ignore this field and call the synchronous execute lambda instead.
     */
    std::function<void()> async_start;

    /**
     * @brief Asynchronous finish/synchronize phase for I/O nodes.
     *
     * When set, waits for the operation started by async_start to complete.
     * Called by the DataflowExecutor before any consumer of this node runs.
     *
     * Empty for non-async nodes.
     */
    std::function<void()> async_finish;

    /**
     * @brief The executor a pass wrote for this node, because @ref build_executor cannot derive
     *        it from the node's fields; empty when the node's executor is the builder's.
     *
     * Set through ``NodeEdit::set_executor`` or @ref use_custom_executor. A commit of
     * ``Graph::edit`` runs it rather than rebuilding the node, and refuses an edit that changes
     * what the node reads or writes without giving it a new one.
     *
     * Held once and shared: @ref execute calls through it, so an executor that keeps state of
     * its own keeps one state however often the node is edited, and copies of the node share it.
     *
     * @versionadded{2.0.0}
     */
    std::shared_ptr<std::function<void()>> custom_execute;

    /**
     * @brief The asynchronous start phase a pass wrote, kept apart from @ref async_start so that a
     *        commit can run the node's @ref pre_run hooks ahead of it without wrapping it twice.
     *
     * @versionadded{2.0.0}
     */
    std::shared_ptr<std::function<void()>> custom_async_start;

    /**
     * @brief Whether the node has done all it ever will: it ran once while the graph was
     *        optimized and wrote constants, so its executor does nothing, whatever its fields say.
     *
     * @versionadded{2.0.0}
     */
    bool folded{false};

    /**
     * @brief Work that runs before the node's executor on every replay, in order, whichever
     *        executor a commit gives the node.
     *
     * @versionadded{2.0.0}
     */
    std::vector<std::function<void()>> pre_run;

    std::vector<TensorId> inputs;  ///< TensorIds of tensors read by this operation
    std::vector<TensorId> outputs; ///< TensorIds of tensors written by this operation

    /**
     * @brief Operation-specific metadata for optimization passes.
     *
     * Contains EinsumDescriptor, ScaleDescriptor, PermuteDescriptor, or
     * empty for operations without special metadata.
     */
    OpData op_data;

    size_t estimated_flops{0}; ///< Estimated floating-point operations (for cost modeling)
    size_t estimated_bytes{0}; ///< Estimated memory traffic in bytes (for cost modeling)

    /// Stream assignment for async execution (set by StreamAssignment pass).
    /// 0 = default/compute stream, 1 = transfer stream.
    int stream_id{0};

    /// What the node does beyond its tensor lists. Library operations keep the default;
    /// @c cg::custom records @ref opaque_effects unless declared pure.
    NodeEffects effects;
};

/**
 * @brief Give a node the executor its pass wrote, marking it as one @ref build_executor cannot make.
 *
 * For a node that is not yet in a graph; a node already in one takes its executor through
 * ``NodeEdit::set_executor``.
 * @param[in,out] node     The node.
 * @param[in]     executor What it runs.
 * @versionadded{2.0.0}
 */
inline void use_custom_executor(Node &node, std::function<void()> executor) {
    node.custom_execute = std::make_shared<std::function<void()>>(std::move(executor));
    node.execute        = [shared = node.custom_execute]() { (*shared)(); };
}

/**
 * @brief How a replay is to run a node: the fields that say when and how wide, not what.
 *
 * No executor is built from these and no analysis reads them, so ``Graph::set_schedule`` changes
 * them without the follow-up a ``Graph::edit`` does.
 *
 * @versionadded{2.0.0}
 */
struct NodeSchedule {
    std::uint16_t thread_width{0};       ///< See @ref Node::thread_width.
    std::int64_t  admission_priority{0}; ///< See @ref Node::admission_priority.
    int           stream_id{0};          ///< See @ref Node::stream_id.
};

/**
 * @brief The schedule @p node carries now.
 * @param[in] node The node.
 * @return Its schedule fields.
 * @versionadded{2.0.0}
 */
[[nodiscard]] inline NodeSchedule schedule_of(Node const &node) noexcept {
    return {.thread_width = node.thread_width, .admission_priority = node.admission_priority, .stream_id = node.stream_id};
}

/// @brief The letter lists of a node that carries any: an einsum's (live) or a permute's.
struct NodeIndexLists {
    std::vector<std::string> const *c{nullptr}; ///< The output's indices.
    std::vector<std::string> const *a{nullptr}; ///< The first input's indices.
    std::vector<std::string> const *b{nullptr}; ///< The second input's indices; null for a permute.
    /// The permutation operators applied to the result. A rewrite that re-states the node must
    /// carry them, and one that slices an axis they name must not slice it.
    std::vector<PermutationOperator> const *operators{nullptr};
};

/// @brief The letter lists of @p node, or an empty result for a kind that has none.
///
/// An einsum's lists are the live ones (see @ref live_index_lists). Pointers into the node's
/// descriptor, valid while it is.
[[nodiscard]] EINSUMS_EXPORT std::optional<NodeIndexLists> node_index_lists(Node const &node) noexcept;

/// @brief Names of @ref ParamTable entries this node WRITES - the parameter
///        analogue of @ref Node::outputs.
///
/// A @c WriteParam node's entire effect is this write. It travels through the
/// parameter table rather than through any tensor, so a TensorId-keyed
/// dependency scan cannot see it, and in the callback form the node carries no
/// tensor operands at all - which reads to an unguarded pass as "no inputs,
/// therefore unconditionally movable". Schedulers pair this with
/// @ref param_reads to order parameter writes against their consumers. A registered descriptor
/// adds the writes its @c accesses hook reports (DescriptorHooks.hpp).
[[nodiscard]] EINSUMS_EXPORT std::vector<std::string> param_writes(Node const &node);

/// @brief Names of @ref ParamTable entries this node READS - the analogue of
///        @ref Node::inputs.
///
/// A @c View whose slice bounds name a parameter re-resolves them every time it
/// executes, so it must stay ordered after whatever writes them. The same is
/// true of a conditional or a loop whose predicate compares parameters, and of
/// a @c WriteParam whose source is itself a named parameter.
///
/// Callback-valued bounds and callback predicates are deliberately NOT reported
/// here: they name nothing, so no edge can be derived. Use
/// @ref has_runtime_view_bounds to ask the weaker question "does this slice move
/// at all", which is what hoisting and folding need. A @ref PredExpr::FlagTest
/// names nothing either, by construction: its array rides outside the dataflow
/// exactly as @ref LuPivots does.
///
/// A registered descriptor adds the reads its @c accesses hook reports (DescriptorHooks.hpp).
[[nodiscard]] EINSUMS_EXPORT std::vector<std::string> param_reads(Node const &node);

/// @brief Every named resource outside the tensor dataflow this node WRITES, as ordering keys.
///
/// The union of @ref param_writes (as ``param:<name>``) and the disk dataset a @c DiskWrite
/// stores (as ``disk:<file>#<dataset>``). A disk read and a disk write of one dataset share no
/// tensor, since the read names only its destination and the write only its source, so a
/// TensorId-keyed scan let a read of a dataset move ahead of the graph's own write to it and
/// return the file's previous contents. Anything that orders nodes pairs this with
/// @ref named_reads exactly as it pairs outputs with inputs.
///
/// A control-flow node (loop, conditional, setup) also reports every key written anywhere in
/// its child graphs, as @ref Graph::effective_io does for tensors. A dataset stored inside a
/// loop and loaded after it otherwise shares no edge with the loop, and the load can be
/// scheduled ahead of it.
///
/// A node with @ref NodeEffects::external_effects writes @ref any_named_key, and one that is not
/// @ref NodeEffects::deterministic reads it: a closure the graph cannot see into may print, write
/// a file another node reads, or read a parameter a @c WriteParam sets, and shares no tensor with
/// any of them. The effects are @ref effects_of's answer, so a registered descriptor's @c effects
/// hook decides them, and its @c accesses hook adds named writes of its own.
[[nodiscard]] EINSUMS_EXPORT std::vector<std::string> named_writes(Node const &node);

/// @brief The named key that stands for every named resource: an access to it conflicts with an
///        access to any key. Compare keys with @ref named_keys_overlap, not with ``==``.
inline constexpr std::string_view any_named_key = "*";

/// @brief True when accesses to @p a and @p b may touch the same named resource.
[[nodiscard]] constexpr bool named_keys_overlap(std::string_view a, std::string_view b) noexcept {
    return a == b || a == any_named_key || b == any_named_key;
}

/// @brief True when any key in @p keys may touch the same named resource as @p key.
[[nodiscard]] inline bool named_keys_contain(std::vector<std::string> const &keys, std::string_view key) noexcept {
    return std::ranges::any_of(keys, [key](std::string const &k) { return named_keys_overlap(k, key); });
}

/// @brief Every named resource outside the tensor dataflow this node READS, as ordering keys:
///        @ref param_reads and the dataset a @c DiskRead loads, plus, for a control-flow node,
///        every key read anywhere in its child graphs, plus the named reads a registered
///        descriptor's @c accesses hook reports. See @ref named_writes.
[[nodiscard]] EINSUMS_EXPORT std::vector<std::string> named_reads(Node const &node);

/// @brief True when a @c View's slice is resolved from runtime state (a named
///        parameter or a callback) rather than from literals.
///
/// Such a view aliases the same parent every iteration but describes a
/// different slice each time. Passes that would evaluate a node once and reuse
/// the result - constant folding, loop-invariant hoisting - must refuse it: the
/// parent input they inspect is genuinely invariant, and the part that moves is
/// not expressed as dataflow at all.
[[nodiscard]] EINSUMS_EXPORT bool has_runtime_view_bounds(Node const &node);

/**
 * @brief Visit the graphs one node CONTAINS: a loop's body, a conditional's two branches,
 *        a setup's body.
 *
 * @tparam NodeT ``Node`` or ``Node const``; a const node hands the visitor ``Graph const &``.
 * @tparam F Invocable taking that graph reference.
 * @param[in] node The node to look inside. A node holding any other descriptor has no child
 *            graph and is visited zero times.
 * @param[in] visit Called once per child graph that exists.
 * @param[in] include_setup False to skip a @c Setup body, visiting only loop bodies and
 *            conditional branches. For a walk whose order has to agree with a component that
 *            descends into those only (see @ref Graph::finish_replay_thread_plan), or one that
 *            must not touch what a setup body owns, since a replay may skip that body.
 *
 * Which descriptors carry a sub-graph, and in what order, was written out at seven sites
 * across three files. The order is part of the contract rather than a detail: the graph-IR
 * writer interns a control-flow node's boundary tensors BY POSITION, so a walk that visited
 * the else-branch first would place them in the dense order at indices nothing mentions them
 * at. Empty bodies are skipped, so a visitor never sees a null graph.
 *
 * Visits one level. A visitor that wants the whole subtree recurses itself, which is what
 * @ref Graph::for_each_subgraph is: this over every node of a graph.
 */
template <typename NodeT, typename F>
    requires std::is_same_v<std::remove_cv_t<NodeT>, Node>
void for_each_child_graph(NodeT &node, F &&visit, bool include_setup = true) {
    using GraphRef  = std::conditional_t<std::is_const_v<NodeT>, Graph const, Graph> &;
    auto const step = [&visit](std::shared_ptr<Graph> const &child) {
        if (child) {
            visit(static_cast<GraphRef>(*child));
        }
    };

    if (auto *loop = node.op_data.template get_if<LoopDescriptor>(); loop != nullptr) {
        step(loop->body);
    } else if (auto *cond = node.op_data.template get_if<ConditionalDescriptor>(); cond != nullptr) {
        step(cond->then_branch);
        step(cond->else_branch);
    } else if (include_setup) {
        if (auto *setup = node.op_data.template get_if<SetupDescriptor>(); setup != nullptr) {
            step(setup->body);
        }
    }
}

EINSUMS_NAMESPACE_END(compute_graph)
