//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/ComputeGraph/Optimizer.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::passes)

/**
 * @brief Divide by an energy denominator inside the operation that consumes the quotient, so
 *        neither the denominator nor the quotient is ever stored.
 *
 * An energy denominator ``D(i,j,a,b) = e_i + e_j - e_a - e_b`` holds nothing beyond its vectors,
 * yet the captured chain stores it whole, sweeps it to divide, and stores the quotient for one
 * reader. This pass matches that chain by its structure:
 *
 * - a ``cg::outer_sum`` writes D (its @ref OuterSumDescriptor records each axis's coefficient,
 *   and its inputs are the vectors);
 * - a ``direct_division`` writes ``T = alpha * X / D`` without accumulating;
 * - T is graph-owned scratch with exactly one reader, either an einsum that reads it as one operand
 *   or an axpby that adds it into its destination.
 *
 * The division and the reader become one @ref OpKind::DenominatorEinsum node at the reader's
 * position, which forms D per element from the vectors and divides X by it inside the sum. The
 * outer sum goes too once every division of its D has been fused. MP2 and MP2-F12 pair energies
 * are the einsum case, ``E(i,j) = sum_ab C(i,j,a,b) * g(i,j,a,b) / D(i,j,a,b)``, and a
 * coupled-cluster amplitude update ``t += r / D`` is the axpby case.
 *
 * Exact algebra, so it needs no tag (unlike `LaplaceTransform`, which approximates): each quotient
 * is the one the chain forms, D included bit for bit, but the einsum's terms are summed by the
 * fused kernel in its own fixed order, so the pass re-associates the reduction.
 *
 * Real element types only. It declines a division that accumulates, a quotient the graph does not
 * own or that more than one node reads, an einsum with permutation operators or a repeated letter,
 * a destination that aliases the dividend or a vector, and any write to the dividend or a vector
 * between the chain and its reader. Each decline is noted with the reason.
 *
 * @par Example (Python)
 * @code{.py}
 * with cg.capture(g):
 *     einsums.outer_sum(D, [e_o, e_o, e_v, e_v], [1.0, 1.0, -1.0, -1.0])
 *     einsums.linalg.direct_division(1.0, g_ijab, D, 0.0, T)
 *     einsums.einsum("i,j <- i,j,a,b ; i,j,a,b", E, C, T)
 * p = cg.DenominatorFusion()
 * pm = cg.PassManager(); pm.add(p)
 * g.apply(pm)   # p.num_fused -> 1; D and T are never written
 * @endcode
 * @versionadded{2.0.0}
 */
class APIARY_EXPOSE APIARY_MODULE("graph") APIARY_HOLDER(std::shared_ptr) EINSUMS_EXPORT DenominatorFusion : public OptimizerPass {
  public:
    APIARY_EXPOSE DenominatorFusion() = default;

    [[nodiscard]] std::string name() const override { return "DenominatorFusion"; }

    /// @copydoc OptimizerPass::understood_features
    /// Views and writes through views: the fused kernel walks every operand through its strides.
    /// Not permutation operators, conjugation, complex prefactors, mixed precision, grouped or
    /// tiled nodes, raw scalars or redirected slots, none of which the match reasons about.
    [[nodiscard]] std::optional<NodeFeatures> understood_features() const override {
        return NodeFeatures{} | NodeFeature::Views | NodeFeature::WritesView;
    }

    /// @copydoc OptimizerPass::phase
    /// A different kernel for the same algebra, chosen so the quotient is never stored: the node
    /// set changes for a machine reason, and a saved graph keeps the chain.
    [[nodiscard]] PassPhase phase() const override { return PassPhase::StructuralResource; }

    /// @copydoc OptimizerPass::tier
    ///
    /// Each quotient is the chain's bit for bit, but the fused kernel adds an einsum's terms in
    /// its own order rather than the contraction route's.
    [[nodiscard]] PassTier tier() const override { return PassTier::ReAssociating; }

    [[nodiscard]] std::vector<std::string> explain() const override;

    void reset_stats() override { _stats = {}; }

    /// Each loop body and branch is fused on its own level.
    [[nodiscard]] bool recurse_into_subgraphs() const override { return true; }

    /// Number of divisions examined in the last run.
    APIARY_EXPOSE APIARY_GETTER("num_candidates") [[nodiscard]] std::size_t num_candidates() const { return _stats.num_candidates; }

    /// Number of division and reader pairs fused in the last run.
    APIARY_EXPOSE APIARY_GETTER("num_fused") [[nodiscard]] std::size_t num_fused() const { return _stats.num_fused; }

    /// Number of outer sums removed because every division of their result was fused.
    APIARY_EXPOSE APIARY_GETTER("num_sums_removed") [[nodiscard]] std::size_t num_sums_removed() const { return _stats.num_sums_removed; }

  protected:
    bool transform(Graph &graph) override;

  private:
    /// What one run found, which reset_stats starts afresh.
    struct Stats {
        std::size_t num_candidates{0};
        std::size_t num_fused{0};
        std::size_t num_sums_removed{0};
    };
    Stats _stats{};
};

EINSUMS_NAMESPACE_END(compute_graph::passes)
