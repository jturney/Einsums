//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CostModel.hpp>
#include <Einsums/ComputeGraph/Detail/TiledPricing.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

double tile_pair_cost_us(CostModel const &model, TiledContractionShape const &shape, std::vector<int> const &ucoord) {
    auto const &part = *shape.part;
    std::size_t tM = 1, tN = 1, tK = 1;
    for (std::size_t u = 0; u < part.size(); ++u) {
        auto const ext = static_cast<std::size_t>(part[u][static_cast<std::size_t>(ucoord[u])]);
        if (shape.in_c[u]) {
            (shape.in_a[u] ? tM : tN) *= ext;
        } else {
            tK *= ext;
        }
    }
    std::size_t const bytes = shape.element_size * (tM * tK + tK * tN + tM * tN);
    return std::max(model.cpu.estimate_gemm_time_us(tM, tN, tK), model.cpu.estimate_memory_time_us(bytes));
}

double densified_cost_us(CostModel const &model, TiledContractionShape const &shape) {
    auto const &part = *shape.part;
    std::size_t dM = 1, dN = 1, dK = 1;
    for (std::size_t u = 0; u < part.size(); ++u) {
        std::size_t extent = 0;
        for (int const sz : part[u]) {
            extent += static_cast<std::size_t>(sz);
        }
        if (shape.in_c[u]) {
            (shape.in_a[u] ? dM : dN) *= extent;
        } else {
            dK *= extent;
        }
    }
    std::size_t const bytes = shape.element_size * (dM * dK + dK * dN + 2 * dM * dN);
    return model.estimate_total_gemm_time_us(dM, dN, dK, shape.element_size, Target::CPU) +
           model.estimate_memory_time_us(bytes, Target::CPU);
}

std::vector<TilePairBlock> tile_blocks(CostModel const &model, TiledContractionShape const &shape, std::vector<bool> const &in_b,
                                       std::vector<std::vector<int>> const &ucoords, std::array<bool, 3> const &permuted) {
    auto const       &part = *shape.part;
    std::size_t const nu   = part.size();

    enum class Role : std::uint8_t { Row, Col, K, Batch };
    std::vector<Role> role(nu);
    for (std::size_t u = 0; u < nu; ++u) {
        bool const a = shape.in_a[u], b = in_b[u], c = shape.in_c[u];
        if (c) {
            role[u] = a && b ? Role::Batch : (a ? Role::Row : Role::Col);
        } else if (a && b) {
            role[u] = Role::K;
        } else {
            return {}; // summed within one operand: a trace, not a GEMM
        }
    }

    // The three keys of a pair, each prefixed by its batch coordinates, interned to node ids.
    std::map<std::pair<Role, std::vector<int>>, std::size_t> ids;
    std::vector<std::size_t>                                 parent;
    auto const                                               intern = [&](Role r, std::vector<int> key) {
        auto const [it, fresh] = ids.try_emplace({r, std::move(key)}, parent.size());
        if (fresh) {
            parent.push_back(parent.size());
        }
        return it->second;
    };
    auto const find = [&](std::size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x         = parent[x];
        }
        return x;
    };
    auto const key = [&](std::vector<int> const &uc, Role r) {
        std::vector<int> out;
        for (std::size_t u = 0; u < nu; ++u) {
            if (role[u] == Role::Batch) {
                out.push_back(uc[u]);
            }
        }
        for (std::size_t u = 0; u < nu; ++u) {
            if (role[u] == r) {
                out.push_back(uc[u]);
            }
        }
        return out;
    };

    std::vector<std::array<std::size_t, 3>> pair_nodes;
    pair_nodes.reserve(ucoords.size());
    for (auto const &uc : ucoords) {
        std::size_t const r = intern(Role::Row, key(uc, Role::Row));
        std::size_t const c = intern(Role::Col, key(uc, Role::Col));
        std::size_t const k = intern(Role::K, key(uc, Role::K));
        parent[find(r)]     = find(k);
        parent[find(c)]     = find(k);
        pair_nodes.push_back({r, c, k});
    }

    // Elements of a key's tiles: the product of its role's tile extents, and of the batch ones.
    auto const elements = [&](std::vector<int> const &uc, Role r) {
        std::size_t e = 1;
        for (std::size_t u = 0; u < nu; ++u) {
            if (role[u] == r) {
                e *= static_cast<std::size_t>(part[u][static_cast<std::size_t>(uc[u])]);
            }
        }
        return e;
    };

    std::map<std::size_t, std::size_t>                         block_of; // root -> index into out, in first-pair order
    std::vector<TilePairBlock>                                 out;
    std::vector<std::set<std::size_t>>                         seen_rows, seen_cols, seen_ks;
    std::vector<std::set<std::pair<std::size_t, std::size_t>>> seen_a, seen_b, seen_c;
    for (std::size_t p = 0; p < ucoords.size(); ++p) {
        auto const &uc         = ucoords[p];
        auto const [r, c, k]   = pair_nodes[p];
        auto const [it, fresh] = block_of.try_emplace(find(k), out.size());
        std::size_t const b    = it->second;
        if (fresh) {
            out.emplace_back();
            out.back().batch = elements(uc, Role::Batch);
            seen_rows.emplace_back();
            seen_cols.emplace_back();
            seen_ks.emplace_back();
            seen_a.emplace_back();
            seen_b.emplace_back();
            seen_c.emplace_back();
        }
        seen_a[b].emplace(r, k);
        seen_b[b].emplace(c, k);
        seen_c[b].emplace(r, c);
        TilePairBlock &blk = out[b];
        ++blk.pairs;
        blk.pair_index.push_back(p);
        blk.tiles_us += tile_pair_cost_us(model, shape, uc);
        if (seen_rows[b].insert(r).second) {
            blk.m += elements(uc, Role::Row);
        }
        if (seen_cols[b].insert(c).second) {
            blk.n += elements(uc, Role::Col);
        }
        if (seen_ks[b].insert(k).second) {
            blk.k += elements(uc, Role::K);
        }
    }
    for (std::size_t b = 0; b < out.size(); ++b) {
        TilePairBlock &blk = out[b];
        blk.rows           = seen_rows[b].size();
        blk.cols           = seen_cols[b].size();
        blk.ks             = seen_ks[b].size();
        blk.complete       = blk.pairs == blk.rows * blk.cols * blk.ks;
        blk.a_tiles        = seen_a[b].size();
        blk.b_tiles        = seen_b[b].size();
        blk.c_tiles        = seen_c[b].size();
        // One GEMM of the block's extents per batch element, which carries its call and the
        // allocation of C's buffer; the gathers read the tiles and write A's and B's matrices, the
        // scatter reads C's matrix and reads and writes the tiles; the two gathers and the scatter
        // are nodes of their own, and A's and B's buffers allocations of their own; and every tile
        // stored out of its matrix's order costs a permute call.
        auto const       &cpu = model.cpu;
        std::size_t const mk = blk.m * blk.k, kn = blk.k * blk.n, mn = blk.m * blk.n;
        std::size_t const bytes = shape.element_size * blk.batch * (2 * (mk + kn) + 3 * mn);
        std::size_t const perms = (permuted[0] ? blk.a_tiles : 0) + (permuted[1] ? blk.b_tiles : 0) + (permuted[2] ? blk.c_tiles : 0);
        blk.block_us =
            static_cast<double>(blk.batch) * model.estimate_total_gemm_time_us(blk.m, blk.n, blk.k, shape.element_size, Target::CPU) +
            model.estimate_memory_time_us(bytes, Target::CPU) + 3.0 * cpu.kernel_launch_overhead_us + 2.0 * cpu.alloc_overhead_us +
            static_cast<double>(perms) * cpu.kernel_launch_overhead_us;
    }
    return out;
}

char const *&last_tiled_lowering() {
    thread_local char const *lowering = "";
    return lowering;
}

CostModel const &eager_tiled_cost_model() {
    static CostModel const model = CostModel::detect_default();
    return model;
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
