//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/**
 * @file Spaces.hpp
 * @brief Index-space annotations and the registry that holds them.
 *
 * An index space is what a tensor index means: occupied orbitals, an auxiliary basis, a grid.
 * Annotations carry a @ref SpaceId per index, and the passes ask the registry:
 *
 * - which of two extents is the small one (scale order, so a cost polynomial can be minimized
 *   symbolically before any tensor is bound),
 * - whether two spaces can share an element (disjointness, which is what makes a cross-space
 *   contraction provably zero),
 * - whether one space lives inside another (containment, e.g. a PNO subspace within the virtual
 *   space).
 *
 * @par What deliberately is NOT here
 * Machine policy (distribution, storage) lives in @ref SpacePolicy, keyed by name, so a saved
 * graph cannot carry the capturing machine's policy.
 *
 * @par Ids versus names
 * @ref SpaceId is registry-local; serialization writes names.
 *
 * @par Spaces are assumed non-empty
 * So a space is not disjoint from itself, and disjoint spaces are not contained in one another.
 */

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Python/Annotations.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/**
 * @brief How a space's extent grows with the size of the system.
 *
 * The extent scales as @c N^exponent for system size @c N (@ref constant, @ref linear, @ref power).
 * Advisory: lets a pass rank contraction orders before extents are bound.
 */
struct APIARY_EXPOSE APIARY_MODULE("graph") GrowthClass {
    /// Exponent of the system size that the extent follows. Defaults to linear growth.
    ///
    /// Read-only from Python, as a space's semantics are fixed at registration.
    APIARY_EXPOSE APIARY_READONLY double exponent{1.0};

    /// @brief A space whose extent does not grow with the system (exponent 0).
    /// @return The constant growth class.
    APIARY_EXPOSE [[nodiscard]] static constexpr GrowthClass constant() noexcept { return GrowthClass{0.0}; }

    /// @brief A space whose extent grows proportionally with the system (exponent 1).
    /// @return The linear growth class.
    APIARY_EXPOSE [[nodiscard]] static constexpr GrowthClass linear() noexcept { return GrowthClass{1.0}; }

    /// @brief A space whose extent grows as a user-chosen power of the system size.
    /// @param[in] exponent The exponent to use.
    /// @return The requested growth class.
    APIARY_EXPOSE [[nodiscard]] static constexpr GrowthClass power(double exponent) noexcept { return GrowthClass{exponent}; }

    /// @brief Compare two growth classes.
    /// @param[in] lhs Left operand.
    /// @param[in] rhs Right operand.
    /// @return True when the exponents are identical.
    [[nodiscard]] friend constexpr bool operator==(GrowthClass const &lhs, GrowthClass const &rhs) noexcept = default;
};

/**
 * @brief The semantics of one index space, and nothing else.
 *
 * Field-wise equality makes a repeated identical registration idempotent and a conflicting one an
 * error. An aggregate for designated initializers; Python uses @ref make_index_space.
 */
struct APIARY_EXPOSE APIARY_MODULE("graph") IndexSpace {
    /// Human-readable name, unique within a registry ("occ", "virt", "aux", "grid", ...).
    APIARY_EXPOSE APIARY_READONLY std::string name;

    /// Letter this space contributes to a symbolic cost polynomial ("o", "v", "x", "g", ...).
    APIARY_EXPOSE APIARY_READONLY std::string scale_symbol;

    /// Name a SYMBOLIC EXTENT over this space goes by ("no", "nv", ...). Empty when the space has
    /// none, and then an axis over it cannot be given a symbolic extent from the space alone.
    ///
    /// Distinct from @ref scale_symbol (the cost-polynomial letter) and @ref name. A ragged space
    /// uses ``"ragged:<space>"`` instead.
    APIARY_EXPOSE APIARY_READONLY std::string dim_symbol;

    /// Advisory extent, used only to break ties when no tensor instance is bound. Zero means unset.
    APIARY_EXPOSE APIARY_READONLY double typical_extent{0};

    /// How the extent grows with system size.
    APIARY_EXPOSE APIARY_READONLY GrowthClass growth{GrowthClass::linear()};

    /// @brief Compare two index spaces field by field.
    /// @param[in] lhs Left operand.
    /// @param[in] rhs Right operand.
    /// @return True when name, scale symbol, dim symbol, typical extent and growth all match.
    [[nodiscard]] friend bool operator==(IndexSpace const &lhs, IndexSpace const &rhs) = default;
};

/**
 * @brief Name the fields two same-named spaces disagree on, with both values.
 * @param[in] held What the registry already holds.
 * @param[in] offered What the second declaration asked for.
 * @return A comma-separated list such as @c "typical extent 4050 against 0", never empty for two
 *         spaces that compare unequal.
 *
 * So the message can say which declaration is repeated, e.g. two problem sizes deriving one space.
 */
[[nodiscard]] inline std::string describe_space_conflict(IndexSpace const &held, IndexSpace const &offered) {
    auto number = [](double value) {
        std::string text = std::to_string(value);
        if (text.find('.') != std::string::npos) {
            text.erase(text.find_last_not_of('0') + 1);
            if (!text.empty() && text.back() == '.') {
                text.pop_back();
            }
        }
        return text;
    };

    std::string differences;
    auto        add = [&differences](std::string_view field, std::string const &held_value, std::string const &offered_value) {
        if (held_value == offered_value) {
            return;
        }
        if (!differences.empty()) {
            differences += ", ";
        }
        differences += std::string(field) + " " + held_value + " against " + offered_value;
    };

    add("scale symbol", "'" + held.scale_symbol + "'", "'" + offered.scale_symbol + "'");
    add("dim symbol", "'" + held.dim_symbol + "'", "'" + offered.dim_symbol + "'");
    add("typical extent", number(held.typical_extent), number(offered.typical_extent));
    add("growth exponent", number(held.growth.exponent), number(offered.growth.exponent));
    return differences;
}

/**
 * @brief Build an @ref IndexSpace from its parts.
 * @param[in] name Human-readable name, unique within a registry.
 * @param[in] scale_symbol Letter this space contributes to a symbolic cost polynomial.
 * @param[in] typical_extent Advisory extent. Zero, the default, means unset.
 * @param[in] growth How the extent grows with system size. Linear by default.
 * @param[in] dim_symbol Name a symbolic extent over this space goes by ("no", "nv", ...). Empty, the
 *            default, when the space has none.
 * @return The space.
 *
 * For callers without aggregate initialization (Python).
 */
[[nodiscard]] APIARY_EXPOSE APIARY_MODULE("graph") APIARY_RENAME("index_space") inline IndexSpace
make_index_space(std::string name, std::string scale_symbol, double typical_extent = 0.0, GrowthClass growth = GrowthClass::linear(),
                 std::string dim_symbol = std::string{}) {
    return IndexSpace{.name           = std::move(name),
                      .scale_symbol   = std::move(scale_symbol),
                      .dim_symbol     = std::move(dim_symbol),
                      .typical_extent = typical_extent,
                      .growth         = growth};
}

/**
 * @brief Opaque handle to a space held by a @ref SpaceRegistry.
 *
 * Stable for the life of the registry that issued it, meaningless anywhere else. A
 * default-constructed id is invalid and every registry query rejects it.
 */
class APIARY_EXPOSE APIARY_MODULE("graph") SpaceId {
  public:
    /// @brief Construct an invalid id.
    APIARY_EXPOSE constexpr SpaceId() noexcept = default;

    /// @brief Whether this id refers to a registered space.
    /// @return True unless the id is default-constructed.
    APIARY_EXPOSE APIARY_GETTER("valid") [[nodiscard]] constexpr bool valid() const noexcept { return _value != invalid_value; }

    /// @brief The underlying registry-local index.
    /// @return The index, or @ref invalid_value for an invalid id. For debugging and hashing only.
    APIARY_EXPOSE APIARY_GETTER("value") [[nodiscard]] constexpr std::uint32_t value() const noexcept { return _value; }

    /**
     * @brief Whether two ids name the same space of the same registry.
     * @param[in] other The id to compare against.
     * @return True when both wrap the same registry-local index.
     *
     * @c operator== as a named method, bound as Python's @c __eq__.
     */
    APIARY_EXPOSE APIARY_OPERATOR("__eq__") [[nodiscard]] constexpr bool equals(SpaceId other) const noexcept {
        return _value == other._value;
    }

    /// Sentinel stored by an invalid id.
    static constexpr std::uint32_t invalid_value = static_cast<std::uint32_t>(-1);

    /// @brief Compare two ids.
    /// @param[in] lhs Left operand.
    /// @param[in] rhs Right operand.
    /// @return True when both name the same space of the same registry.
    [[nodiscard]] friend constexpr bool operator==(SpaceId const &lhs, SpaceId const &rhs) noexcept = default;

    /// @brief Order two ids so they can key an ordered container.
    /// @param[in] rhs Right operand.
    /// @return The ordering of the underlying indices, which is registration order.
    ///
    /// A member, unlike the tree's other spaceships, because the doc extractor renders it cleanly.
    [[nodiscard]] constexpr std::strong_ordering operator<=>(SpaceId const &rhs) const noexcept = default;

  private:
    friend class SpaceRegistry;

    /// @brief Construct an id for a registry slot.
    /// @param[in] value The registry-local index.
    explicit constexpr SpaceId(std::uint32_t value) noexcept : _value{value} {}

    std::uint32_t _value{invalid_value};
};

/**
 * @brief Answer to a relation query that may simply not be known.
 *
 * The registry knows only what was declared and what follows; a rewriting pass treats Unknown as No.
 */
// With the annotation macros in front, clang-format reads the enum base as a braced initializer
// and glues the brace to it.
// clang-format off
enum class APIARY_EXPOSE APIARY_MODULE("graph") Tristate : std::uint8_t {
    No,      ///< The relation is known not to hold.
    Yes,     ///< The relation is known to hold.
    Unknown, ///< Nothing declared or derivable settles the question.
};
// clang-format on

/**
 * @brief Name of a @ref Tristate value.
 * @param[in] value The value to name.
 * @return "No", "Yes" or "Unknown".
 */
[[nodiscard]] inline std::string_view tristate_name(Tristate value) noexcept {
    switch (value) {
    case Tristate::No:
        return "No";
    case Tristate::Yes:
        return "Yes";
    case Tristate::Unknown:
        return "Unknown";
    }
    return "Unknown";
}

// fmt formats a Tristate as its name through this, found by argument-dependent lookup. Left out of the API
// docs, which document format_as once, on the ComputeGraph page.
[[nodiscard]] inline std::string_view format_as(Tristate value) noexcept {
    return tristate_name(value);
}

/// How a space's axis should be laid out across ranks. Machine policy, never part of @ref IndexSpace.
enum class DistributionHint : std::uint8_t {
    None,      ///< Undecided. The planner is free to choose.
    Replicate, ///< Keep a full copy of this axis on every rank.
    Tile,      ///< Split this axis across ranks.
};

/// Where a space's data should preferentially live. Machine policy, never part of @ref IndexSpace.
enum class StorageHint : std::uint8_t {
    None,         ///< Undecided. The planner is free to choose.
    PreferMemory, ///< Keep resident in memory if at all possible.
    SpillOk,      ///< Spilling to disk is acceptable.
};

/**
 * @brief Machine policy attached to a space by name.
 *
 * Deliberately a separate type from @ref IndexSpace, held in a separate table. Semantics travel
 * with a saved graph; policy does not.
 */
struct SpacePolicy {
    /// Distribution preference for axes over this space.
    DistributionHint dist{DistributionHint::None};

    /// Storage preference for data indexed by this space.
    StorageHint storage{StorageHint::None};

    /// @brief Compare two policies.
    /// @param[in] lhs Left operand.
    /// @param[in] rhs Right operand.
    /// @return True when both hints match.
    [[nodiscard]] friend constexpr bool operator==(SpacePolicy const &lhs, SpacePolicy const &rhs) noexcept = default;
};

/**
 * @brief Spaces, the relations declared between them, and the policy table keyed by their names.
 *
 * @par Declared versus derived
 * A declaration is a fact the caller asserts and the registry stores. A query answers from the
 * closure of those facts, and NOTHING is inferred at declaration time:
 *
 * - Scale order is stored as declared edges and queried through their transitive closure, so
 *   @c o < v and @c v < x answer @c o < x.
 * - Containment is stored as declared edges and queried through their transitive closure, extended
 *   with the reflexive case: a space is contained in itself.
 * - Disjointness is stored symmetrically as declared, and queries additionally derive it through
 *   containment on either side: if @c a is inside @c b and @c b is disjoint from @c c, then @c a is
 *   disjoint from @c c, and so is everything inside @c c.
 *
 * Containment does not imply scale order; declare it if wanted.
 *
 * @par Consistency
 * An inconsistent declaration throws @c std::invalid_argument, in either order: no space may lie
 * in two disjoint spaces, scale order may not cycle, and self-relations are rejected.
 *
 * @par Thread safety
 * One mutex guards everything; not a hot path. References from @ref space live as long as the registry.
 */
class APIARY_EXPOSE APIARY_MODULE("graph") APIARY_NOCOPY APIARY_NOMOVE SpaceRegistry {
  public:
    /// @brief Construct an empty registry.
    APIARY_EXPOSE SpaceRegistry() = default;

    /// The mutex makes a registry neither copyable nor movable. Pass it by reference.
    SpaceRegistry(SpaceRegistry const &)            = delete;
    SpaceRegistry &operator=(SpaceRegistry const &) = delete;

    /**
     * @brief Register a space, or recover the id of an identical one already registered.
     * @param[in] space The space to register. Its name must not be empty.
     * @return The id of the registered space.
     * @throws std::invalid_argument if the name is empty, or if a space of that name is already
     *         registered with different content. The message names every field the two
     *         declarations disagree on and both values, through @ref describe_space_conflict.
     *
     * Never overwrites. Callers meaning different spaces need separate registries
     * (@ref Graph::set_space_registry).
     */
    APIARY_EXPOSE SpaceId register_space(IndexSpace space) {
        std::scoped_lock const guard(_mutex);

        if (space.name.empty()) {
            throw std::invalid_argument("SpaceRegistry::register_space: a space name must not be empty");
        }

        auto const existing = _by_name.find(space.name);
        if (existing != _by_name.end()) {
            IndexSpace const &held = _spaces[existing->second];
            if (!(held == space)) {
                throw std::invalid_argument("SpaceRegistry::register_space: space '" + space.name +
                                            "' is already registered with different content: " + describe_space_conflict(held, space) +
                                            ". One registry holds one declaration per name, so declare it once, or give the second "
                                            "caller a registry of its own");
            }
            return SpaceId{existing->second};
        }

        auto const index = static_cast<std::uint32_t>(_spaces.size());
        _by_name.emplace(space.name, index);
        _spaces.push_back(std::move(space));
        grow_relations(_spaces.size());
        return SpaceId{index};
    }

    /**
     * @brief Look a space up by name.
     * @param[in] name The name to look for.
     * @return The id, or an empty optional when no space of that name is registered.
     */
    APIARY_EXPOSE [[nodiscard]] std::optional<SpaceId> find(std::string_view name) const {
        std::scoped_lock const guard(_mutex);
        auto const             it = _by_name.find(std::string(name));
        if (it == _by_name.end()) {
            return std::nullopt;
        }
        return SpaceId{it->second};
    }

    /**
     * @brief The space an id names.
     * @param[in] id The id to resolve. Must be valid and must come from this registry.
     * @return The registered space. The reference stays valid for the life of the registry.
     * @throws std::invalid_argument if the id is invalid or out of range.
     */
    APIARY_EXPOSE APIARY_RVP(reference_internal) [[nodiscard]] IndexSpace const &space(SpaceId id) const {
        std::scoped_lock const guard(_mutex);
        return _spaces[check(id, "space")];
    }

    /**
     * @brief The name an id resolves to, or the empty string when it names nothing.
     * @param[in] id The id to resolve.
     * @return The registered space's name, or "" for an invalid or out-of-range id.
     *
     * The tolerant sibling of @ref space, for partial annotations whose unnamed axes hold invalid ids.
     */
    [[nodiscard]] std::string name_of(SpaceId id) const {
        std::scoped_lock const guard(_mutex);
        if (!id.valid() || id.value() >= _spaces.size()) {
            return {};
        }
        return _spaces[id.value()].name;
    }

    /**
     * @brief Number of registered spaces.
     * @return The count.
     */
    APIARY_EXPOSE APIARY_GETTER("size") [[nodiscard]] std::size_t size() const {
        std::scoped_lock const guard(_mutex);
        return _spaces.size();
    }

    /**
     * @brief Every registered id, in registration order.
     * @return The ids.
     */
    APIARY_EXPOSE APIARY_GETTER("ids") [[nodiscard]] std::vector<SpaceId> ids() const {
        std::scoped_lock const guard(_mutex);
        std::vector<SpaceId>   out;
        out.reserve(_spaces.size());
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(_spaces.size()); ++i) {
            out.push_back(SpaceId{i});
        }
        return out;
    }

    /**
     * @brief Declare that the extent of @p smaller is below the extent of @p larger.
     * @param[in] smaller The space with the smaller scale.
     * @param[in] larger The space with the larger scale.
     * @throws std::invalid_argument if either id is invalid, if the two are the same space, or if
     *         the ordering would close a cycle with what is already declared.
     */
    APIARY_EXPOSE void declare_less(SpaceId smaller, SpaceId larger) {
        std::scoped_lock const guard(_mutex);
        std::size_t const      a = check(smaller, "declare_less");
        std::size_t const      b = check(larger, "declare_less");

        if (a == b) {
            throw std::invalid_argument("SpaceRegistry::declare_less: '" + _spaces[a].name + "' cannot have a smaller scale than itself");
        }
        if (reaches(_less, b, a)) {
            throw std::invalid_argument("SpaceRegistry::declare_less: '" + _spaces[a].name + "' < '" + _spaces[b].name +
                                        "' contradicts the declared ordering '" + _spaces[b].name + "' < '" + _spaces[a].name + "'");
        }
        close_edge(_less, a, b);
    }

    /**
     * @brief Declare that two spaces share no element.
     * @param[in] first One space.
     * @param[in] second The other space. The relation is symmetric.
     * @throws std::invalid_argument if either id is invalid, if the two are the same space, or if
     *         some space is already known to sit inside both of them (which includes one of them
     *         sitting inside the other).
     */
    APIARY_EXPOSE void declare_disjoint(SpaceId first, SpaceId second) {
        std::scoped_lock const guard(_mutex);
        std::size_t const      a = check(first, "declare_disjoint");
        std::size_t const      b = check(second, "declare_disjoint");

        if (a == b) {
            throw std::invalid_argument("SpaceRegistry::declare_disjoint: '" + _spaces[a].name + "' cannot be disjoint from itself");
        }

        Matrix trial = _disjoint;
        trial[a][b]  = 1;
        trial[b][a]  = 1;
        validate(_contained, trial, "declare_disjoint");
        _disjoint = std::move(trial);
    }

    /**
     * @brief Declare that every element of @p inner is an element of @p outer.
     * @param[in] inner The contained space.
     * @param[in] outer The containing space.
     * @throws std::invalid_argument if either id is invalid, if the two are the same space
     *         (self-containment is trivially true and asserting it signals a mistake), if the
     *         reverse containment is already declared, or if the containment would place some
     *         space inside two spaces declared disjoint.
     */
    APIARY_EXPOSE void declare_contained(SpaceId inner, SpaceId outer) {
        std::scoped_lock const guard(_mutex);
        std::size_t const      a = check(inner, "declare_contained");
        std::size_t const      b = check(outer, "declare_contained");

        if (a == b) {
            throw std::invalid_argument("SpaceRegistry::declare_contained: '" + _spaces[a].name +
                                        "' is trivially contained in itself; declaring it is not allowed");
        }
        if (reaches(_contained, b, a)) {
            throw std::invalid_argument("SpaceRegistry::declare_contained: '" + _spaces[a].name + "' within '" + _spaces[b].name +
                                        "' contradicts the declared containment '" + _spaces[b].name + "' within '" + _spaces[a].name +
                                        "'");
        }

        Matrix trial = _contained;
        close_edge(trial, a, b);
        validate(trial, _disjoint, "declare_contained");
        _contained = std::move(trial);
    }

    /**
     * @brief Declare @p whole the direct sum of @p parts, in order, each with its extent.
     *
     * ``declare_direct_sum("ri", {{"obs", nbf}, {"cabs", ncabs}})`` says an axis over ri holds
     * the obs elements first and the cabs elements after them, nbf + ncabs in all, so cabs sits
     * at offset nbf. A view of such an axis can then be asked for by part name
     * (``cg::view_subspaces``) instead of by a hand-written range. Each part is also declared
     * contained in @p whole and the parts disjoint from each other, so the relation queries
     * agree with the layout. A part may itself be a direct sum; its declared total must then
     * equal the extent given here, whichever is declared first.
     *
     * Declaring the same layout again is a no-op. The declaration is atomic: when it throws,
     * nothing it would have declared is kept.
     *
     * @param[in] whole The name of the space the parts make up.
     * @param[in] parts Each part's name and extent, in storage order. At least one.
     * @throws std::invalid_argument if a name is not registered, if @p parts is empty, names a
     *         space twice or names @p whole, if @p whole already has a different layout, if an
     *         extent disagrees with a nested sum's, or if the containments and disjointness the
     *         layout implies contradict what is already declared.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE void declare_direct_sum(std::string const &whole, std::vector<std::pair<std::string, std::size_t>> const &parts) {
        std::vector<std::pair<SpaceId, std::size_t>> ids;
        ids.reserve(parts.size());
        auto const id_of = [this](std::string const &name) {
            auto const found = find(name);
            if (!found.has_value()) {
                throw std::invalid_argument("SpaceRegistry::declare_direct_sum: no space named '" + name + "' is registered");
            }
            return *found;
        };
        for (auto const &[name, extent] : parts) {
            ids.emplace_back(id_of(name), extent);
        }
        declare_direct_sum(id_of(whole), ids);
    }

    /// @brief The same declaration, naming the spaces by id.
    /// @param[in] whole The space the parts make up.
    /// @param[in] parts Each part and its extent, in storage order.
    void declare_direct_sum(SpaceId whole, std::vector<std::pair<SpaceId, std::size_t>> const &parts) {
        std::scoped_lock const guard(_mutex);
        char const            *what = "declare_direct_sum";
        std::size_t const      w    = check(whole, what);
        if (parts.empty()) {
            throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[w].name + "' needs at least one part");
        }

        std::vector<DirectSumPart> layout;
        std::size_t                offset = 0;
        for (auto const &[part, extent] : parts) {
            std::size_t const p = check(part, what);
            if (p == w) {
                throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[w].name + "' cannot be a part of itself");
            }
            if (std::ranges::any_of(layout, [&](DirectSumPart const &seen) { return seen.space == part; })) {
                throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[p].name + "' appears twice in '" +
                                            _spaces[w].name + "'");
            }
            if (auto const nested = total_of(p); nested.has_value() && *nested != extent) {
                throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[p].name + "' is given extent " +
                                            std::to_string(extent) + " but is itself the direct sum of " + std::to_string(*nested));
            }
            layout.push_back(DirectSumPart{.space = part, .offset = offset, .extent = extent});
            offset += extent;
        }

        if (auto const held = _sums.find(whole.value()); held != _sums.end()) {
            if (held->second == layout) {
                return;
            }
            throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[w].name +
                                        "' already has a different direct-sum layout");
        }
        // Where the whole is itself a part of a declared sum, the total must be the extent it was given there.
        for (auto const &[outer, outer_parts] : _sums) {
            for (DirectSumPart const &part : outer_parts) {
                if (part.space == whole && part.extent != offset) {
                    throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[w].name + "' totals " +
                                                std::to_string(offset) + " but is a part of '" + _spaces[outer].name + "' with extent " +
                                                std::to_string(part.extent));
                }
            }
        }

        Matrix contained = _contained;
        Matrix disjoint  = _disjoint;
        for (DirectSumPart const &part : layout) {
            auto const p = static_cast<std::size_t>(part.space.value());
            if (reaches(contained, w, p)) {
                throw std::invalid_argument("SpaceRegistry::declare_direct_sum: '" + _spaces[p].name + "' within '" + _spaces[w].name +
                                            "' contradicts the declared containment '" + _spaces[w].name + "' within '" + _spaces[p].name +
                                            "'");
            }
            close_edge(contained, p, w);
        }
        for (std::size_t i = 0; i < layout.size(); ++i) {
            for (std::size_t j = i + 1; j < layout.size(); ++j) {
                auto const a   = static_cast<std::size_t>(layout[i].space.value());
                auto const b   = static_cast<std::size_t>(layout[j].space.value());
                disjoint[a][b] = 1;
                disjoint[b][a] = 1;
            }
        }
        validate(contained, disjoint, what);
        _contained = std::move(contained);
        _disjoint  = std::move(disjoint);
        _sums.emplace(whole.value(), std::move(layout));
    }

    /**
     * @brief The total extent of @p whole, when it is a declared direct sum.
     * @param[in] whole The space to ask about.
     * @return The sum of its parts' extents, or nothing when no layout is declared for it.
     * @throws std::invalid_argument if the id is invalid.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::optional<std::size_t> direct_sum_extent(SpaceId whole) const {
        std::scoped_lock const guard(_mutex);
        return total_of(check(whole, "direct_sum_extent"));
    }

    /**
     * @brief The parts of @p whole, in storage order, when it is a declared direct sum.
     * @param[in] whole The space to ask about.
     * @return Its parts, empty when no layout is declared for it.
     * @throws std::invalid_argument if the id is invalid.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::vector<SpaceId> direct_sum_parts(SpaceId whole) const {
        std::scoped_lock const guard(_mutex);
        (void)check(whole, "direct_sum_parts");
        std::vector<SpaceId> out;
        if (auto const held = _sums.find(whole.value()); held != _sums.end()) {
            for (DirectSumPart const &part : held->second) {
                out.push_back(part.space);
            }
        }
        return out;
    }

    /**
     * @brief Where @p part sits along an axis over @p whole: its offset and its extent.
     *
     * Follows nested sums, so a part of a part is found at the sum of the two offsets.
     *
     * @param[in] whole The space the axis ranges over.
     * @param[in] part The space whose block is wanted.
     * @return ``(offset, extent)``, or nothing when @p part is not inside @p whole's declared layout.
     * @throws std::invalid_argument if either id is invalid.
     * @versionadded{2.0.0}
     */
    APIARY_EXPOSE [[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>> subspace_range(SpaceId whole, SpaceId part) const {
        std::scoped_lock const guard(_mutex);
        (void)check(whole, "subspace_range");
        (void)check(part, "subspace_range");
        return range_of(whole, part);
    }

    /**
     * @brief Whether @p smaller has a smaller scale than @p larger.
     * @param[in] smaller The candidate smaller space.
     * @param[in] larger The candidate larger space.
     * @return Yes when the closure of the declared orderings puts @p smaller below @p larger, No
     *         when it puts @p larger below @p smaller or the two are the same space, Unknown when
     *         no declared ordering relates them.
     * @throws std::invalid_argument if either id is invalid.
     */
    APIARY_EXPOSE [[nodiscard]] Tristate is_less(SpaceId smaller, SpaceId larger) const {
        std::scoped_lock const guard(_mutex);
        std::size_t const      a = check(smaller, "is_less");
        std::size_t const      b = check(larger, "is_less");

        if (a == b) {
            return Tristate::No;
        }
        if (_less[a][b] != 0) {
            return Tristate::Yes;
        }
        if (_less[b][a] != 0) {
            return Tristate::No;
        }
        return Tristate::Unknown;
    }

    /**
     * @brief Whether two spaces share no element.
     * @param[in] first One space.
     * @param[in] second The other space.
     * @return Yes when disjointness was declared for the pair or follows from containment on either
     *         side, No when the two are the same space or one is known to contain the other,
     *         Unknown otherwise.
     * @throws std::invalid_argument if either id is invalid.
     */
    APIARY_EXPOSE [[nodiscard]] Tristate is_disjoint(SpaceId first, SpaceId second) const {
        std::scoped_lock const guard(_mutex);
        std::size_t const      a = check(first, "is_disjoint");
        std::size_t const      b = check(second, "is_disjoint");

        if (a == b) {
            return Tristate::No;
        }
        if (derived_disjoint(a, b)) {
            return Tristate::Yes;
        }
        if (_contained[a][b] != 0 || _contained[b][a] != 0) {
            return Tristate::No;
        }
        return Tristate::Unknown;
    }

    /**
     * @brief Whether every element of @p inner is an element of @p outer.
     * @param[in] inner The candidate contained space.
     * @param[in] outer The candidate containing space.
     * @return Yes when the two are the same space or the closure of the declared containments
     *         relates them, No when @p outer is instead contained in @p inner or the two are known
     *         disjoint, Unknown otherwise.
     * @throws std::invalid_argument if either id is invalid.
     */
    APIARY_EXPOSE [[nodiscard]] Tristate is_contained(SpaceId inner, SpaceId outer) const {
        std::scoped_lock const guard(_mutex);
        std::size_t const      a = check(inner, "is_contained");
        std::size_t const      b = check(outer, "is_contained");

        if (a == b) {
            return Tristate::Yes;
        }
        if (_contained[a][b] != 0) {
            return Tristate::Yes;
        }
        if (_contained[b][a] != 0 || derived_disjoint(a, b)) {
            return Tristate::No;
        }
        return Tristate::Unknown;
    }

    /**
     * @brief Attach machine policy to a space name.
     * @param[in] name The space name. It need not be registered: policy is configuration and may be
     *            set before the graph that names the space is built.
     * @param[in] policy The policy to store, replacing any previous entry.
     * @throws std::invalid_argument if the name is empty.
     */
    void set_policy(std::string_view name, SpacePolicy policy) {
        std::scoped_lock const guard(_mutex);
        if (name.empty()) {
            throw std::invalid_argument("SpaceRegistry::set_policy: a space name must not be empty");
        }
        _policies[std::string(name)] = policy;
    }

    /**
     * @brief The policy attached to a space name.
     * @param[in] name The space name.
     * @return The stored policy, or a default-constructed one (both hints undecided) when none was
     *         set.
     */
    [[nodiscard]] SpacePolicy policy(std::string_view name) const {
        std::scoped_lock const guard(_mutex);
        auto const             it = _policies.find(std::string(name));
        if (it == _policies.end()) {
            return SpacePolicy{};
        }
        return it->second;
    }

  private:
    /// Square boolean relation matrix, one row and column per registered space.
    using Matrix = std::vector<std::vector<std::uint8_t>>;

    /// One part of a declared direct sum: which space, where it starts, how long it is.
    struct DirectSumPart {
        SpaceId     space;
        std::size_t offset{0};
        std::size_t extent{0};

        bool operator==(DirectSumPart const &) const = default;
    };

    /// The total of @p whole's declared layout, or nothing. Caller holds the mutex.
    [[nodiscard]] std::optional<std::size_t> total_of(std::size_t whole) const {
        auto const held = _sums.find(static_cast<std::uint32_t>(whole));
        if (held == _sums.end()) {
            return std::nullopt;
        }
        return held->second.back().offset + held->second.back().extent;
    }

    /// @p part's block inside @p whole, through nested sums. Caller holds the mutex.
    [[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>> range_of(SpaceId whole, SpaceId part) const {
        auto const held = _sums.find(whole.value());
        if (held == _sums.end()) {
            return std::nullopt;
        }
        for (DirectSumPart const &entry : held->second) {
            if (entry.space == part) {
                return std::pair{entry.offset, entry.extent};
            }
            if (auto const inner = range_of(entry.space, part); inner.has_value()) {
                return std::pair{entry.offset + inner->first, inner->second};
            }
        }
        return std::nullopt;
    }

    /**
     * @brief Validate an id and turn it into a storage index.
     * @param[in] id The id to check.
     * @param[in] what Name of the calling operation, for the message.
     * @return The storage index.
     * @throws std::invalid_argument if the id is invalid or out of range.
     */
    [[nodiscard]] std::size_t check(SpaceId id, char const *what) const {
        if (!id.valid() || id.value() >= _spaces.size()) {
            throw std::invalid_argument(std::string("SpaceRegistry::") + what + ": the space id is not valid for this registry");
        }
        return static_cast<std::size_t>(id.value());
    }

    /// @brief Resize every relation matrix to hold @p n spaces.
    /// @param[in] n The new number of spaces.
    void grow_relations(std::size_t n) {
        auto grow = [n](Matrix &m) {
            m.resize(n);
            for (auto &row : m) {
                row.resize(n, 0);
            }
        };
        grow(_less);
        grow(_contained);
        grow(_disjoint);
    }

    /**
     * @brief Reflexive-transitive reachability in a closed relation matrix.
     * @param[in] m The closure matrix.
     * @param[in] from Source index.
     * @param[in] to Target index.
     * @return True when @p from equals @p to or the closure holds between them.
     */
    [[nodiscard]] static bool reaches(Matrix const &m, std::size_t from, std::size_t to) noexcept { return from == to || m[from][to] != 0; }

    /**
     * @brief Add one edge to a closure matrix and re-close it.
     * @param[in,out] m The closure matrix.
     * @param[in] a Source index.
     * @param[in] b Target index.
     *
     * The caller must already have rejected the case where @p b reaches @p a, so the diagonal stays
     * clear and the stored relation stays strict.
     */
    static void close_edge(Matrix &m, std::size_t a, std::size_t b) {
        std::size_t const n = m.size();
        for (std::size_t i = 0; i < n; ++i) {
            if (!reaches(m, i, a)) {
                continue;
            }
            for (std::size_t j = 0; j < n; ++j) {
                if (reaches(m, b, j)) {
                    m[i][j] = 1;
                }
            }
        }
    }

    /**
     * @brief Whether disjointness follows from the declared pairs plus containment on either side.
     * @param[in] a One index.
     * @param[in] b The other index.
     * @return True when some space containing @p a is declared disjoint from some space containing
     *         @p b, where "containing" includes the space itself.
     *
     * Caller holds the mutex.
     */
    [[nodiscard]] bool derived_disjoint(std::size_t a, std::size_t b) const {
        std::size_t const n = _spaces.size();
        for (std::size_t x = 0; x < n; ++x) {
            if (!reaches(_contained, a, x)) {
                continue;
            }
            for (std::size_t y = 0; y < n; ++y) {
                if (_disjoint[x][y] != 0 && reaches(_contained, b, y)) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * @brief Reject a candidate pair of relation tables that would contradict itself.
     * @param[in] contained Candidate containment closure.
     * @param[in] disjoint Candidate declared-disjointness table.
     * @param[in] what Name of the calling operation, for the message.
     * @throws std::invalid_argument when some space is contained in both members of a disjoint
     *         pair, which is the single invariant tying the two relations together.
     */
    void validate(Matrix const &contained, Matrix const &disjoint, char const *what) const {
        std::size_t const n = _spaces.size();
        for (std::size_t x = 0; x < n; ++x) {
            for (std::size_t y = x + 1; y < n; ++y) {
                if (disjoint[x][y] == 0) {
                    continue;
                }
                for (std::size_t z = 0; z < n; ++z) {
                    if (reaches(contained, z, x) && reaches(contained, z, y)) {
                        throw std::invalid_argument(std::string("SpaceRegistry::") + what + ": '" + _spaces[z].name +
                                                    "' would sit inside both '" + _spaces[x].name + "' and '" + _spaces[y].name +
                                                    "', which are disjoint");
                    }
                }
            }
        }
    }

    mutable std::mutex                             _mutex;
    std::deque<IndexSpace>                         _spaces;
    std::unordered_map<std::string, std::uint32_t> _by_name;
    std::unordered_map<std::string, SpacePolicy>   _policies;

    /// Transitive closure of the declared scale orderings. @c _less[i][j] means scale(i) < scale(j).
    Matrix _less;

    /// Transitive closure of the declared containments. @c _contained[i][j] means i is strictly inside j.
    Matrix _contained;

    /// Declared disjointness, symmetric. Derived disjointness is computed by @ref derived_disjoint.
    Matrix _disjoint;

    /// Declared direct-sum layouts, keyed by the whole's id.
    std::unordered_map<std::uint32_t, std::vector<DirectSumPart>> _sums;
};

EINSUMS_NAMESPACE_END(compute_graph)

namespace std {

/// @brief Hash support so a @ref einsums::compute_graph::SpaceId can key an unordered container.
template <>
struct hash<::einsums::compute_graph::SpaceId> {
    /// @brief Hash a space id.
    /// @param[in] id The id to hash.
    /// @return The hash of its underlying index.
    [[nodiscard]] std::size_t operator()(::einsums::compute_graph::SpaceId id) const noexcept {
        return std::hash<std::uint32_t>{}(id.value());
    }
};

} // namespace std
