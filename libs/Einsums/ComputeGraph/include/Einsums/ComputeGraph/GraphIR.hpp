//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/**
 * @file GraphIR.hpp
 * @brief Save a graph's structure to a file, and read it back as a runnable graph.
 *
 * @par What this is, and what `to_json` is not
 * ``Graph::to_json`` writes ids, kinds, labels, edges and timings for the
 * profile viewer, and nothing reads it back. This is the round-trip IR of the
 * an exact, versioned, by-name encoding of everything a
 * graph needs to be rebuilt and executed in another process, and the interchange
 * format an offline optimizer transforms.
 *
 * Both stay. The debug view is allowed to be lossy; this one is not allowed to
 * be, which is why it refuses a graph it cannot write instead of writing a
 * partial one.
 *
 * @par The schema: ``einsums_graph_ir``, semver, currently 1.24.0
 * One JSON object with a FIXED top-level key order, so a tool can validate the
 * interface before it parses a single node:
 *
 * @code{.json}
 * {
 *   "einsums_graph_ir": "1.24.0",
 *   "provenance":       { ... },
 *   "name":             "ccsd_doubles",
 *   "manifest":         [ ... ],
 *   "spaces":           { "names": [ ... ], "symbol_ties": [ ... ] },
 *   "approximations":   [ ... ],
 *   "params":           [ ... ],
 *   "gate_flags":       [ ... ],
 *   "tensors":          [ ... ],
 *   "slot_redirects":   [ ... ],
 *   "nodes":            [ ... ]
 * }
 * @endcode
 *
 * Every section is written even when empty, so the layout is fixed rather than
 * merely conventional and a diff of two files lines up section for section.
 *
 * ``approximations`` arrived at 1.1.0 and is the one section a READER treats as
 * optional, because the golden corpus is written by older builds and a file
 * without it describes a graph nothing approximated. Its ``origin`` key arrived
 * at 1.2.0 and is optional within it for the same reason, defaulting to
 * ``asserted``: a number whose provenance nobody recorded is not evidence. It is written
 * unconditionally, empty list included, so the layout rule above still holds
 * for everything this build produces.
 *
 * An @ref OpKind::ElementTransform node's ``param`` key arrived at 1.3.0, is
 * optional, and is written only where the capture site chose a number. Its
 * default is not a constant in this file: an absent key means the default the
 * NAMED op's registration documents, so an older file keeps computing what it
 * computed and a reader has one place to look up what it will run at.
 *
 * An approximation record's ``measurement`` key arrived at 1.5.0 and is optional
 * within the section for the same reason ``origin`` is: a file written before it
 * named no parameter, which is exactly what an empty string says. It carries the
 * parameter key whose value after a replay is the rewrite's measured error, which
 * is what lets a record state a number a bind found without a record having to be
 * rewritten per bind; for a fit re-fitted inside a loop body it is the last
 * iteration's fit that stands in it when the solver stops.
 *
 * An EMPTY STRING in a tensor's ``spaces`` array arrived at 1.6.0 and means that axis is
 * unannotated. Before it the array was all axes or none, which is still what a complete
 * annotation writes and what every earlier file holds, so a reader needs no default: the value
 * simply did not occur. It occurs now because a tensor may mix axes over an index space with
 * axes nobody has named, which ``Graph::annotate_space_axis`` has always been able to build and
 * which this format could not hold; a factorization emitting an intermediate over a fitted
 * auxiliary space and an unannotated basis is the case that reached it.
 *
 * An @ref OpKind::Einsum or @ref OpKind::Permute node's ``operators`` key arrived
 * at 1.7.0. It holds the node's permutation (antisymmetrizer) operators as an
 * array of operators, each an array of groups, each an array of index letters,
 * so ``P(i/jk)`` is ``[[["i"], ["j", "k"]]]``. It is OPTIONAL and written only
 * where the node has one, which is what keeps every graph without an operator
 * writing exactly the bytes 1.6.0 wrote.
 *
 * Absent means the empty list, and unlike ElementTransform's ``param`` that is
 * not a default standing in for an unrecorded choice: no file before 1.7.0 could
 * express an operator, so an absent key states positively that the node names
 * none. The GROUPS are stored rather than the expanded terms, matching
 * @ref EinsumDescriptor::operators, because the partition is the thing a pass
 * reasons about and the expansion is derivable from it. A reader that finds a
 * malformed operator reports it and drops that operator rather than keeping a
 * partial one: a contraction missing one of its terms is a converged, wrong
 * answer, which is the failure this format should never help produce.
 *
 * @ref OpKind::LaplaceQuadrature arrived at 1.4.0. All three of its keys are
 * REQUIRED rather than defaulted, which is the same reasoning
 * @ref OpKind::Syev's job flag was read under: no file predates the kind, so an
 * absent key is a malformed document rather than an older one, and a guessed
 * tolerance, point count or axis sign is a different approximation wearing the
 * same graph. A new KIND is additive in the sense the compatibility policy
 * means, since an older reader refuses the whole file by version rather than
 * mistaking the node for something else.
 *
 * @ref OpKind::Custom nodes arrived at 1.8.0, for a descriptor declared outside
 * this library and registered with @ref register_descriptor. The descriptor is
 * written as its @c descriptor_name under ``name`` and the codec's fields under
 * ``value``; a reader without that codec registered refuses the node naming the
 * descriptor, rather than loading a node it cannot rebuild. As with a new kind,
 * an older reader refuses the whole file by version.
 *
 * A rank-0 record says what it holds since 1.9.0: ``"rank0": "tensor"`` for a
 * rank-0 tensor object and ``"scalar"`` for the bare element a returning-form op
 * such as a dot writes through a pointer. Rank alone cannot tell the two apart, and
 * a loader that rebuilt a tensor object as a bare element could neither run an
 * einsum into it nor accept one at bind. An absent key reads as a bare element,
 * which is what every earlier reader built.
 *
 * Since 1.10.0 a node's inputs follow the destination rule of DestinationRead.hpp: its
 * operands, then its destination exactly when a nonzero destination prefactor makes it read
 * it. Earlier files listed the destination by the habit of the call that captured the node,
 * so a reader rebuilds their input lists from the prefactors, and a 1.10.0 file whose lists
 * break the rule is refused.
 *
 * Since 1.11.0 a tensor record may carry a ``backing``: the ``kind`` and ``location`` of the
 * storage a backed tensor is read from (@ref Graph::annotate_backing). The reader is not saved.
 * Loading rebuilds it through the kind's registered @ref BackingKind and re-checks the storage's
 * extents and element type against the record, so a reader without that kind registered, or
 * whose storage is missing or has changed shape, refuses the file naming the tensor. An absent
 * key reads as unbacked, which is what every earlier tensor was.
 *
 * Since 1.12.0 a backing may carry ``"access": "write"``: the graph produces the tensor and
 * stores it (@ref TensorBacking::write). Loading reopens such a backing unprepared and annotating
 * the loaded tensor prepares it again, which reuses storage of the same shape. An absent key
 * reads as a read backing, which is what every earlier backing was.
 *
 * Since 1.13.0 a manifest entry carries ``init`` and ``alloc`` as a tensor record does: how a
 * graph-owned slot is filled once allocated, and whether it has storage yet. A result declared
 * at zero is then zeroed at every replay of the loaded graph, where it was allocated at load and
 * zeroed once. Absent keys read as allocated and uninitialized, which is what every earlier
 * entry was loaded as.
 *
 * Since 1.14.0 a file may hold an @ref OpKind::Alloc node, which capture records where a graph
 * creates its own tensor (@c create_tensor, @c create_zero_tensor). Its descriptor is written
 * empty: the tensor it brings into use is the node's one output, and that tensor's record already
 * says its name and size, so the reader rebuilds the descriptor from it. No earlier file could
 * hold one, so nothing defaults.
 *
 * Since 1.15.0 a file may hold the dense @ref OpKind::Heev, @ref OpKind::Gesv,
 * @ref OpKind::Invert, @ref OpKind::Gemv, @ref OpKind::Ger, @ref OpKind::Norm and
 * @ref OpKind::SymmGemm nodes. A Heev descriptor carries ``compute_eigenvectors`` as Syev's does; a
 * Gemv's carries ``alpha``, ``beta`` and ``trans`` as a Gemm's does; a Ger's carries ``alpha`` and
 * ``conjugated``, which tells ``gerc`` from ``ger``; a Norm's carries ``norm_type``, the
 * one-character LAPACK norm code; a SymmGemm's carries ``trans_a`` and ``trans_b`` (``n`` or
 * ``t``) and ``conjugate``, which tells the Hermitian congruence from the bilinear one. A SymmGemm
 * node carries no symmetry declaration for B, so a loaded one never runs as ``symm`` or ``hemm``.
 * @ref OpKind::Getrf and @ref OpKind::Getrs descriptors are written empty. Their LU pivot operand
 * is a record in the ``tensors`` section with ``"kind": "lu_pivots"`` and only its ``id``, its
 * ``name`` and, in a fragment, its ``outer`` reference: it is not a tensor, has no element type a
 * file could name, and holds no data a file carries. The loader allocates it and sizes it from the
 * matrix its getrf factors, and a graph whose pivots no getrf in it writes is refused at save,
 * because the interchanges of a factorization made outside the graph are not in the file. A record
 * without a ``kind`` is a tensor, which is every record any earlier file holds.
 *
 * Since 1.20.0 a file may hold @ref OpKind::ElementwiseMaxMin and @ref OpKind::ReduceAxes
 * nodes. Both descriptors carry ``op``, ``"max"`` or ``"min"``; a ReduceAxes descriptor also
 * carries ``kept``, the strictly ascending axes of its input that its output keeps. Both kinds
 * are real-only, so a node of either with a complex dtype is refused. No earlier file could
 * hold them, so nothing defaults. Versions 1.16.0 through 1.19.0 are skipped on purpose: a
 * development line that has not merged already uses them, and a version number must never
 * describe two formats.
 *
 * Since 1.21.0 a file may hold @ref OpKind::Compare and @ref OpKind::Select nodes. A Compare
 * descriptor carries ``op``, one of the six @ref CmpOp spellings a predicate uses, and, for the
 * comparison against a number, ``scalar``, written as a number or as one of the ``nan``,
 * ``inf`` and ``-inf`` tags; with ``scalar`` the node lists one input, without it two. A Select
 * descriptor is written empty: its inputs are the mask, A and B, in that order. Both kinds are
 * real-only, so a node of either with a complex dtype is refused.
 *
 * Since 1.22.0 a file may hold @ref OpKind::Scan nodes. The descriptor carries ``op`` (``sum``,
 * ``prod``, ``max`` or ``min``), ``axis``, and the ``exclusive`` and ``reverse`` flags, all
 * required. A ``max`` or ``min`` scan with a complex dtype is refused, as is an axis the node's
 * rank does not have.
 *
 * Since 1.24.0 a file may hold @ref OpKind::UnaryEinsum nodes, a one-operand einsum. The
 * descriptor carries ``c_prefactor``, ``a_prefactor``, ``c_indices``, ``a_indices`` (a letter
 * may repeat there) and ``conj_a``, all required. An output index the operand does not carry, an
 * output index named twice, or an output index count other than the node's rank is refused; a
 * scalar output (no output indices) may sit on a rank-1 node, as a two-operand einsum's may.
 * Version 1.23.0 is skipped on purpose, for the reason 1.16.0 through 1.19.0 were.
 * Gesv and Invert descriptors are written empty, since a solve and an inversion are fully
 * described by their kind, dtype and operands. A Norm node's ``dtype`` is its destination's, so
 * the norm of a complex operand records the REAL type, and the operand's own record says what it
 * holds. Every key is REQUIRED: no earlier file could hold one of these kinds, so an absent key
 * is a malformed document rather than an older one. The tiled heev and the tiled and block norms
 * record no descriptor and are refused at save, as the tiled syev is.
 *
 * @par The hash domain
 * @ref Graph::content_hash digests the canonical bytes of that object with
 * ``provenance`` REMOVED and nothing else changed. Provenance is therefore
 * outside the hash by construction: a field can only enter the hash domain by
 * being placed in a structure section. Two captures of the same program under
 * different builds, in different working directories, after different pass
 * pipelines, hash equal; a changed prefactor, a reordered node or a renamed slot
 * does not.
 *
 * @par Provenance is data, never instructions
 * The block records the library version, the ABI @c config_fingerprint, and the
 * names of the structural passes the caller says produced this form. A loader
 * READS it and acts on none of it: it does not re-run a named pass, does not
 * refuse a foreign fingerprint, and does not trust a version string over the
 * schema version. Deferred: nothing in the pass manager records which passes ran
 * on a given graph, so the pass list is supplied by the caller
 * (@ref SaveOptions::structural_passes) rather than recovered.
 *
 * @par Everything by NAME
 * Op kinds, dtypes, directions, ownership scopes, comparison operators,
 * parameter source types, element-op kernels, index spaces and dim symbols are
 * all written as strings. @ref OpKind is a @c std::uint8_t enum whose members
 * are added in the middle by whoever adds an operation, so a numeric value in a
 * file silently means a different operation the next time someone inserts one.
 * Anything a loading process cannot resolve fails AT LOAD with the name in the
 * message, and for a registry-backed name (an element op, an index space) the
 * message lists what is registered.
 *
 * @par The renumbering, and why files are byte-identical
 * Ids in a file are dense and positional, never the graph's own: a @c TensorId
 * is minted in registration order, so the same program captured twice can carry
 * different ones. On save both id spaces are renumbered from 0, deterministically:
 *
 * - **Nodes** take their program order, which is the order @ref Graph::nodes
 *   holds them in.
 * - **Tensors** take FIRST-MENTION order in one fixed walk: every manifest entry
 *   in manifest order (by name, then by the graph's id), then, for each node in
 *   program order, its inputs in order, its outputs in order, and finally the
 *   operands its descriptor names (a GEMM hint's three). A tensor no walk
 *   reaches is not written, because nothing could refer to it.
 *
 * Two captures of one program therefore produce byte-identical files, which is
 * asserted rather than assumed.
 *
 * @par Fragments: one encoding for a graph, a subgraph and a region
 * A ``Loop`` body and each ``Conditional`` branch is a separate @ref Graph with
 * its own tensor table, so it is written as a FRAGMENT: an object holding a
 * name, a local tensor list and a local node list, with its own ids renumbered
 * from 0 by the same rule. A fragment tensor that denotes a buffer the enclosing
 * frame already names carries ``"outer"`` with that frame's id for it, which is
 * the boundary reference: without it a loaded body would allocate its own copy
 * of the parent's buffer and write to the wrong storage. Boundary identity is
 * resolved at SAVE time by tensor-object address, which a live captured graph
 * has and a file does not - which is exactly why it has to be recorded.
 *
 * Fragments nest, so a loop inside a conditional inside a loop is three levels of
 * the same shape. A region dump reuses this shape rather than inventing a second
 * one: a region is a node list plus the tensors it touches plus references to
 * what crosses its boundary, which is what a fragment already is.
 *
 * @par What is saved, and what is deliberately not
 * Structure only. Saved: nodes,
 * descriptors, dataflow edges, slot redirects, the manifest, index-space and
 * symbolic-extent annotations, parameters, named gate-flag arrays, and the
 * schema version. NOT saved, at all: @ref Node::thread_width,
 * @ref Node::admission_priority, @ref Node::stream_id, @ref Node::eligible, per-node timings,
 * @ref Node::estimated_flops and @ref Node::estimated_bytes, and the planned
 * thread count. Those are tuning artifacts of one machine and one BLAS vendor,
 * and reusing one across machines is not a performance risk to weigh against
 * convenience - it is a correctness bug waiting for a different conda
 * environment.
 *
 * The slot redirects (``Graph::slot_redirects``) ARE saved, and the reason is worth stating because it looks
 * like a derived cache. CSE merges a duplicate by redirecting the loser's SLOT
 * and deliberately leaving the node dataflow alone, so the redirect is the only
 * record that a node naming the loser must read the winner's buffer. Dropping it
 * would leave a loaded graph reading a buffer nothing writes.
 *
 * @par What refuses, and when
 * At SAVE: a graph a structural-resource or tuning pass has changed
 * (@ref Graph::machine_dependent_passes, named in the error), unless
 * @ref SaveOptions::allow_machine_dependent says otherwise, because those phases
 * decide for one machine and one budget and a file holds the algebraic form;
 * any node @ref Graph::serializability_report names (the error carries
 * the whole report); a @ref BoundExpr or @ref PredExpr callback arm, naming the
 * node and the field; an anonymous @ref OpKind::ElementTransform kernel; and a
 * @ref PredExpr::FlagTest whose array has no name, pointing at
 * @ref Graph::name_gate_flags. At LOAD: an unknown schema version, an
 * unresolvable name of any kind, a structural inconsistency (an id no tensor
 * defines, a manifest direction that disagrees with what the nodes actually do),
 * and ANY unconsumed key.
 *
 * @par What a loaded graph still needs
 * ``load_graph`` gives back structure plus placeholder storage, with the manifest
 * intact so @ref Graph::bind works by name. The RESOURCE and TUNING phases are
 * the caller's next step and are deliberately not run here:
 *
 * @code
 * auto graph = cg::load_graph("ccsd_doubles.eig.json").value();
 * graph.bind("t2", T2, "fock", F);
 * graph.apply(cg::PassManager::resource_pass_manager());
 * graph.apply(cg::PassManager::tuning_pass_manager());
 * graph.execute();
 * @endcode
 *
 * Auto-applying them would be wrong twice over: the caller may want to bind
 * first (and an extent change invalidates a batching decision), and a loader
 * that silently rewrote the node set would make the loaded graph something other
 * than what the file says.
 *
 * @see Graph::serializability_report for what a graph must satisfy to be saved
 * @see Einsums/Json/Json.hpp for the strict document model
 */

#include <Einsums/Config.hpp>

#include <Einsums/CXX23/Expected.hpp>
#include <Einsums/ComputeGraph/Error.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/Python/Annotations.hpp>

#include <string>
#include <string_view>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/**
 * @brief The schema version this build writes.
 *
 * Semver, and the compatibility policy is: a newer build loads an
 * older IR, the reverse is refused with both versions named. A descriptor field
 * may be ADDED (an absent field takes its documented default) but never
 * repurposed; a semantic change is a new field name and a minor bump.
 * @versionadded{2.0.0}
 */
inline constexpr std::string_view graph_ir_schema_version = "1.24.0";

/// @brief Knobs for @ref save_graph.
/// @versionadded{2.0.0}
struct SaveOptions {
    /// Lay the file out for diffing (one node per line) rather than canonically.
    /// The content is identical either way; only the whitespace differs, and a
    /// pretty file reads back to the same canonical bytes and the same hash.
    bool pretty{true};

    /// Names of the structural-algebraic passes that produced this form, for the
    /// provenance block. Supplied by the caller because nothing records what ran
    /// on a graph; see the file note on provenance.
    std::vector<std::string> structural_passes;

    /// Write a graph a structural-resource or tuning pass has changed
    /// (@ref Graph::machine_dependent_passes), which a save otherwise refuses. The file then
    /// holds one machine's and one budget's decisions as if they were the program, and a
    /// loader on another machine runs them as written.
    bool allow_machine_dependent{false};
};

/**
 * @brief Write @p graph to @p path as ``einsums_graph_ir``.
 *
 * @param[in] graph   The graph to write. Must be fully reconstructible; see
 *                    @ref Graph::serializability_report.
 * @param[in] path    Destination file.
 * @param[in] options Layout and provenance; see @ref SaveOptions.
 * @return Nothing on success, or the reason it refused.
 *
 * Refuses rather than writing something partial. A graph with blockers comes
 * back as a @ref GraphError::Kind::Validation error whose message is the whole
 * serializability report, node by node, so the answer to "why can this not be
 * saved" is in the failure itself.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<void, GraphError> save_graph(Graph const &graph, std::string const &path,
                                                                   SaveOptions const &options = {});

/**
 * @brief Render @p graph as ``einsums_graph_ir`` text.
 * @param[in] graph   The graph to write.
 * @param[in] options Layout and provenance.
 * @return The document, or the reason it refused.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<std::string, GraphError> save_graph_string(Graph const &graph, SaveOptions const &options = {});

/**
 * @brief Read an ``einsums_graph_ir`` file back as a runnable graph.
 *
 * @param[in] path The file to read.
 * @return The graph, or the first reason it could not be built.
 *
 * The graph comes back with every node's executor rebuilt through
 * @ref build_executor, its alias relation derived structurally
 * (@ref Graph::link_alias_structural, reached through
 * @ref Graph::link_alias_storage since a loaded graph has no addresses), and its
 * manifest intact, so @ref Graph::bind works by name immediately. Placeholder
 * storage is allocated for every slot so an unbound graph still executes rather
 * than dereferencing nothing.
 *
 * The resource and tuning pass phases are NOT run; see the file note.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<Graph, GraphError> load_graph(std::string const &path);

/**
 * @brief Read @p path back, resolving its index spaces against @p registry.
 * @param[in] path The file to read.
 * @param[in] registry The registry the file's space NAMES are looked up in. Must outlive the graph.
 * @return The graph, or the failure.
 *
 * A saved graph carries space NAMES rather than ids, because a @ref SpaceId is meaningless
 * outside the registry that issued it. Resolving them needs a registry, and the no-registry
 * overload uses the process-global one, which is right for a program with one set of spaces and
 * wrong for a caller who keeps their own: such a caller got "index space 'occ' is not registered
 * in this process" with an empty list of what IS registered, having registered everything.
 *
 * The loaded graph is also told to USE @p registry, so its annotations, a later save, and any
 * pass that reads a space all agree with the ids it was built from.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<Graph, GraphError> load_graph(std::string const &path, SpaceRegistry &registry);

/**
 * @brief Read ``einsums_graph_ir`` text back as a runnable graph.
 * @param[in] text The document.
 * @return The graph, or the first reason it could not be built.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<Graph, GraphError> load_graph_string(std::string_view text);

/// @brief As @ref load_graph_string, resolving index spaces against @p registry.
/// @param[in] text The document.
/// @param[in] registry The registry to resolve space names in. Must outlive the graph.
/// @return The graph, or the failure.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT expected<Graph, GraphError> load_graph_string(std::string_view text, SpaceRegistry &registry);

/**
 * @brief Check an ``einsums_graph_ir`` file without building a graph, reporting
 *        EVERY problem rather than the first.
 *
 * @param[in] path The file to check.
 * @return Nothing when the file is valid, or an error listing every problem
 *         found, one per line.
 *
 * @ref load_graph stops at the first error, which is right for a loader and
 * wrong for a tool: an offline optimizer that emitted three malformed nodes
 * wants to see three messages, not to rediscover them one build at a time. This
 * runs the same checks and collects instead of returning.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<void, GraphError> validate_graph_ir(std::string const &path);

/// @brief As @ref validate_graph_ir, resolving index spaces against @p registry.
/// @param[in] path The file to check.
/// @param[in] registry The registry to resolve space names in.
/// @return Nothing, or every problem found.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT expected<void, GraphError> validate_graph_ir(std::string const &path, SpaceRegistry &registry);

/**
 * @brief Check ``einsums_graph_ir`` text, reporting every problem.
 * @param[in] text The document.
 * @return Nothing when valid, or an error listing every problem found.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT expected<void, GraphError> validate_graph_ir_string(std::string_view text);

/// @brief As @ref validate_graph_ir_string, resolving index spaces against @p registry.
/// @param[in] text The document.
/// @param[in] registry The registry to resolve space names in.
/// @return Nothing, or every problem found.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT expected<void, GraphError> validate_graph_ir_string(std::string_view text, SpaceRegistry &registry);

// ── The Python spelling ────────────────────────────────────────────────────
//
// Three thin wrappers, and the only thing they change is the failure channel:
// an ``expected`` is the right shape for a C++ caller and unbindable, so these
// throw instead. They carry the same names on the Python side (APIARY_RENAME),
// so ``einsums.graph.save_graph`` and the C++ ``save_graph`` are one API with
// two error conventions rather than two APIs.

/**
 * @brief Write @p graph to @p path, throwing on refusal.
 * @param[in] graph The graph to write.
 * @param[in] path  Destination file.
 * @param[in] allow_machine_dependent Write the graph even when a structural-resource or tuning
 *            pass has changed it; see @ref SaveOptions::allow_machine_dependent.
 * @throws std::runtime_error With the refusal's message.
 * @versionadded{2.0.0}
 */
APIARY_EXPOSE APIARY_MODULE("graph") APIARY_RENAME("save_graph") EINSUMS_EXPORT void
save_graph_file(Graph const &graph, std::string const &path, bool allow_machine_dependent = false);

/**
 * @brief Read @p path back as a runnable graph, throwing on failure.
 * @param[in] path The file to read.
 * @return The graph. The caller owns it; Python's reference counting takes it
 *         from here.
 * @throws std::runtime_error With the failure's message.
 * @versionadded{2.0.0}
 */
APIARY_EXPOSE APIARY_MODULE("graph") APIARY_RENAME("load_graph") APIARY_RVP(take_ownership) [[nodiscard]] EINSUMS_EXPORT Graph *
load_graph_file(std::string const &path);

/**
 * @brief Read @p path back against @p registry, throwing on failure. The Python spelling.
 * @param[in] path The file to read.
 * @param[in] registry The registry the file's space NAMES resolve in. Must outlive the graph.
 * @return The graph, owned by the caller.
 * @throws std::runtime_error With every problem the file has.
 *
 * The counterpart of the @ref load_graph overload taking a @ref SpaceRegistry, for a caller
 * who keeps their own registry rather than using the process-global one.
 *
 * The overload is named in prose rather than written out as a signature: a cross-reference
 * followed immediately by a parameter list renders as an inline literal with an unterminated
 * start-string, and the docs build treats that warning as an error.
 * @versionadded{2.0.0}
 */
APIARY_EXPOSE APIARY_MODULE("graph") APIARY_RENAME("load_graph_into") APIARY_RVP(take_ownership) APIARY_KEEP_ALIVE(0, 2) [[nodiscard]]
EINSUMS_EXPORT Graph *load_graph_file_into(std::string const &path, SpaceRegistry &registry);

/**
 * @brief Check @p path, throwing with every problem when it is not valid.
 * @param[in] path The file to check.
 * @throws std::runtime_error With one line per problem found.
 * @versionadded{2.0.0}
 */
APIARY_EXPOSE APIARY_MODULE("graph") APIARY_RENAME("validate_graph_ir") EINSUMS_EXPORT void validate_graph_ir_file(std::string const &path);

EINSUMS_NAMESPACE_END(compute_graph)
