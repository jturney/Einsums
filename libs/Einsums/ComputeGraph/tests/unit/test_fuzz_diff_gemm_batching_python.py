# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""GEMMBatching placement differential fuzz (batchable contractions + consumers).

Split out of the former monolithic test_fuzz_differential_python.py; the
shared harness lives in _fuzz_diff_common.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from _fuzz_diff_common import *  # shared fuzz/differential harness


# ══════════════════════════════════════════════════════════════════════════
# Deliberate GEMMBatching attack: identical batchable contractions plus a
# consumer. That defect was found here only by ACCIDENT (the cse_redundant
# generator produced the shape as a side effect of the CSE user-visible
# guard); this generator emits it on purpose so batch PLACEMENT stays probed
# as the pass evolves.
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", fuzz_seeds(100))
def test_fuzz_gemm_batching_with_consumers(seed):
    """N identical (batchable) contractions into distinct user-visible
    outputs, then a consumer reading a randomly chosen member's output, and
    optionally a second consumer of another member. GEMMBatching must place
    the fused gemm_batch node BEFORE every consumer (regression: it used to
    append, and position is program order). Full-buffer differential: every
    output is written by the batch, so nothing is dead.

    Each matrix's storage order is drawn too. The pool is square, so a
    row-major operand passed to BLAS as column-major is a legal call that
    multiplies by the transpose, which only the numbers show."""
    rng = np.random.default_rng(130_000 + seed)
    dtype = seed_dtype(seed)
    pool = _sq_pool(rng, 10, dtype=dtype)
    idx = list(range(10))
    rng.shuffle(idx)
    A, B, E, D1, D2 = idx[:5]
    n_dups = int(rng.integers(2, 5))            # 2-4 batchable members
    outs = idx[5:5 + n_dups]

    spec = _EINSUM_SPECS[int(rng.integers(0, len(_EINSUM_SPECS)))]
    # One prefactor for every member, complex on a complex pool: the members
    # stay batchable, and a batch that dropped the imaginary part shows.
    ab = ("cx", 1.0, _scalar(np.random.default_rng((130_000, seed))) or 0.5)
    prog = [("einsum", spec, ab, A, B, 0.0, o) for o in outs]

    def consumer(victim, dest):
        roll = int(rng.integers(0, 3))
        if roll == 0:
            return ("gemm", 1.0, victim, E, 0.0, dest)
        if roll == 1:
            return ("perm", 1.0, 0.0, victim, dest)
        return ("einsum", _SQ, 1.0, victim, E, 0.0, dest)

    prog.append(consumer(outs[int(rng.integers(0, len(outs)))], D1))
    if rng.random() < 0.5:
        prog.append(consumer(outs[int(rng.integers(0, len(outs)))], D2))

    # Its own stream, so the programs above do not depend on this draw. A quarter
    # of the seeds are all column-major, a quarter all row-major, the rest mixed.
    layout_rng = np.random.default_rng((130_001, seed))
    share = (0.0, 1.0, 0.5, 0.5)[int(layout_rng.integers(0, 4))]
    row_major = frozenset(i for i in range(len(pool)) if layout_rng.random() < share)

    check_program(prog, pool, [], [], f"gemmbatch_consumer{seed}", dtype=dtype, row_major=row_major)


def test_gemm_batching_of_transposed_views(dtype):
    """``A.T`` is a row-major view, so this is how a Python caller reaches the row-major
    batch without ever setting an option. Square operands, which BLAS accepts either way."""
    import einsums
    import einsums.graph as cg

    from einsums.testing import assert_close

    n = 6
    rng = np.random.default_rng(1)
    arrays = [typed_array(rng.standard_normal((n, n)), dtype, rng) for _ in range(4)]
    stores = [einsums.asarray(np.asfortranarray(a)) for a in arrays]
    A1, B1, A2, B2 = (s.T for s in stores)
    C1, C2 = einsums.zeros((n, n), dtype=dtype), einsums.zeros((n, n), dtype=dtype)

    graph = cg.Graph("transposed_views")
    with cg.capture(graph):
        einsums.einsum("ij <- ik ; kj", C1, A1, B1)
        einsums.einsum("ij <- ik ; kj", C2, A2, B2)
    graph.apply(cg.default_pass_manager())
    assert sum(node["kind"] == "BatchedGemm" for node in json.loads(graph.to_json())["nodes"]) == 1
    graph.execute()

    assert_close(C1, arrays[0].T @ arrays[1].T, dtype=dtype)
    assert_close(C2, arrays[2].T @ arrays[3].T, dtype=dtype)


def test_gemm_batching_leaves_antisymmetrized_contractions_alone(dtype):
    """A batched GEMM computes the one unpermuted product, so batching two P(p/r) contractions
    returned the plain product in both outputs. Expansion is disabled so the operators reach the
    batching pass, which is the order a caller who disables expansion gets."""
    import einsums
    import einsums.graph as cg

    from einsums.testing import assert_close

    n, k = 4, 3
    rng = np.random.default_rng(0)
    a, b = typed_array(rng.standard_normal((n, k)), dtype, rng), typed_array(rng.standard_normal((k, n)), dtype, rng)
    A, B = einsums.asarray(a), einsums.asarray(b)
    R0 = einsums.zeros((n, n), dtype=dtype)
    R1 = einsums.zeros((n, n), dtype=dtype)

    graph = cg.Graph("batching_operator")
    with cg.capture(graph):
        einsums.einsum("p,r <- P(p/r) p,q ; q,r", R0, A, B)
        einsums.einsum("p,r <- P(p/r) p,q ; q,r", R1, A, B)
    manager = cg.PassManager()
    manager.populate_default()
    manager.disable("AntisymmetrizerExpansion")
    manager.run(graph)
    graph.execute()

    want = a @ b - (a @ b).T
    assert_close(R0, want, dtype=dtype)
    assert_close(R1, want, dtype=dtype)
