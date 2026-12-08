# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""Hypothesis differential: the one-operand einsum, eager and captured, vs numpy.einsum.

Each draw picks one to four distinct letters and gives each a multiplicity of one to three in
the operand, so a letter may be a plain axis, a diagonal or a triple diagonal. The output is any
ordered subset of the letters, the empty one included (a full trace or sum into a scalar), so a
letter absent from it is summed whatever its multiplicity. Extents run 0 to 3, so empty sums and
empty outputs are drawn. The dtype, both prefactors (complex ones for complex128), conjugation,
a permuted view of the operand, and the mode (eager, captured, captured under the default
passes) are drawn too.
"""

from __future__ import annotations

import itertools

import numpy as np
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st
from _sanitizer_scaling import sanitizer_examples

import einsums
import einsums.graph as cg

_ctr = itertools.count()
_LETTERS = "ijkpq"


def _nm() -> str:
    return f"hue{next(_ctr)}"


@st.composite
def _problem(draw):
    letters = draw(st.permutations(list(_LETTERS)))[: draw(st.integers(1, 4))]
    extent = {x: draw(st.sampled_from([0, 1, 2, 2, 3, 3])) for x in letters}
    operand = []
    for x in letters:
        operand += [x] * draw(st.integers(1, 3))
    # At most six axes keeps the operand small enough to enumerate.
    operand = draw(st.permutations(operand[:6]))
    present = sorted(set(operand), key=operand.index)
    out = draw(st.permutations(present))[: draw(st.integers(0, len(present)))]
    dt = draw(st.sampled_from(["float64", "complex128", "float32", "complex64"]))
    if dt == "complex128":
        c_pf = draw(st.sampled_from([0.0, 1.0, 0.5 + 2.0j]))
        a_pf = draw(st.sampled_from([1.0, -2.0, 0.5 - 1.0j]))
    else:
        c_pf = draw(st.sampled_from([0.0, 1.0]))
        a_pf = draw(st.sampled_from([1.0, -2.0]))
    mode = draw(st.sampled_from(["eager", "graph", "graph+passes"]))
    return list(operand), list(out), extent, dt, c_pf, a_pf, draw(st.booleans()), draw(st.booleans()), mode


def _random(shape, dt, rng):
    x = rng.standard_normal(shape)
    if dt.startswith("complex"):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dt)


@given(prob=_problem())
@settings(max_examples=sanitizer_examples(300), deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_hyp_unary_einsum_diff(prob):
    operand, out, extent, dt, c_pf, a_pf, conj, view, mode = prob
    # Recorded so --hypothesis-show-statistics shows each shape class is reached.
    event(f"repeated letter: {len(set(operand)) < len(operand)}")
    event(f"summed letter: {any(c not in out for c in operand)}")
    event(f"scalar output: {not out}")
    event(f"empty: {0 in [extent[c] for c in operand]}")
    rng = np.random.default_rng(0)
    x = _random([extent[c] for c in operand], dt, rng)
    # A scalar output is a one-element rank-1 tensor, as the two-operand einsum accepts.
    c0 = _random([extent[c] for c in out] if out else [1], dt, rng)
    oracle = c_pf * c0 + a_pf * np.einsum(f"{''.join(operand)}->{''.join(out)}", np.conj(x) if conj else x)

    if view and x.ndim >= 2:
        perm = list(rng.permutation(x.ndim))
        if perm == list(range(x.ndim)):
            perm = perm[::-1]
        X = einsums.asarray(np.ascontiguousarray(np.transpose(x, perm)), dtype=dt).permute_view(list(np.argsort(perm)))
    else:
        X = einsums.asarray(x, dtype=dt)
    C = einsums.asarray(c0, dtype=dt)
    spec = f"{','.join(out)} <- {','.join(operand)}"
    if mode == "eager":
        einsums.einsum(spec, C, X, c_pf=c_pf, a_pf=a_pf, conj_a=conj)
    else:
        g = cg.Graph(_nm())
        with cg.capture(g):
            einsums.einsum(spec, C, X, c_pf=c_pf, a_pf=a_pf, conj_a=conj)
        if mode == "graph+passes":
            g.apply(cg.default_pass_manager())
        g.execute()

    rt, at = (2e-3, 1e-4) if dt in ("float32", "complex64") else (1e-9, 1e-9)
    np.testing.assert_allclose(np.asarray(C), oracle, rtol=rt, atol=at,
                               err_msg=f"'{spec}' dt={dt} c_pf={c_pf} a_pf={a_pf} conj={conj} view={view} mode={mode} extents={extent}")
