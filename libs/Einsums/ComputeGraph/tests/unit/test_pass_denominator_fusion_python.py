#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""DenominatorFusion from Python: the MP2 pair energy and the amplitude update, against numpy.

The chain is captured the way a Python method writes it (``outer_sum`` into graph scratch, a
division into graph scratch, one reader), run raw and optimized, and both are compared with the
numpy value. Complex graphs are left alone and still give the right answer.
"""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, REAL_DTYPES, assert_close

O, V = 3, 5


def _energies(dtype):
    eo = einsums.create_zero_tensor("eo", [O], dtype=dtype)
    ev = einsums.create_zero_tensor("ev", [V], dtype=dtype)
    np.asarray(eo)[:] = np.linspace(-2.0, -1.0, O)
    np.asarray(ev)[:] = np.linspace(0.5, 1.5, V)
    return eo, ev


def _denominator(eo, ev):
    e_o = np.asarray(eo).astype(np.complex128)
    e_v = np.asarray(ev).astype(np.complex128)
    return e_o[:, None, None, None] + e_o[None, :, None, None] - e_v[None, None, :, None] - e_v[None, None, None, :]


def _random(name, dtype):
    return einsums.create_random_tensor(name, [O, O, V, V], dtype=dtype)


def _quotient(g, eo, ev, X, dtype, alpha=1.0):
    D = g.create_tensor("D", [O, O, V, V], dtype=dtype)
    T = g.create_tensor("T", [O, O, V, V], dtype=dtype)
    einsums.linalg.outer_sum(D, [eo, eo, ev, ev], [1.0, 1.0, -1.0, -1.0])
    einsums.linalg.direct_division(alpha, X, D, 0.0, T)
    return T


def _fuse(g):
    p = cg.DenominatorFusion()
    pm = cg.PassManager()
    pm.add(p)
    g.apply(pm)
    return p


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("optimize", [False, True])
def test_pair_energy(dtype, optimize):
    eo, ev = _energies(dtype)
    C = _random("C", dtype)
    G = _random("G", dtype)
    E = einsums.create_zero_tensor("E", [O, O], dtype=dtype)
    np.asarray(E)[:] = 1.0
    E0 = np.array(np.asarray(E))

    g = cg.Graph("pair_energy")
    with cg.capture(g):
        T = _quotient(g, eo, ev, G, dtype, alpha=2.0)
        einsums.einsum("i,j <- i,j,a,b ; i,j,a,b", E, C, T, c_pf=0.5, ab_pf=-0.5)
    if optimize:
        p = _fuse(g)
        real = np.dtype(dtype).kind == "f"
        assert p.num_fused == (1 if real else 0)
        assert p.num_sums_removed == (1 if real else 0)
    g.execute()

    expected = 0.5 * E0 - np.einsum("ijab,ijab->ij", np.asarray(C), np.asarray(G) / _denominator(eo, ev))
    assert_close(np.asarray(E), expected.astype(np.asarray(E).dtype) if np.dtype(dtype).kind == "c" else expected.real, dtype=dtype)


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_amplitude_update(dtype):
    eo, ev = _energies(dtype)
    R = _random("R", dtype)
    t = _random("t", dtype)
    t0 = np.array(np.asarray(t))

    g = cg.Graph("amplitude_update")
    with cg.capture(g):
        T = _quotient(g, eo, ev, R, dtype)
        einsums.linalg.axpby(0.75, T, 0.5, t)
    assert _fuse(g).num_fused == 1
    g.execute()

    expected = 0.5 * t0 + 0.75 * (np.asarray(R) / _denominator(eo, ev).real)
    assert_close(np.asarray(t), expected, dtype=dtype)


@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_default_pipeline_fuses(dtype):
    eo, ev = _energies(dtype)
    C = _random("C", dtype)
    G = _random("G", dtype)
    E = einsums.create_zero_tensor("E", [O, O], dtype=dtype)

    g = cg.Graph("pipeline")
    with cg.capture(g):
        T = _quotient(g, eo, ev, G, dtype)
        einsums.einsum("i,j <- i,j,a,b ; i,j,a,b", E, C, T)
    pm = cg.default_pass_manager()
    g.apply(pm)
    assert "DenominatorFusion: divided by 1 denominator(s) inside their readers" in pm.explain()
    g.execute()

    expected = np.einsum("ijab,ijab->ij", np.asarray(C), np.asarray(G) / _denominator(eo, ev).real)
    assert_close(np.asarray(E), expected, dtype=dtype)
