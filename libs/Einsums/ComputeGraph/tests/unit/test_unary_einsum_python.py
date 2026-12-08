# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""einsums.einsum with one operand: diagonals, traces and partial traces, against numpy.einsum.

The cases are the ones MP2-F12 needs (the pair diagonals X^{ij}_{ij} and X^{ij}_{ji}, and the
occupied partial trace of J and K) and the edge cases around them. Each runs eagerly and
captured; a captured graph replays twice, so an accumulate-instead-of-assign bug shows.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close

_ctr = itertools.count()

# (einsums spec, numpy spec, operand shape)
CASES = [
    ("i,j <- i,j,i,j", "ijij->ij", (3, 4, 3, 4)),
    ("i,j <- i,j,j,i", "ijji->ij", (3, 3, 3, 3)),
    ("p,q <- p,i,q,i", "piqi->pq", (5, 3, 4, 3)),
    (" <- i,i", "ii->", (4, 4)),
    ("i <- i,i,i", "iii->i", (3, 3, 3)),
    ("i <- i,j,k", "ijk->i", (3, 4, 2)),
    ("j,i <- i,j", "ij->ji", (3, 4)),
    ("k,i <- i,j,k,j", "ijkj->ki", (3, 4, 2, 4)),
]


def _nm(prefix: str) -> str:
    return f"{prefix}{next(_ctr)}"


def _random(shape, dtype, rng):
    x = rng.standard_normal(shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _out_shape(np_spec, shape):
    a, c = np_spec.split("->")
    extent = dict(zip(a, shape))
    return [extent[x] for x in c]


def _run(captured, body):
    if not captured:
        body()
        return
    g = cg.Graph(_nm("unary"))
    with cg.capture(g):
        body()
    g.execute()
    g.execute()


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("spec,np_spec,shape", CASES)
@pytest.mark.parametrize("captured", [False, True])
def test_overwrite_matches_numpy(dtype, spec, np_spec, shape, captured):
    rng = np.random.default_rng(11)
    x = _random(shape, dtype, rng)
    X = einsums.asarray(x, dtype=dtype)
    out_shape = _out_shape(np_spec, shape)
    C = einsums.asarray(np.full(out_shape, 1e30, dtype=dtype), dtype=dtype)  # poison
    _run(captured, lambda: einsums.einsum(spec, C, X))
    assert_close(C, np.einsum(np_spec, x))


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("spec,np_spec,shape", CASES)
def test_prefactors_and_conj(dtype, spec, np_spec, shape):
    rng = np.random.default_rng(12)
    x = _random(shape, dtype, rng)
    out_shape = _out_shape(np_spec, shape)
    c0 = _random(out_shape, dtype, rng)
    complex_ = dtype.startswith("complex")
    c_pf = 0.5 + 0.25j if complex_ else 0.5
    a_pf = -1.5 + 2.0j if complex_ else -1.5
    C = einsums.asarray(c0, dtype=dtype)
    einsums.einsum(spec, C, einsums.asarray(x, dtype=dtype), c_pf=c_pf, a_pf=a_pf, conj_a=True)
    assert_close(C, c_pf * c0 + a_pf * np.einsum(np_spec, np.conj(x)))

    # Prefactors by position, and conj(...) in the spec instead of the keyword.
    C = einsums.asarray(c0, dtype=dtype)
    a, c = spec.split("<-")
    einsums.einsum(f"{a}<- conj({c.strip()})", C, einsums.asarray(x, dtype=dtype), c_pf, a_pf)
    assert_close(C, c_pf * c0 + a_pf * np.einsum(np_spec, np.conj(x)))


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_transposed_view_operand(dtype):
    rng = np.random.default_rng(13)
    x = _random((3, 4, 3, 4), dtype, rng)
    parent = einsums.asarray(np.ascontiguousarray(x.T), dtype=dtype)
    X = parent.permute_view([3, 2, 1, 0])
    D = einsums.create_zero_tensor(_nm("D"), [3, 4], dtype=dtype)
    einsums.einsum("i,j <- i,j,i,j", D, X)
    assert_close(D, np.einsum("ijij->ij", x))


def test_scalar_output_accepts_rank0_and_one_element():
    x = np.arange(16.0).reshape(4, 4)
    sink = einsums.create_zero_tensor(_nm("t"), [1])
    einsums.einsum(" <- i,i", sink, einsums.asarray(x))
    assert np.asarray(sink)[0] == np.trace(x)


def test_zero_extents():
    J = einsums.asarray(np.full((3, 3), 2.0))
    einsums.einsum("p,q <- p,i,q", J, einsums.create_zero_tensor(_nm("X"), [3, 0, 3]), c_pf=0.5, a_pf=3.0)
    np.testing.assert_array_equal(np.asarray(J), np.full((3, 3), 1.0))
    D = einsums.create_zero_tensor(_nm("D"), [0, 4])
    einsums.einsum("i,j <- i,j,i,j", D, einsums.create_zero_tensor(_nm("X"), [0, 4, 0, 4]))


def test_rejections():
    X = einsums.create_zero_tensor(_nm("X"), [3, 4, 3, 4])
    D = einsums.create_zero_tensor(_nm("D"), [3, 4])
    E = einsums.create_zero_tensor(_nm("E"), [3, 3])
    with pytest.raises(ValueError, match="does not appear"):
        einsums.einsum("i,k <- i,j,i,j", D, X)
    with pytest.raises(ValueError, match="more than once"):
        einsums.einsum("i,i <- i,j,i,j", E, X)
    with pytest.raises(ValueError, match="permutation operators"):
        einsums.einsum("i,j <- P(i/j) i,j,i,j", D, X)
    with pytest.raises(ValueError, match="overlaps"):
        einsums.einsum("j,i <- i,j", E, E)
    with pytest.raises(Exception, match="extent"):
        einsums.einsum("i,j <- i,j,i,j", E, X)
    with pytest.raises(Exception, match="rank"):
        einsums.einsum("i,j <- i,j,i,j", D, D)


def test_pair_energy_shape_under_the_default_passes():
    """X^{ij}_{ij} and X^{ij}_{ji} from one rank-4 tensor, combined as an F12 pair energy would be."""
    rng = np.random.default_rng(14)
    x = rng.standard_normal((4, 4, 4, 4))
    X = einsums.asarray(x)
    direct = einsums.create_zero_tensor(_nm("direct"), [4, 4])
    exchange = einsums.create_zero_tensor(_nm("exchange"), [4, 4])
    e = einsums.create_zero_tensor(_nm("e"), [4, 4])
    g = cg.Graph(_nm("pairs"))
    with cg.capture(g):
        einsums.einsum("i,j <- i,j,i,j", direct, X)
        einsums.einsum("i,j <- i,j,j,i", exchange, X)
        einsums.einsum("i,j <- i,j ; i,j", e, direct, exchange)
    g.apply(cg.default_pass_manager())
    g.execute()
    assert_close(e, np.einsum("ijij->ij", x) * np.einsum("ijji->ij", x))
