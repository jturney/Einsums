# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""The one-operand ``einsums.einsum`` over tiled operands, checked against ``numpy.einsum``.

Each operand stores only the tiles an abelian point group allows (the XOR of the tiles' irreps is
zero), so absent tiles are part of every case; numpy sees the densified tensor, zero where a tile
is absent.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import einsums
import einsums.graph as cg

from einsums.testing import ALL_DTYPES, assert_close

_TILED = {
    np.float32: einsums.TiledRuntimeTensorF,
    np.float64: einsums.TiledRuntimeTensorD,
    np.complex64: einsums.TiledRuntimeTensorC,
    np.complex128: einsums.TiledRuntimeTensorZ,
}

# Tile extents per irrep: the occupied space has no orbital in irrep 1.
_OCC = [2, 0, 1, 1]
_VIR = [3, 2, 1, 2]
_NMO = [o + v for o, v in zip(_OCC, _VIR)]
_PART = {"i": _OCC, "j": _OCC, "a": _VIR, "b": _VIR, "p": _NMO, "q": _NMO}


def _normal(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _offsets(sizes):
    return [int(o) for o in np.concatenate([[0], np.cumsum(sizes)[:-1]])]


def _symmetric(dtype, name, parts, rng):
    """A tiled tensor over ``parts`` holding every totally symmetric tile, filled from ``rng``."""
    t = _TILED[np.dtype(dtype).type](name, parts)
    for coord in itertools.product(*[range(len(p)) for p in parts]):
        x = 0
        for h in coord:
            x ^= h
        if x == 0:
            t.add_tile(list(coord))
    t.materialize()
    for coord in itertools.product(*[range(len(p)) for p in parts]):
        if t.has_tile(list(coord)):
            block = np.asarray(t.tile_view(list(coord)))
            block[...] = _normal(rng, block.shape, dtype)
    return t


def _dense(t, parts, dtype):
    """A tiled tensor or view with tile extents ``parts`` as one numpy array; absent tiles read 0."""
    out = np.zeros([sum(p) for p in parts], dtype=dtype)
    offs = [_offsets(p) for p in parts]
    for coord in itertools.product(*[range(len(p)) for p in parts]):
        if t.has_tile(list(coord)):
            idx = tuple(slice(offs[ax][h], offs[ax][h] + parts[ax][h]) for ax, h in enumerate(coord))
            out[idx] = np.asarray(t.tile_view(list(coord)))
    return out


def _run(captured, call):
    if not captured:
        call()
        return
    g = cg.Graph("tiled unary einsum")
    with cg.capture(g):
        call()
    g.apply(cg.default_pass_manager())
    g.execute()


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize(
    "spec, np_spec",
    [
        ("b,i,a <- i,a,b", "iab->bia"),  # a relabelling
        ("a,b <- i,a,b", "iab->ab"),  # a partial sum over a letter's tiles
        ("a,b <- i,i,a,b", "iiab->ab"),  # a trace into a tiled output
        ("p,q <- p,i,q,i", "piqi->pq"),  # the repeated letter apart
        ("i,a <- i,a,i,a", "iaia->ia"),  # a diagonal kept in the output
    ],
)
def test_tiled_unary_einsum_into_a_tiled_output(dtype, captured, spec, np_spec):
    rng = np.random.default_rng(3)
    a_letters = spec.split("<-")[1].replace(" ", "").split(",")
    c_letters = [c for c in spec.split("<-")[0].replace(" ", "").split(",") if c]
    a_parts = [_PART[c] for c in a_letters]
    c_parts = [_PART[c] for c in c_letters]
    A = _symmetric(dtype, "A", a_parts, rng)
    C = _symmetric(dtype, "C", c_parts, rng)
    a_ref, c_ref = _dense(A, a_parts, dtype), _dense(C, c_parts, dtype)

    _run(captured, lambda: einsums.einsum(spec, C, A, c_pf=0.5, a_pf=2.0))

    want = 0.5 * c_ref + 2.0 * np.einsum(np_spec, a_ref)
    assert_close(_dense(C, c_parts, dtype), want.astype(dtype), dtype=dtype)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize(
    "spec, np_spec",
    [
        ("<- i,j,i,j", "ijij->"),  # what a generated energy expression reads
        ("<- i,a,i,a", "iaia->"),
        ("<- a,a", "aa->"),
        ("<- i,a", "ia->"),  # every element summed
    ],
)
def test_tiled_unary_einsum_into_a_dense_scalar(dtype, captured, spec, np_spec):
    rng = np.random.default_rng(4)
    a_letters = spec.split("<-")[1].replace(" ", "").split(",")
    a_parts = [_PART[c] for c in a_letters]
    A = _symmetric(dtype, "A", a_parts, rng)
    E = einsums.zeros((), dtype=dtype)
    np.asarray(E)[...] = 0.25

    _run(captured, lambda: einsums.einsum(spec, E, A, c_pf=1.0, a_pf=0.5))

    want = 0.25 + 0.5 * np.einsum(np_spec, _dense(A, a_parts, dtype))
    assert_close(np.asarray(E).reshape(()), np.asarray(want, dtype=dtype), dtype=dtype)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("captured", [False, True])
def test_tiled_unary_einsum_reads_a_view(dtype, captured):
    """A trace of ERI[o, v, o, v], into a scalar and into a tiled output."""
    rng = np.random.default_rng(5)
    o = einsums.IndexSpace([(0, _OCC[h]) for h in range(4)])
    v = einsums.IndexSpace([(_OCC[h], _NMO[h]) for h in range(4)])
    ERI = _symmetric(dtype, "ERI", [_NMO] * 4, rng)
    ovov = ERI[o, v, o, v]
    assert type(ovov).__name__.startswith("TiledRuntimeTensorView")
    block = _dense(ovov, [_OCC, _VIR, _OCC, _VIR], dtype)

    E = einsums.zeros((), dtype=dtype)
    K = _TILED[np.dtype(dtype).type]("K", [_VIR, _VIR])

    def call():
        einsums.einsum("<- i,a,i,a", E, ovov)
        einsums.einsum("a,b <- i,a,i,b", K, ovov)

    _run(captured, call)

    assert_close(np.asarray(E).reshape(()), np.asarray(np.einsum("iaia->", block), dtype=dtype), dtype=dtype)
    assert_close(_dense(K, [_VIR, _VIR], dtype), np.einsum("iaib->ab", block).astype(dtype), dtype=dtype)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("captured", [False, True])
def test_tiled_unary_einsum_writes_through_a_view(dtype, captured):
    """C as F[v, v]: only the view's sub-blocks change."""
    rng = np.random.default_rng(6)
    v = einsums.IndexSpace([(_OCC[h], _NMO[h]) for h in range(4)])
    G = _symmetric(dtype, "G", [_OCC, _OCC, _VIR, _VIR], rng)
    F = _symmetric(dtype, "F", [_NMO, _NMO], rng)
    before = _dense(F, [_NMO, _NMO], dtype)

    _run(captured, lambda: einsums.einsum("a,b <- i,i,a,b", F[v, v], G, c_pf=1.0, a_pf=2.0))

    after = _dense(F, [_NMO, _NMO], dtype)
    vir = np.concatenate([np.arange(sum(_NMO[:h]) + _OCC[h], sum(_NMO[: h + 1])) for h in range(4)])
    want = before[np.ix_(vir, vir)] + 2.0 * np.einsum("iiab->ab", _dense(G, [_OCC, _OCC, _VIR, _VIR], dtype))
    assert_close(after[np.ix_(vir, vir)], want.astype(dtype), dtype=dtype)
    outside = np.ones(after.shape, dtype=bool)
    outside[np.ix_(vir, vir)] = False
    np.testing.assert_array_equal(after[outside], before[outside])


def test_tiled_unary_einsum_refuses_a_misaligned_repeated_letter():
    rng = np.random.default_rng(7)
    A = _symmetric(np.float64, "A", [_OCC, _VIR], rng)
    E = einsums.zeros((), dtype=np.float64)
    with pytest.raises(ValueError):
        einsums.einsum("<- i,i", E, A)
