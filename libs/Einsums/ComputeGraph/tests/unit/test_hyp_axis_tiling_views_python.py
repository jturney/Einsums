# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""Differential fuzz for AxisTiling over constant views.

The explicitly correlated integral stage writes each block of F[act, act, ri, ri] through a
constant view of it, ``cg.view(F, [act, act, obs, cabs])``, and reads its operands through views
of the same kind. AxisTiling slices such a statement as the tensor beneath the view: each slice is
one view of that tensor, its bounds the walk's shifted by where the box starts. This draws that
shape: a contraction of one to three output letters and up to two summed ones, split between two
operands, written through a box of a padded tensor at a drawn offset, with either operand read
through a box of its own. The output tensor is held in memory, where the elements outside the box
must keep their values, or backed by a write-only file, where SlabStreaming then writes the slices
the loop computes. The cap is under the box, so the pass has to slice it to fit.

A slice that ignores the box's offset lands on the wrong elements, which the comparison with numpy
over the box and the check of the elements around it both see.
"""

from __future__ import annotations

import itertools
import os
import tempfile

import numpy as np
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

import einsums
import einsums._core.graph as _G
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close

from _sanitizer_scaling import sanitizer_examples

_ctr = itertools.count()
_ITEMSIZE = {"float32": 4, "float64": 8, "complex64": 8, "complex128": 16}


@st.composite
def _case(draw):
    dtype = draw(st.sampled_from(ALL_DTYPES))
    letters = list("abcdef")
    out = draw(st.lists(st.sampled_from(letters), min_size=1, max_size=3, unique=True))
    summed = draw(st.lists(st.sampled_from([x for x in letters if x not in out]), max_size=2, unique=True))
    a_set, b_set = [], []
    for x in out + summed:
        # A letter in one operand only is kept by the output or, if summed, traced away.
        side = draw(st.sampled_from(["a", "b", "both"]))
        if side in ("a", "both"):
            a_set.append(x)
        if side in ("b", "both"):
            b_set.append(x)
    if not a_set:
        a_set.append(b_set[0])
    if not b_set:
        b_set.append(a_set[0])
    a_idx = draw(st.permutations(a_set))
    b_idx = draw(st.permutations(b_set))
    c_idx = draw(st.permutations(out))
    extent = {x: draw(st.integers(1, 4)) for x in out + summed}

    def pads(rank):
        return draw(st.lists(st.integers(0, 3), min_size=rank, max_size=rank))

    def box(pad):
        return [draw(st.integers(0, p)) for p in pad]

    pad_c = pads(len(c_idx))
    box_c = box(pad_c)
    pad_a = pads(len(a_idx)) if draw(st.booleans()) else None
    box_a = box(pad_a) if pad_a is not None else None
    pad_b = pads(len(b_idx)) if draw(st.booleans()) else None
    box_b = box(pad_b) if pad_b is not None else None

    backed = draw(st.booleans())
    # A write-backed tensor is produced, not updated: its box is overwritten.
    c_pf = 0.0 if backed else draw(st.sampled_from([0.0, 0.5]))
    ab_pf = draw(st.sampled_from([1.0, -2.0]))
    # The cap is a fraction of the box, so the box does not fit it whole.
    divide = draw(st.integers(2, 6))
    seed = draw(st.integers(0, 2**31 - 1))
    return dict(dtype=dtype, a_idx=list(a_idx), b_idx=list(b_idx), c_idx=list(c_idx), extent=extent, pad_a=pad_a, box_a=box_a,
                pad_b=pad_b, box_b=box_b, pad_c=pad_c, box_c=box_c, backed=backed, c_pf=c_pf, ab_pf=ab_pf, divide=divide, seed=seed)


def _random(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _tensor(name, data, dtype):
    x = einsums.create_zero_tensor(name, list(data.shape), dtype=dtype)
    np.asarray(x)[...] = data
    return x


@settings(max_examples=sanitizer_examples(300), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_case())
def test_tiling_through_constant_views_matches_numpy(case):
    dtype = case["dtype"]
    a_idx, b_idx, c_idx, extent = case["a_idx"], case["b_idx"], case["c_idx"], case["extent"]
    rng = np.random.default_rng(case["seed"])
    shape = lambda idx: [extent[x] for x in idx]  # noqa: E731

    def padded(idx, pad):
        return shape(idx) if pad is None else [n + p for n, p in zip(shape(idx), pad)]

    def ranges(idx, offset):
        return None if offset is None else [(o, o + n) for o, n in zip(offset, shape(idx))]

    def window(r):
        return tuple(slice(lo, hi) for lo, hi in r)

    a_parent = _random(rng, padded(a_idx, case["pad_a"]), dtype)
    b_parent = _random(rng, padded(b_idx, case["pad_b"]), dtype)
    a_ranges, b_ranges, c_ranges = ranges(a_idx, case["box_a"]), ranges(b_idx, case["box_b"]), ranges(c_idx, case["box_c"])
    a_np = a_parent if a_ranges is None else a_parent[window(a_ranges)]
    b_np = b_parent if b_ranges is None else b_parent[window(b_ranges)]
    c_dims = padded(c_idx, case["pad_c"])

    g = cg.Graph(f"tiling_views{next(_ctr)}")
    a_t, b_t = _tensor("A", a_parent, dtype), _tensor("B", b_parent, dtype)
    if case["backed"]:
        path = os.path.join(tempfile.mkdtemp(), "F.etn")
        c_t = g.declare_tensor("F", c_dims, dtype=dtype, backing=einsums.io.etn(path, "F", write=True))
        c0 = np.zeros(c_dims, dtype=dtype)
    else:
        c0 = _random(rng, c_dims, dtype)
        c_t = _tensor("F", c0, dtype)

    spec = f"{','.join(c_idx)} <- {','.join(a_idx)} ; {','.join(b_idx)}"
    with cg.capture(g):
        a = a_t if a_ranges is None else cg.view(a_t, a_ranges)
        b = b_t if b_ranges is None else cg.view(b_t, b_ranges)
        einsums.einsum(spec, cg.view(c_t, c_ranges), a, b, c_pf=case["c_pf"], ab_pf=case["ab_pf"])

    item = _ITEMSIZE[dtype]
    box_bytes = int(np.prod(shape(c_idx), dtype=np.int64)) * item
    cap = max(item, box_bytes // case["divide"])
    tiling = _G.AxisTiling()
    tiling.use_reference_cost_model()
    tiling.set_memory_cap(cap)
    pm = cg.PassManager()
    pm.add(tiling)
    if case["backed"]:
        slabs = cg.SlabStreaming()
        slabs.set_slab_budget(cap)
        pm.add(slabs)
    pm.add(cg.Materialization())
    g.apply(pm)
    g.execute()

    viewed_inputs = (a_ranges is not None) + (b_ranges is not None)
    where = "write-backed" if case["backed"] else "in memory"
    if tiling.num_tiled:
        event(f"tiled, output {where}, {viewed_inputs} input(s) viewed")
    else:
        event(f"declined: {tiling.skip_reasons[0][0] if tiling.skip_reasons else 'no reason'}")

    if case["backed"]:
        got = einsums.create_zero_tensor("chk", c_dims, dtype=dtype)
        einsums.io.read(path, "F", got)
        got = np.asarray(got)
    else:
        got = np.asarray(c_t)
    np_spec = f"{''.join(a_idx)},{''.join(b_idx)}->{''.join(c_idx)}"
    want = c0.copy()
    want[window(c_ranges)] = case["c_pf"] * c0[window(c_ranges)] + case["ab_pf"] * np.einsum(np_spec, a_np, b_np)
    assert_close(got, want, dtype=dtype)
