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
the loop computes, or by a file it updates, where the elements no box writes keep the value the file
held. The cap is under the box, so the pass has to slice it to fit.

A second statement may write another box of the same tensor, either kept apart from the first along
a drawn axis or placed anywhere, where it may overlap it; SlabStreaming streams the two together only
when their boxes cannot meet. Or it adds into the same view the first one wrote, as the terms of a
robust density fit add into one block, which fills one box. A reader of the whole tensor may follow the writes, and then reads
what the storage holds once both are done; one may come before them, and reads what it held before.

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
from einsums.testing import ALL_DTYPES, assert_close, tolerance_for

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
    # A second box of the same tensor: none, one kept apart from the first along axis k, or one
    # placed anywhere, which may overlap it.
    second = draw(st.sampled_from(["none", "apart", "anywhere", "same"]))
    box_c2 = None
    if second == "apart":
        k = draw(st.integers(0, len(c_idx) - 1))
        n, room = extent[c_idx[k]], draw(st.integers(0, 2))
        pad_c[k] = n + room
        box_c = [min(o, p) for o, p in zip(box_c, pad_c)]
        box_c2 = box(pad_c)
        first = draw(st.integers(0, room))
        later = draw(st.integers(first + n, n + room))
        box_c[k], box_c2[k] = (first, later) if draw(st.booleans()) else (later, first)
    elif second == "anywhere":
        box_c2 = box(pad_c)
    elif second == "same":
        box_c2 = list(box_c)
    pad_a = pads(len(a_idx)) if draw(st.booleans()) else None
    box_a = box(pad_a) if pad_a is not None else None
    pad_b = pads(len(b_idx)) if draw(st.booleans()) else None
    box_b = box(pad_b) if pad_b is not None else None

    backing = draw(st.sampled_from(["memory", "write", "update"]))
    # A write-backed tensor is produced, not updated: its box is overwritten.
    produced = backing == "write"
    c_pf = 0.0 if produced else draw(st.sampled_from([0.0, 0.5]))
    # Into the same view, the second statement adds to what the first wrote.
    c_pf2 = 1.0 if second == "same" else (0.0 if produced else draw(st.sampled_from([0.0, 0.5])))
    ab_pf = draw(st.sampled_from([1.0, -2.0]))
    ab_pf2 = draw(st.sampled_from([0.5, -1.0]))
    read_after = draw(st.booleans())
    # Before the writes, a tensor holds a value only in memory or in a file it updates.
    read_before = not produced and draw(st.booleans())
    # The cap is a fraction of the box, so the box does not fit it whole.
    divide = draw(st.integers(2, 6))
    seed = draw(st.integers(0, 2**31 - 1))
    return dict(dtype=dtype, a_idx=list(a_idx), b_idx=list(b_idx), c_idx=list(c_idx), extent=extent, pad_a=pad_a, box_a=box_a,
                pad_b=pad_b, box_b=box_b, pad_c=pad_c, box_c=box_c, second=second, box_c2=box_c2, backing=backing, c_pf=c_pf,
                c_pf2=c_pf2, ab_pf=ab_pf, ab_pf2=ab_pf2, read_after=read_after, read_before=read_before, divide=divide, seed=seed)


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
    c2_ranges = ranges(c_idx, case["box_c2"])
    a_np = a_parent if a_ranges is None else a_parent[window(a_ranges)]
    b_np = b_parent if b_ranges is None else b_parent[window(b_ranges)]
    c_dims = padded(c_idx, case["pad_c"])

    g = cg.Graph(f"tiling_views{next(_ctr)}")
    a_t, b_t = _tensor("A", a_parent, dtype), _tensor("B", b_parent, dtype)
    backed = case["backing"] != "memory"
    if case["backing"] == "write":
        path = os.path.join(tempfile.mkdtemp(), "F.etn")
        c_t = g.declare_tensor("F", c_dims, dtype=dtype, backing=einsums.io.etn(path, "F", write=True))
        c0 = np.zeros(c_dims, dtype=dtype)
    elif case["backing"] == "update":
        path = os.path.join(tempfile.mkdtemp(), "F.etn")
        c0 = _random(rng, c_dims, dtype)
        einsums.io.write(path, "F", _tensor("F0", c0, dtype))
        c_t = g.declare_tensor("F", backing=einsums.io.etn(path, "F", update=True))
    else:
        c0 = _random(rng, c_dims, dtype)
        c_t = _tensor("F", c0, dtype)

    ones = _tensor("ONES", np.ones(c_dims, dtype=dtype), dtype)
    r_t = einsums.create_zero_tensor("R", [c_dims[0]], dtype=dtype)
    r0_t = einsums.create_zero_tensor("R0", [c_dims[0]], dtype=dtype)

    spec = f"{','.join(c_idx)} <- {','.join(a_idx)} ; {','.join(b_idx)}"
    read_spec = f"{c_idx[0]} <- {','.join(c_idx)} ; {','.join(c_idx)}"
    with cg.capture(g):
        if case["read_before"]:
            einsums.einsum(read_spec, r0_t, c_t, ones)
        a = a_t if a_ranges is None else cg.view(a_t, a_ranges)
        b = b_t if b_ranges is None else cg.view(b_t, b_ranges)
        first = cg.view(c_t, c_ranges)
        einsums.einsum(spec, first, a, b, c_pf=case["c_pf"], ab_pf=case["ab_pf"])
        if c2_ranges is not None:
            target = first if case["second"] == "same" else cg.view(c_t, c2_ranges)
            einsums.einsum(spec, target, a, b, c_pf=case["c_pf2"], ab_pf=case["ab_pf2"])
        if case["read_after"]:
            einsums.einsum(read_spec, r_t, c_t, ones)

    item = _ITEMSIZE[dtype]
    box_bytes = int(np.prod(shape(c_idx), dtype=np.int64)) * item
    cap = max(item, box_bytes // case["divide"])
    tiling = _G.AxisTiling()
    tiling.use_reference_cost_model()
    tiling.set_memory_cap(cap)
    pm = cg.PassManager()
    pm.add(tiling)
    if backed:
        slabs = cg.SlabStreaming()
        slabs.set_slab_budget(cap)
        pm.add(slabs)
    pm.add(cg.Materialization())
    g.apply(pm)
    g.execute()

    viewed_inputs = (a_ranges is not None) + (b_ranges is not None)
    where = {"memory": "in memory", "write": "write-backed", "update": "update-backed"}[case["backing"]]
    if tiling.num_tiled:
        event(f"tiled, output {where}, {viewed_inputs} input(s) viewed")
    else:
        event(f"declined: {tiling.skip_reasons[0][0] if tiling.skip_reasons else 'no reason'}")
    # Two boxes are streamed together only when they cannot meet.
    together = "boxes that cannot meet" in pm.explain()
    if c2_ranges is not None:
        meet = all(max(l1, l2) < min(h1, h2) for (l1, h1), (l2, h2) in zip(c_ranges, c2_ranges))
        same = case["second"] == "same"
        # Two views whose boxes meet are never streamed together; one view two statements add
        # into is one box, and may be.
        assert same or not (together and meet), pm.explain()
        if backed:
            shape = "one view added into" if same else ("overlapping" if meet else "apart")
            event(f"two writers {'streamed together' if together else 'held whole'}, {shape}, {where}")

    if backed:
        got = einsums.create_zero_tensor("chk", c_dims, dtype=dtype)
        einsums.io.read(path, "F", got)
        got = np.asarray(got)
    else:
        got = np.asarray(c_t)
    np_spec = f"{''.join(a_idx)},{''.join(b_idx)}->{''.join(c_idx)}"
    product = np.einsum(np_spec, a_np, b_np)
    want = c0.copy()
    want[window(c_ranges)] = case["c_pf"] * want[window(c_ranges)] + case["ab_pf"] * product
    if c2_ranges is not None:
        want[window(c2_ranges)] = case["c_pf2"] * want[window(c2_ranges)] + case["ab_pf2"] * product
    assert_close(got, want, dtype=dtype)
    if case["backing"] == "update":
        streamed = "writes 'F' a box at a time" in pm.explain()
        event(f"update-backed {'streamed' if streamed else 'held whole'}")
        # The storage holds the value the replay started from until the replay ends, so a box is
        # never streamed into it when the tensor is read after it is written.
        assert not (streamed and case["read_after"]), pm.explain()
        assert list(einsums.io.TensorFile(path).tensor_names()) == ["F"]
    if case["read_before"]:
        letters = "".join(c_idx)
        rtol, atol = tolerance_for(dtype)
        scale = np.einsum(f"{letters}->{c_idx[0]}", np.abs(c0).astype(np.float64))
        gap = np.abs(np.asarray(r0_t).astype(np.complex128) - np.einsum(f"{letters}->{c_idx[0]}", c0.astype(np.complex128)))
        assert np.all(gap <= atol + rtol * scale), (gap, scale)
    if case["read_after"]:
        # A sum over the tensor, whose two boxes may cancel (the second box can be the first one's
        # negative), so it is held to the size of what it adds rather than to its own.
        letters = "".join(c_idx)
        read = f"{letters},{letters}->{c_idx[0]}"
        ones_np = np.ones(c_dims, dtype=dtype)
        rtol, atol = tolerance_for(dtype)
        scale = np.einsum(read, np.abs(want).astype(np.float64), ones_np.real.astype(np.float64))
        gap = np.abs(np.asarray(r_t).astype(np.complex128) - np.einsum(read, want.astype(np.complex128), ones_np))
        assert np.all(gap <= atol + rtol * scale), (gap, scale)
