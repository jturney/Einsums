# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""Differential fuzz for SlabStreaming's paired reads.

A contraction whose two operands are both backed, both over the slab budget,
and both end in the same letter is read in matching blocks of that letter; one
tensor on both sides is read once a block for both slots. No other fuzzer in
this directory declares a backed tensor, so this one draws exactly that shape:
two operands of rank one to three plus a shared last letter, the other letters
split between the output, a shared summed set and single-operand traces, the
last letter summed or kept by the output, one tensor or two, a budget that
fits any number of blocks, and prefactors on both sides. The result is compared
with numpy over the same data, and the pass is required to have streamed
whenever both operands are over the budget.

Either operand may also be read through a constant view of a larger stored
tensor, the way the explicitly correlated pair dots read F and G through
``cg.view(F, [act, act, occ, cabs])``: each axis of the stored tensor is padded
and the box placed at a drawn offset, so a read that ignores the box's offset
reads the wrong elements. One tensor may be read through one box on both sides,
or through two different boxes.
"""

from __future__ import annotations

import itertools
import os
import tempfile

import numpy as np
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close

from _sanitizer_scaling import sanitizer_examples

_ctr = itertools.count()
_ITEMSIZE = {"float32": 4, "float64": 8, "complex64": 8, "complex128": 16}


@st.composite
def _case(draw):
    dtype = draw(st.sampled_from(ALL_DTYPES))
    same = draw(st.booleans())
    pool = list("abcd")
    a_other = draw(st.lists(st.sampled_from(pool), min_size=0, max_size=2, unique=True))
    if same:
        b_other = draw(st.permutations(a_other))
    else:
        b_other = draw(st.lists(st.sampled_from(pool), min_size=0, max_size=2, unique=True))
    letters = sorted(set(a_other) | set(b_other))
    c_letters = draw(st.lists(st.sampled_from(letters), unique=True)) if letters else []
    if draw(st.booleans()):
        c_letters = c_letters + ["q"]
    c_letters = draw(st.permutations(c_letters))
    extent = {x: draw(st.integers(1, 3)) for x in letters}
    if same:
        # One tensor read under two orders of its letters: the letters it swaps share an extent.
        common = draw(st.integers(1, 3))
        extent = {x: common for x in letters}
    extent["q"] = draw(st.integers(1, 8))
    a_idx, b_idx = list(a_other) + ["q"], list(b_other) + ["q"]
    rank_a, rank_b = len(a_idx), len(b_idx)

    # Per stored tensor, the padding of each axis; per operand, a box offset inside it, or no view.
    def pads(rank):
        return draw(st.lists(st.integers(0, 2), min_size=rank, max_size=rank))

    def box(pad):
        return [draw(st.integers(0, p)) for p in pad]

    # One tensor on both sides is the shape the F12 pair dots have, so it is viewed more often.
    pad_a = pads(rank_a) if draw(st.integers(0, 3 if same else 1)) > 0 else None
    box_a = box(pad_a) if pad_a is not None else None
    if same:
        pad_b = pad_a
        # The same box, a different box of the same tensor, or (unviewed) the tensor itself.
        box_b = None if pad_a is None else (box_a if draw(st.integers(0, 2)) == 0 else box(pad_a))
    else:
        pad_b = pads(rank_b) if draw(st.booleans()) else None
        box_b = box(pad_b) if pad_b is not None else None

    # Mostly a budget well under either operand, so both are streamed; sometimes one that fits a
    # small operand whole, which falls back to the one-operand rules.
    blocks = draw(st.integers(1, max(1, extent["q"] // 3)))
    c_pf = draw(st.sampled_from([0.0, 0.5]))
    ab_pf = draw(st.sampled_from([1.0, -2.0]))
    seed = draw(st.integers(0, 2**31 - 1))
    return dict(dtype=dtype, same=same, a_idx=a_idx, b_idx=b_idx, c_idx=list(c_letters), extent=extent, pad_a=pad_a,
                box_a=box_a, pad_b=pad_b, box_b=box_b, blocks=blocks, c_pf=c_pf, ab_pf=ab_pf, seed=seed)


def _random(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _store(g, folder, name, data, dtype):
    path = os.path.join(folder, f"{name}.etn")
    x = einsums.create_zero_tensor(name, list(data.shape), dtype=dtype)
    np.asarray(x)[...] = data
    einsums.io.write(path, name, x)
    return g.declare_tensor(name, list(data.shape), dtype=dtype, backing=einsums.io.etn(path, name))


@settings(max_examples=sanitizer_examples(300), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_case())
def test_paired_reads_match_numpy(case):
    dtype, same = case["dtype"], case["same"]
    a_idx, b_idx, c_idx, extent = case["a_idx"], case["b_idx"], case["c_idx"], case["extent"]
    rng = np.random.default_rng(case["seed"])
    shape = lambda idx: [extent[x] for x in idx]  # noqa: E731

    # The stored tensors and the operands they are read through.
    def stored(idx, pad):
        dims = shape(idx) if pad is None else [n + p for n, p in zip(shape(idx), pad)]
        return _random(rng, dims, dtype)

    def operand(parent, idx, offset):
        if offset is None:
            return parent, None
        ranges = [(o, o + n) for o, n in zip(offset, shape(idx))]
        return parent[tuple(slice(lo, hi) for lo, hi in ranges)], ranges

    a_parent = stored(a_idx, case["pad_a"])
    b_parent = a_parent if same else stored(b_idx, case["pad_b"])
    a_np, a_ranges = operand(a_parent, a_idx, case["box_a"])
    b_np, b_ranges = operand(b_parent, b_idx, case["box_b"])
    c0 = _random(rng, shape(c_idx), dtype)

    folder = tempfile.mkdtemp()
    g = cg.Graph(f"pairing{next(_ctr)}")
    a_t = _store(g, folder, "A", a_parent, dtype)
    b_t = a_t if same else _store(g, folder, "B", b_parent, dtype)
    c = einsums.create_zero_tensor("C", shape(c_idx), dtype=dtype)
    np.asarray(c)[...] = c0

    spec = f"{','.join(c_idx)} <- {','.join(a_idx)} ; {','.join(b_idx)}"
    with cg.capture(g):
        a = a_t if a_ranges is None else cg.view(a_t, a_ranges)
        b = b_t if b_ranges is None else cg.view(b_t, b_ranges)
        einsums.einsum(spec, c, a, b, c_pf=case["c_pf"], ab_pf=case["ab_pf"])

    # The budget holds `blocks` positions of q of every distinct operand.
    item = _ITEMSIZE[dtype]
    one = same and a_ranges == b_ranges
    per_q = sum(int(np.prod(shape(idx[:-1]), dtype=np.int64)) * item for idx in ([a_idx] if one else [a_idx, b_idx]))
    budget = per_q * case["blocks"]
    slabs = cg.SlabStreaming()
    slabs.set_slab_budget(budget)
    pm = cg.PassManager()
    pm.add(slabs)
    pm.add(cg.Materialization())
    g.apply(pm)
    g.execute()

    # Paired exactly when both stored tensors are over the budget and what the operands span is too.
    spans = a_np.size * item + (0 if one else b_np.size * item)
    stored_over = all(t.size * item > budget for t in ([a_parent] if same else [a_parent, b_parent]))
    viewed = a_ranges is not None or b_ranges is not None
    if stored_over and spans > budget:
        text = pm.explain()
        assert slabs.num_streamed == 1, text
        if one:
            assert "one read of each block serves both operands" in text, text
            kind = "one operand"
        elif same:
            assert "another box of it is read in the same blocks beside it" in text, text
            kind = "two boxes of one tensor"
        else:
            assert "'B' is read in the same blocks beside it" in text, text
            kind = "two tensors"
        event(f"{kind} paired{' through a view' if viewed else ''}")
    else:
        event("not paired: what the operands span fits the budget")

    np_spec = f"{''.join(a_idx)},{''.join(b_idx)}->{''.join(c_idx)}"
    want = case["c_pf"] * c0 + case["ab_pf"] * np.einsum(np_spec, a_np, b_np)
    assert_close(np.asarray(c), want, dtype=dtype)
