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
    keep_q = draw(st.booleans())
    if keep_q:
        c_letters = c_letters + ["q"]
    c_letters = draw(st.permutations(c_letters))
    extent = {x: draw(st.integers(1, 3)) for x in letters}
    if same:
        # One tensor read under two orders of its letters: the letters it swaps share an extent.
        common = draw(st.integers(1, 3))
        extent = {x: common for x in letters}
    extent["q"] = draw(st.integers(1, 8))
    # Mostly a budget well under either operand, so both are streamed; sometimes one that fits a
    # small operand whole, which falls back to streaming the larger.
    blocks = draw(st.integers(1, max(1, extent["q"] // 3)))
    c_pf = draw(st.sampled_from([0.0, 0.5]))
    ab_pf = draw(st.sampled_from([1.0, -2.0]))
    seed = draw(st.integers(0, 2**31 - 1))
    return dtype, same, list(a_other) + ["q"], list(b_other) + ["q"], list(c_letters), extent, blocks, c_pf, ab_pf, seed


def _random(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


@settings(max_examples=sanitizer_examples(200), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_case())
def test_paired_reads_match_numpy(case):
    dtype, same, a_idx, b_idx, c_idx, extent, blocks, c_pf, ab_pf, seed = case
    rng = np.random.default_rng(seed)
    shape = lambda idx: [extent[x] for x in idx]  # noqa: E731
    a_np = _random(rng, shape(a_idx), dtype)
    b_np = a_np if same else _random(rng, shape(b_idx), dtype)
    c0 = _random(rng, shape(c_idx), dtype)

    folder = tempfile.mkdtemp()
    g = cg.Graph(f"pairing{next(_ctr)}")
    operands = {}
    for name, idx, arr in (("A", a_idx, a_np), ("B", b_idx, b_np))[: 1 if same else 2]:
        path = os.path.join(folder, f"{name}.etn")
        x = einsums.create_zero_tensor(name, shape(idx), dtype=dtype)
        np.asarray(x)[...] = arr
        einsums.io.write(path, name, x)
        operands[name] = g.declare_tensor(name, shape(idx), dtype=dtype, backing=einsums.io.etn(path, name))
    a = operands["A"]
    b = a if same else operands["B"]
    c = einsums.create_zero_tensor("C", shape(c_idx), dtype=dtype)
    np.asarray(c)[...] = c0

    spec = f"{','.join(c_idx)} <- {','.join(a_idx)} ; {','.join(b_idx)}"
    with cg.capture(g):
        einsums.einsum(spec, c, a, b, c_pf=c_pf, ab_pf=ab_pf)

    # The budget holds `blocks` positions of q of every distinct backed tensor.
    item = _ITEMSIZE[dtype]
    per_q = sum(int(np.prod(shape(idx[:-1]), dtype=np.int64)) * item for idx in ([a_idx] if same else [a_idx, b_idx]))
    budget = per_q * blocks
    slabs = cg.SlabStreaming()
    slabs.set_slab_budget(budget)
    pm = cg.PassManager()
    pm.add(slabs)
    pm.add(cg.Materialization())
    g.apply(pm)
    g.execute()

    sizes = [a_np.size * item] if same else [a_np.size * item, b_np.size * item]
    if all(size > budget for size in sizes):
        assert slabs.num_streamed == 1, pm.explain()
        text = pm.explain()
        if same:
            assert "one read of each block serves both operands" in text, text
            event("one tensor read once a block for both slots")
        else:
            assert "is read in the same blocks beside it" in text, text
            event("two tensors read in matching blocks")
    else:
        event("an operand fits the budget")

    np_spec = f"{''.join(a_idx)},{''.join(b_idx)}->{''.join(c_idx)}"
    want = c_pf * c0 + ab_pf * np.einsum(np_spec, a_np, b_np)
    assert_close(np.asarray(c), want, dtype=dtype)
