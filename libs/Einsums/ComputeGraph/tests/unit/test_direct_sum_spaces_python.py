# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""Python mirror of DirectSumSpaces.cpp.

The C++ tests own the semantics of a direct-sum layout and of a view taken by
part name. This file asserts the bound half: ``declare_direct_sum`` and its
queries from Python, and ``cg.view`` accepting a space name per axis, mixed
with ``(lo, hi)`` ranges, with numpy slices of the same tensors as the oracle.
"""

from __future__ import annotations

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close

NOCC, NVIR, NCABS = 2, 3, 4
NOBS = NOCC + NVIR
NRI = NOBS + NCABS


def _registry():
    """ri = obs + cabs and obs = occ + vir, in a registry the case owns."""
    reg = cg.SpaceRegistry()
    for name, symbol in (("ri", "r"), ("obs", "n"), ("cabs", "c"), ("occ", "o"), ("vir", "v")):
        reg.register_space(cg.index_space(name, symbol))
    reg.declare_direct_sum("ri", [("obs", NOBS), ("cabs", NCABS)])
    reg.declare_direct_sum("obs", [("occ", NOCC), ("vir", NVIR)])
    return reg


def test_layout_queries():
    reg = _registry()
    ri, obs, cabs, vir = (reg.find(n) for n in ("ri", "obs", "cabs", "vir"))

    assert reg.direct_sum_extent(ri) == NRI
    assert reg.direct_sum_extent(cabs) is None
    assert reg.direct_sum_parts(ri) == [obs, cabs]
    assert reg.subspace_range(ri, cabs) == (NOBS, NCABS)
    assert reg.subspace_range(ri, vir) == (NOCC, NVIR)
    assert reg.subspace_range(obs, cabs) is None

    with pytest.raises(ValueError, match="different direct-sum layout"):
        reg.declare_direct_sum("ri", [("obs", NOBS), ("cabs", NCABS + 1)])


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_view_by_part_name(dtype):
    reg = _registry()
    K = einsums.create_random_tensor("K", [NRI, NRI], dtype=dtype)
    X = einsums.create_random_tensor("X", [NCABS, NVIR], dtype=dtype)
    R = einsums.create_zero_tensor("R", [NOBS, NVIR], dtype=dtype)
    S = einsums.create_zero_tensor("S", [NCABS, 2], dtype=dtype)

    g = cg.Graph("direct_sum_view")
    g.set_space_registry(reg)
    cg.annotate(K, ("ri", "ri"), graph=g)
    with cg.capture(g):
        K_oc = cg.view(K, ["obs", "cabs"])
        K_c = cg.view(K, ["cabs", (1, 3)])
        assert g.tensor_spaces(K_oc) == [reg.find("obs"), reg.find("cabs")]
        einsums.einsum("pa <- pc ; ca", R, K_oc, X)
        einsums.einsum("cr <- cr", S, K_c)
    g.execute()

    k = np.asarray(K)
    assert_close(np.asarray(R), k[:NOBS, NOBS:] @ np.asarray(X), dtype=dtype)
    assert_close(np.asarray(S), k[NOBS:, 1:3], dtype=dtype)


def test_view_by_part_name_refuses_a_layout_that_does_not_fit():
    reg = _registry()
    W = einsums.create_random_tensor("W", [NRI + 1, NRI])

    g = cg.Graph("direct_sum_misfit")
    g.set_space_registry(reg)
    cg.annotate(W, ("ri", "ri"), graph=g)
    with cg.capture(g):
        with pytest.raises(ValueError, match="totals"):
            cg.view(W, ["cabs", (-1, -1)])
