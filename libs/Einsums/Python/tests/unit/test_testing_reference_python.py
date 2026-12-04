#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------
"""einsums.testing.reference_einsum and assert_close_to: comparison against the oracle's own bound."""

from types import SimpleNamespace

import numpy as np
import pytest

from einsums.testing import Reference, assert_close_to, reference_bound, reference_einsum

# x . y = 1 + 3e-8 - 1 with every y one. Summed left to right in float32, 1 + 3e-8 rounds to 1 and the
# sum comes to exactly 0: correct float32 arithmetic, and a 100% relative error against the true 3e-8.
X = np.array([1.0, 3e-8, -1.0], dtype=np.float32)
Y = np.ones(3, dtype=np.float32)


def _left_to_right(count):
    s = np.float32(0.0)
    for k in range(count):
        s = np.float32(s + X[k] * Y[k])
    return np.array([s], dtype=np.float32)


def test_a_sum_that_cancels_is_held_to_its_terms():
    ref = reference_einsum("i,i->", X, Y)
    got = _left_to_right(3)
    assert got[0] == 0.0
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(got[0], ref.value, rtol=0.5)
    assert_close_to(got, ref)


def test_a_dropped_term_is_far_outside_the_bound():
    ref = reference_einsum("i,i->", X, Y)
    with pytest.raises(AssertionError, match="outside the reference's rounding bound"):
        assert_close_to(_left_to_right(2), ref)


def test_the_bound_is_the_tested_dtypes():
    ref = reference_einsum("i,i->i", np.array([1.0 / 3.0]), np.array([1.0]))
    rounded = np.float32(1.0 / 3.0)
    assert_close_to(np.array([rounded], dtype=np.float32), ref)
    with pytest.raises(AssertionError):
        assert_close_to(np.array([rounded], dtype=np.float64), ref)
    assert reference_bound(np.float32, 1, 1.0) > reference_bound(np.float64, 1, 1.0)
    assert reference_bound(np.complex64, 1, 1.0) > reference_bound(np.float32, 1, 1.0)


def test_a_chain_carries_magnitudes_and_adds_term_counts():
    rng = np.random.default_rng(7)
    n = 5
    A, B = rng.uniform(-1, 1, (n, n)), rng.uniform(-1, 1, (n, n))
    first = reference_einsum("ik,kj->ij", A, B)
    ref = reference_einsum("ik,kj->ij", first, B)
    np.testing.assert_allclose(ref.value, A @ B @ B, rtol=1e-14)
    np.testing.assert_allclose(ref.magnitude, np.abs(A) @ np.abs(B) @ np.abs(B), rtol=1e-14)
    assert first.terms == n + 1
    assert ref.terms == (n + 1) + n + 1


def test_prefactors_start_and_conjugation():
    rng = np.random.default_rng(11)
    A = rng.uniform(-1, 1, (3, 4)) + 1j * rng.uniform(-1, 1, (3, 4))
    B = rng.uniform(-1, 1, (4, 2)) + 1j * rng.uniform(-1, 1, (4, 2))
    C0 = rng.uniform(-1, 1, (3, 2)) + 1j * rng.uniform(-1, 1, (3, 2))
    ref = reference_einsum("ik,kj->ij", A, B, c_pf=-2.0, start=C0, ab_pf=0.5j, conj=[True, False])
    np.testing.assert_allclose(ref.value, -2.0 * C0 + 0.5j * (np.conj(A) @ B), rtol=1e-14)
    np.testing.assert_allclose(ref.magnitude, 2.0 * np.abs(C0) + 0.5 * (np.abs(A) @ np.abs(B)), rtol=1e-14)


def test_more_than_two_operands_count_their_extra_products():
    a, b, c = np.ones(4), np.ones(4), np.ones(4)
    assert reference_einsum("i,i,i->", a, b, c).terms == 4 + 1 + 1


def test_shapes_must_agree_and_a_scalar_matches_one_element():
    ref = reference_einsum("ik,kj->ij", np.ones((2, 3)), np.ones((3, 4)))
    with pytest.raises(AssertionError, match="shape"):
        assert_close_to(np.zeros((4, 2)), ref)
    assert_close_to(np.array([0.0], dtype=np.float32), reference_einsum("i,i->", X, Y))


def test_a_graphs_approximation_records_widen_the_bound():
    ref = reference_einsum("i,i->i", np.array([2.0]), np.array([1.0]))
    lossy = np.array([2.0 * (1 + 1e-6)])
    with pytest.raises(AssertionError):
        assert_close_to(lossy, ref)
    graph = SimpleNamespace(approximation_tolerance=lambda output: SimpleNamespace(relative=1e-5, absolute=0.0))
    assert_close_to(lossy, ref, graph=graph)


def test_the_chain_that_failed_a_relative_tolerance_meets_its_bound():
    # The ExecutorBuilder arena test's A B^4, which missed rtol 1e-10 one draw in about four hundred.
    n = 24
    for seed in range(200):
        rng = np.random.default_rng(seed)
        A, B = rng.uniform(-1, 1, (n, n)), rng.uniform(-1, 1, (n, n))
        ref = A
        for _ in range(4):
            ref = reference_einsum("ik,kj->ij", ref, B)
        assert_close_to(A @ B @ B @ B @ B, ref)


def test_a_reference_is_a_plain_record():
    ref = reference_einsum("i->i", np.array([-3.0]))
    assert isinstance(ref, Reference)
    assert ref.magnitude[0] == 3.0
