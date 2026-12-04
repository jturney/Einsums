#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""Shared helpers for einsums Python tests.

Pure-Python module: importing ``einsums.testing`` must NOT trigger the
compiled ``einsums._core`` extension to load. Anything in here that
needs a runtime tensor must take it as an argument; the module itself
holds only constants and stateless functions.

Typical usage::

    import numpy as np
    import pytest
    import einsums
    from einsums.testing import ALL_DTYPES, REAL_DTYPES, assert_close

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_axpy_eager(dtype):
        X = einsums.create_random_tensor("X", [4, 3], dtype=dtype)
        Y = einsums.create_random_tensor("Y", [4, 3], dtype=dtype)
        expected = np.asarray(Y) + 2.0 * np.asarray(X)
        einsums.linalg.axpy(2.0, X, Y)
        assert_close(Y, expected)   # dtype inferred from Y / expected
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


REAL_DTYPES: list[str] = ["float32", "float64"]
COMPLEX_DTYPES: list[str] = ["complex64", "complex128"]
ALL_DTYPES: list[str] = REAL_DTYPES + COMPLEX_DTYPES

# Dtypes whose mantissa keeps integer-valued contractions exact at the sizes the
# differential fuzzers use (see :func:`integer_data` / :func:`assert_exact`).
# float32/complex64 are excluded: their 24-bit mantissa (2**24) is too small once
# extents grow, so a large-but-valid contraction would round and break exactness.
EXACT_DTYPES: list[str] = ["float64", "complex128"]

# Prefactors that keep an integer-valued contraction integer-valued (no 0.5 or
# fractional/complex scales). Covers no-accumulate (0), plain add (1), and a
# sign-and-scale (-2) so the accumulate/sign structure is still exercised.
EXACT_PREFACTORS: list[float] = [0.0, 1.0, -2.0]


# Default rtol/atol per dtype. Picked to match the values that test files
# were already passing by hand: f32/c64 paths lose precision through BLAS,
# f64/c128 paths should be near machine precision. Tests with looser
# expected accuracy (eigenvalue ordering, matrix inverse reconstruction)
# override via explicit rtol=/atol= kwargs.
#
# Every dtype carries a non-zero atol, including the 64-bit ones, which used to
# sit at exactly 0. A relative tolerance alone says nothing useful about an
# element that cancelled toward zero: its true value is small, so ordinary
# last-bit noise at the *operand* scale becomes an unbounded *relative* error.
# A result of -3.1e-4 sitting among neighbours of ~1e1 has lost four decimal
# digits to cancellation, and comparing it at rtol with no floor is asking two
# different summation orders to agree far past what either one knows.
#
# That is not hypothetical: it made PassElementWiseFusion's axpby test fail
# roughly one run in fourteen hundred, on whichever CI leg drew the unlucky
# random input. The two sides there differ by at most 2.8e-14 absolute (about
# four ULP at that magnitude), and at most 5.3e-15 on the elements that actually
# broke rtol, so 1e-13 clears it with room while staying an order of magnitude
# under the smallest error any of these tests exists to catch.
#
# The atol is rtol/10 for every dtype, which is the ratio f32/c64 already used.
# It only takes effect where |expected| < atol/rtol, i.e. below 0.1 - above that
# the relative term dominates and nothing is relaxed.
_TOLERANCES: dict[str, tuple[float, float]] = {
    "float32":    (1e-5, 1e-6),
    "float64":    (1e-12, 1e-13),
    "complex64":  (1e-5, 1e-6),
    "complex128": (1e-12, 1e-13),
}


def tolerance_for(dtype: str) -> tuple[float, float]:
    """Return the default tolerance for a dtype.

    :param dtype: A dtype name from :data:`ALL_DTYPES`.
    :returns: The ``(rtol, atol)`` pair used as the default tolerance for that dtype.
    :raises KeyError: If ``dtype`` is not a known name.
    """
    return _TOLERANCES[dtype]


# f32 and c64 share single-precision mantissa width; f64 and c128 share
# double. The tolerance only cares about the mantissa, so two tiers are
# enough — complex-ness is tracked separately to pick the right key.
_PRECISION_TIER: dict[np.dtype, int] = {
    np.dtype(np.float32):    0,
    np.dtype(np.complex64):  0,
    np.dtype(np.float64):    1,
    np.dtype(np.complex128): 1,
}
_COMPLEX_DTYPES_NP: frozenset[np.dtype] = frozenset(
    {np.dtype(np.complex64), np.dtype(np.complex128)}
)


def _infer_dtype(actual: np.ndarray, expected: np.ndarray) -> str | None:
    """Choose a tolerance dtype key from two arrays.

    The less precise of the two tiers wins. That is where rounding was
    introduced, so its looser tolerance is the correct one to apply.

    :param actual: The array produced by the code under test.
    :param expected: The reference array to compare against.
    :returns: A dtype name from :data:`ALL_DTYPES`, or ``None`` when neither
        array has a known float or complex dtype. A ``None`` result tells the
        caller to fall back to numpy's own defaults.
    """
    ta = _PRECISION_TIER.get(actual.dtype)
    te = _PRECISION_TIER.get(expected.dtype)
    if ta is None and te is None:
        return None
    tier = min(t for t in (ta, te) if t is not None)
    is_complex = actual.dtype in _COMPLEX_DTYPES_NP or expected.dtype in _COMPLEX_DTYPES_NP
    if tier == 0:
        return "complex64" if is_complex else "float32"
    return "complex128" if is_complex else "float64"


def tolerance_for_graph(
    graph: Any,
    output: str = "",
    *,
    dtype: str | None = None,
) -> tuple[float, float]:
    """Return the ``(rtol, atol)`` a graph's approximation records call for.

    A graph that has had no lossy pass applied to it carries no records, and this
    is the dtype default unchanged: exact mode, which is what every differential
    test did before lossy passes existed. A graph that HAS been approximated
    reports what it cost, and the comparison widens by exactly that.

    The composition itself is not done here. ``graph.approximation_tolerance``
    already walks the records and composes them, and composition is arithmetic
    with a correctness argument behind it (a relative bound does not compose by
    addition); a second implementation of that rule in the test layer would be a
    second thing to keep right.

    The two sources of error are ADDED rather than maxed. Floating-point rounding
    and a deliberate approximation are both present in the result, so the bound
    that holds is their sum. In practice one dominates and the difference is
    invisible, which is precisely why picking the wrong one would go unnoticed
    until it mattered.

    :param graph: A ``einsums.graph.Graph``. Anything without an
        ``approximation_tolerance`` method is treated as carrying no records, so
        a caller may pass ``None``.
    :param output: The manifest name to ask about, or ``""`` for the graph-wide
        worst case, which counts every record whatever it names.
    :param dtype: A dtype name from :data:`ALL_DTYPES` giving the floating-point
        baseline. ``None`` uses a generic ``(1e-7, 0.0)``.
    :returns: The ``(rtol, atol)`` pair to compare with.
    """
    rtol, atol = tolerance_for(dtype) if dtype is not None else (1e-7, 0.0)
    reader = getattr(graph, "approximation_tolerance", None)
    if reader is None:
        return rtol, atol
    widened = reader(output)
    return rtol + widened.relative, atol + widened.absolute


def assert_close(
    actual: Any,
    expected: Any,
    *,
    dtype: str | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    graph: Any = None,
    output: str = "",
) -> None:
    """Compare two arrays with dtype-aware tolerance defaults.

    This wraps :func:`numpy.testing.assert_allclose`. Both arguments pass
    through :func:`numpy.asarray`, so ``actual`` may be an einsums tensor or
    any array-like object and test bodies do not have to convert it. When
    ``dtype`` is not given it is inferred from the two arrays, and the less
    precise of the two sets the tolerance.

    :param actual: The value produced by the code under test.
    :param expected: The reference value to compare against.
    :param dtype: A dtype name from :data:`ALL_DTYPES` that selects the
        default tolerance. Inferred from the inputs when ``None``.
    :param rtol: Relative tolerance. Overrides the dtype default when given.
    :param atol: Absolute tolerance. Overrides the dtype default when given.
    :param graph: A graph whose approximation records widen the tolerance. A
        graph with no records changes nothing, which is exact mode and the
        behavior of every call that does not pass one. An explicit ``rtol`` or
        ``atol`` is a floor rather than a ceiling: it replaces the dtype default
        and is then widened by the records, because a caller asking for a tighter
        comparison than the arithmetic can deliver wants the assertion, not a
        failure they have to go and diagnose.
    :param output: The manifest name the comparison is about, when ``graph`` is
        given. ``""`` takes the graph-wide worst case.
    :raises AssertionError: If the arrays are not equal within tolerance.
    """
    a = np.asarray(actual)
    e = np.asarray(expected)
    if dtype is None:
        dtype = _infer_dtype(a, e)
    if dtype is not None:
        default_rtol, default_atol = tolerance_for(dtype)
        if rtol is None:
            rtol = default_rtol
        if atol is None:
            atol = default_atol
    if rtol is None:
        rtol = 1e-7
    if atol is None:
        atol = 0.0
    if graph is not None:
        reader = getattr(graph, "approximation_tolerance", None)
        if reader is not None:
            widened = reader(output)
            rtol += widened.relative
            atol += widened.absolute
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol)


def integer_data(shape: Any, dtype: str, rng: Any, radius: int = 4) -> np.ndarray:
    """Integer-valued sample data for exact (rounding-free) differential tests.

    Draws integers in ``[-radius, radius]`` (complex dtypes get an integer real
    part and an integer imaginary part) as the requested floating dtype. A
    contraction over such data is bit-exact in float64/complex128 as long as no
    intermediate magnitude exceeds ``2**53``, so the result can be compared with
    :func:`assert_exact` instead of a tolerance -- turning a dropped axis or a
    transposed tail block into a guaranteed mismatch rather than a small error a
    relative tolerance can hide. This mirrors the integer-dtype battery in
    numpy's own einsum tests, which einsums cannot use directly (it has no
    integer tensor dtype).

    :param shape: The output shape (any iterable of non-negative ints).
    :param dtype: A floating dtype name from :data:`EXACT_DTYPES`.
    :param rng: A :class:`numpy.random.Generator`.
    :param radius: Values are drawn from ``[-radius, radius]`` inclusive.
    :returns: A :class:`numpy.ndarray` of ``dtype`` holding integer values.
    """
    dt = np.dtype(dtype)
    sz = tuple(shape)

    def ints() -> np.ndarray:
        return rng.integers(-radius, radius + 1, size=sz).astype(np.float64)

    if dt.kind == "c":
        return (ints() + 1j * ints()).astype(dt)
    return ints().astype(dt)


def assert_exact(actual: Any, expected: Any) -> None:
    """Assert two integer-valued arrays are bit-for-bit equal.

    For use with :func:`integer_data`. First verifies ``expected`` is
    integer-valued: if a contraction ever overflowed the ``2**53`` exact-integer
    range the reference would carry a fractional part, so this raises a clear
    design error (reduce the :func:`integer_data` ``radius`` or the extents)
    instead of a misleading value mismatch. Otherwise asserts exact equality,
    which every kernel accumulation order must satisfy for rounding-free integer
    inputs.

    :param actual: The value produced by the code under test (array-like or an
        einsums tensor; passed through :func:`numpy.asarray`).
    :param expected: The reference value to compare against.
    :raises AssertionError: If ``expected`` is not integer-valued, or if the two
        arrays are not exactly equal.
    """
    a = np.asarray(actual)
    e = np.asarray(expected)
    rounded = np.rint(e.real)
    if np.iscomplexobj(e):
        rounded = rounded + 1j * np.rint(e.imag)
    if not np.array_equal(e, rounded):
        raise AssertionError(
            "assert_exact: reference is not integer-valued -- the contraction exceeded the "
            "2**53 exact range; reduce the integer_data radius or the extents"
        )
    np.testing.assert_array_equal(a, e)


def ordered_extremum(op: str, a: Any, b: Any) -> np.ndarray:
    """Elementwise maximum or minimum with NaN propagated and the signed zeros ordered.

    This is einsums' contract for ``maximum``, ``minimum`` and every fold built
    on them: a NaN in either operand is the result, and of +0 and -0 the maximum
    is +0 and the minimum is -0, in either operand order. ``numpy.maximum``
    agrees on the NaN rule but leaves a zero tie to the platform (on x86-64 Linux
    it returns the second operand, on Apple silicon the ordered zero), so it
    cannot be the oracle for the sign of a zero.

    :param op: ``"max"`` or ``"min"``.
    :param a: First operand (array-like).
    :param b: Second operand, the same shape as ``a`` or broadcastable to it.
    :return: The extremum, in ``numpy.result_type(a, b)``.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if op not in ("max", "min"):
        raise ValueError(f"ordered_extremum: op must be 'max' or 'min', not {op!r}")
    with np.errstate(invalid="ignore"):
        out = np.maximum(a, b) if op == "max" else np.minimum(a, b)
    tie = (a == 0) & (b == 0)
    if np.any(tie):
        both_negative = np.signbit(a) & np.signbit(b)
        either_negative = np.signbit(a) | np.signbit(b)
        negative = both_negative if op == "max" else either_negative
        out = np.where(tie, np.where(negative, -0.0, 0.0).astype(out.dtype), out)
    return out


def ordered_extremum_accumulate(op: str, x: Any, axis: int) -> np.ndarray:
    """Running maximum or minimum along ``axis``, folded with :func:`ordered_extremum`.

    The oracle for an inclusive, forward ``max``/``min`` scan; build exclusive or
    reversed scans from it by shifting and flipping, as for ``numpy.cumsum``.

    :param op: ``"max"`` or ``"min"``.
    :param x: The array to scan.
    :param axis: The axis to scan along.
    :return: An array of ``x``'s shape and dtype.
    """
    y = np.moveaxis(np.array(x, copy=True), axis, 0)
    for i in range(1, y.shape[0]):
        y[i] = ordered_extremum(op, y[i - 1], y[i])
    return np.moveaxis(y, 0, axis)


def ordered_extremum_reduce(op: str, x: Any, axes: Any) -> np.ndarray:
    """Maximum or minimum over ``axes``, folded with :func:`ordered_extremum`.

    :param op: ``"max"`` or ``"min"``.
    :param x: The array to reduce. Every reduced axis must have a nonzero extent.
    :param axes: The axes to reduce, as an int or a sequence; empty reduces nothing.
    :return: ``x`` with the reduced axes removed, in ``x``'s dtype.
    """
    x = np.asarray(x)
    axes = (axes,) if isinstance(axes, (int, np.integer)) else tuple(axes)
    axes = tuple(sorted(a % x.ndim for a in axes))
    if not axes:
        return x.copy()
    kept = [a for a in range(x.ndim) if a not in axes]
    y = np.transpose(x, axes + tuple(kept)).reshape((-1,) + tuple(x.shape[a] for a in kept))
    out = y[0].copy()
    for i in range(1, y.shape[0]):
        out = ordered_extremum(op, out, y[i])
    return np.asarray(out, dtype=x.dtype)


# ---------------------------------------------------------------------------
# Comparison against an oracle's own rounding bound
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """An oracle's value together with the rounding bound a correct computation of it must meet.

    A computed sum of K terms is within about ``K u sum|term|`` of the exact sum, whatever order it
    was added in, where ``u`` is the unit roundoff of the arithmetic. An element whose terms cancel
    is therefore only as accurate as its terms are large, which a tolerance relative to the result
    cannot express. This carries, per element, the magnitude of the terms that went into it and the
    number of roundings along the way; :func:`assert_close_to` turns them into the bound for the
    dtype under test. The C++ twin is ``einsums::testing::ReferenceResult``.

    :ivar value: The reference values, in float64 or complex128.
    :ivar magnitude: The magnitude of the terms summed into each element (float64, same shape).
    :ivar terms: The number of roundings along the whole computation, per element.
    """

    value: np.ndarray
    magnitude: np.ndarray
    terms: int


def _parts(operand: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """An operand as (wide value, magnitude, terms): a Reference's own, or a plain array, exact."""
    if isinstance(operand, Reference):
        return operand.value, operand.magnitude, operand.terms
    array = np.asarray(operand)
    wide = array.astype(np.complex128 if np.iscomplexobj(array) else np.float64)
    return wide, np.abs(wide), 0


def reference_einsum(
    subscripts: str,
    *operands: Any,
    c_pf: complex = 0.0,
    start: Any = None,
    ab_pf: complex = 1.0,
    conj: Sequence[bool] | None = None,
) -> Reference:
    """``c_pf * start + ab_pf * einsum(subscripts, *operands)``, returned with its rounding bound.

    The value is formed by :func:`numpy.einsum` in float64 or complex128, so the oracle's own
    rounding is negligible next to a float32 computation's. Operands and ``start`` may be arrays,
    einsums tensors, or earlier :class:`Reference` results, whose magnitudes and term counts then
    carry through the chain.

    :param subscripts: numpy einsum subscripts with an explicit output, e.g. ``"ik,kj->ij"``.
    :param operands: The inputs, one per comma-separated operand in ``subscripts``.
    :param c_pf: The prefactor on ``start``; ``start`` is ignored when it is zero.
    :param start: The destination's value before the call.
    :param ab_pf: The prefactor on the contraction.
    :param conj: Per operand, whether it is conjugated.
    :returns: The :class:`Reference` to compare against with :func:`assert_close_to`.
    :raises ValueError: If ``subscripts`` has no ``->`` or its operand count does not match.
    """
    if "->" not in subscripts:
        raise ValueError(f"reference_einsum: '{subscripts}' needs an explicit '->' output")
    inputs, output = subscripts.replace(" ", "").split("->")
    letters = inputs.split(",")
    if len(letters) != len(operands):
        raise ValueError(f"reference_einsum: '{subscripts}' names {len(letters)} operands but {len(operands)} were given")
    conj = list(conj) if conj is not None else [False] * len(operands)

    parts = [_parts(op) for op in operands]
    values = [np.conj(v) if c else v for (v, _, _), c in zip(parts, conj)]
    value = ab_pf * np.einsum(subscripts, *values)
    magnitude = abs(ab_pf) * np.einsum(subscripts, *[m for _, m, _ in parts])

    # Products summed into each element: the product of the extents of every summed letter.
    extent: dict[str, int] = {}
    for names, (v, _, _) in zip(letters, parts):
        extent.update(zip(names, v.shape))
    summed = 1
    for name in set("".join(letters)) - set(output):
        summed *= extent[name]
    # A K-term sum of two-factor products rounds about K times, products included; each factor beyond
    # the second rounds once more per term, and storing the result rounds once. For two operands
    # this is the C++ count, K + 1.
    terms = sum(t for _, _, t in parts) + summed + max(len(operands) - 2, 0) + 1

    if c_pf != 0 and start is not None:
        start_value, start_magnitude, start_terms = _parts(start)
        value = c_pf * start_value + value
        magnitude = abs(c_pf) * start_magnitude + magnitude
        terms += start_terms
    return Reference(np.asarray(value), np.asarray(magnitude, dtype=np.float64), terms)


def reference_bound(dtype: Any, terms: int, magnitude: Any) -> np.ndarray:
    """The most a correct computation in ``dtype`` may differ from a reference element.

    ``c (K + 2) u M``: the rounding of a K-term sum in ``dtype``, of the oracle's own sum, and of
    storing the result, with ``u`` the unit roundoff of ``dtype``. ``c`` is 2 for real dtypes and 4
    for complex ones, whose multiply-add rounds more. The smallest normal number per rounding keeps
    an element whose terms underflow from demanding exactness. Matches the C++ ``reference_bound``.

    :param dtype: The dtype the computation under test produced.
    :param terms: :attr:`Reference.terms`.
    :param magnitude: :attr:`Reference.magnitude`, or one element of it.
    :returns: The bound, shaped like ``magnitude``.
    """
    finfo = np.finfo(np.dtype(dtype))
    c = 4.0 if np.issubdtype(np.dtype(dtype), np.complexfloating) else 2.0
    rounds = float(terms) + 2.0
    return c * rounds * (float(finfo.eps) / 2.0) * np.asarray(magnitude) + rounds * float(finfo.tiny)


def assert_close_to(actual: Any, reference: Reference, *, graph: Any = None, output: str = "") -> None:
    """Assert ``actual`` matches ``reference`` within the bound each element's terms allow.

    The bound is :func:`reference_bound` for ``actual``'s dtype, so one reference serves every
    dtype. A graph whose approximation records say it was computed lossily widens the bound by
    exactly what those records report, as :func:`tolerance_for_graph` does for :func:`assert_close`.

    :param actual: The value produced by the code under test; anything :func:`numpy.asarray` takes.
    :param reference: The result of :func:`reference_einsum`.
    :param graph: A graph whose approximation records widen the bound, or ``None``.
    :param output: The manifest name the comparison is about, when ``graph`` is given.
    :raises AssertionError: If the shapes differ or any element is outside its bound, naming the
        first such element.
    """
    got = np.asarray(actual)
    want = reference.value
    if got.size == 1 and want.size == 1:
        got, want = got.reshape(()), want.reshape(())
    if got.shape != want.shape:
        raise AssertionError(f"got shape {got.shape} but the reference has {want.shape}")
    bound = reference_bound(got.dtype, reference.terms, reference.magnitude.reshape(want.shape))
    reader = getattr(graph, "approximation_tolerance", None) if graph is not None else None
    if reader is not None:
        widened = reader(output)
        bound = bound + widened.relative * np.abs(want) + widened.absolute
    error = np.abs(got.astype(want.dtype) - want)
    outside = ~(error <= bound)  # written this way round so a NaN on either side fails
    if np.any(outside):
        first = np.unravel_index(int(np.argmax(outside)), outside.shape) if outside.ndim else ()
        raise AssertionError(
            f"{int(outside.sum())} of {outside.size} elements outside the reference's rounding bound; the first is at "
            f"{tuple(int(i) for i in first)}: got {got[first]} want {want[first]}, |diff| {error[first]:.3e} > bound "
            f"{bound[first]:.3e} ({reference.terms} roundings over terms of total magnitude {reference.magnitude.reshape(want.shape)[first]:.3e})"
        )


__all__ = [
    "REAL_DTYPES",
    "COMPLEX_DTYPES",
    "ALL_DTYPES",
    "EXACT_DTYPES",
    "EXACT_PREFACTORS",
    "tolerance_for",
    "assert_close",
    "integer_data",
    "assert_exact",
    "ordered_extremum",
    "ordered_extremum_accumulate",
    "ordered_extremum_reduce",
    "Reference",
    "reference_einsum",
    "reference_bound",
    "assert_close_to",
]
