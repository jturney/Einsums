#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""RuntimeTensor{F,D,C,Z}.borrow: a tensor over a numpy array's memory, with no copy."""

import gc
import weakref

import numpy as np
import pytest

import einsums
import einsums.graph as cg

_CLASSES = {
    np.float32: "RuntimeTensorF",
    np.float64: "RuntimeTensorD",
    np.complex64: "RuntimeTensorC",
    np.complex128: "RuntimeTensorZ",
}


def _cls(dtype):
    return getattr(einsums, _CLASSES[dtype])


def _values(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        values = values + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(values.astype(dtype))


def _address(array_like):
    return np.asarray(array_like).__array_interface__["data"][0]


@pytest.mark.parametrize("dtype", list(_CLASSES))
def test_a_borrowed_tensor_is_the_array_with_its_axes_reversed(dtype):
    source = _values((3, 4, 5), dtype)
    tensor = _cls(dtype).borrow("source", source)
    assert tuple(tensor.shape) == (5, 4, 3)
    assert _address(tensor) == _address(source)
    np.testing.assert_array_equal(np.asarray(tensor), source.T)


@pytest.mark.parametrize("dtype", list(_CLASSES))
def test_a_write_to_the_tensor_writes_the_array(dtype):
    source = np.zeros((2, 3), dtype=dtype)
    tensor = _cls(dtype).borrow("source", source)
    np.asarray(tensor)[2, 1] = 7
    assert source[1, 2] == 7


@pytest.mark.parametrize("dtype", list(_CLASSES))
def test_a_borrowed_contraction_matches_numpy_eagerly_and_captured(dtype):
    # C = A B in numpy's axes is "j,i <- k,i ; j,k" in the borrowed tensors' reversed ones.
    a = _values((4, 3), dtype, 1)
    b = _values((3, 5), dtype, 2)
    expected = a @ b
    rtol = 1e-5 if dtype in (np.float32, np.complex64) else 1e-12

    c = np.zeros((4, 5), dtype=dtype)
    cls = _cls(dtype)
    A, B, C = cls.borrow("A", a), cls.borrow("B", b), cls.borrow("C", c)
    einsums.einsum("j,i <- k,i ; j,k", C, A, B)
    np.testing.assert_allclose(c, expected, rtol=rtol)

    c[...] = 0
    g = cg.Graph("borrowed")
    with cg.capture(g):
        einsums.einsum("j,i <- k,i ; j,k", C, A, B)
    g.apply(cg.default_pass_manager())
    g.execute()
    np.testing.assert_allclose(c, expected, rtol=rtol)
    # Caller-held, so resident for the whole replay: each array once.
    assert g.last_run().resident_bytes == a.nbytes + b.nbytes + c.nbytes


def test_a_graph_that_captured_a_borrowed_tensor_keeps_the_array_alive():
    a = _values((6, 6), np.float64, 3)
    b = _values((6, 6), np.float64, 4)
    c = np.zeros((6, 6))
    expected = a @ b
    alive = weakref.ref(a)

    A = einsums.RuntimeTensorD.borrow("A", a)
    B = einsums.RuntimeTensorD.borrow("B", b)
    C = einsums.RuntimeTensorD.borrow("C", c)
    g = cg.Graph("keeps")
    with cg.capture(g):
        einsums.einsum("j,i <- k,i ; j,k", C, A, B)
    del A, a
    gc.collect()
    assert alive() is not None

    g.execute()
    np.testing.assert_allclose(c, expected, rtol=1e-12)

    del g
    gc.collect()
    assert alive() is None


def test_the_tensor_alone_keeps_the_array_alive():
    a = _values((5,), np.float64)
    alive = weakref.ref(a)
    tensor = einsums.RuntimeTensorD.borrow("a", a)
    del a
    gc.collect()
    assert alive() is not None
    np.testing.assert_array_equal(np.asarray(tensor), alive())
    del tensor
    gc.collect()
    assert alive() is None


def test_a_borrow_refuses_what_it_would_have_to_copy_or_convert():
    base = np.zeros((4, 6))
    with pytest.raises(TypeError, match="format"):
        einsums.RuntimeTensorD.borrow("x", base.astype(np.float32))
    with pytest.raises(TypeError, match="format"):
        einsums.RuntimeTensorZ.borrow("x", base)
    with pytest.raises(ValueError, match="C-contiguous"):
        einsums.RuntimeTensorD.borrow("x", base[:, ::2])
    with pytest.raises(ValueError, match="C-contiguous"):
        einsums.RuntimeTensorD.borrow("x", np.asfortranarray(base))
    read_only = base.copy()
    read_only.setflags(write=False)
    with pytest.raises(ValueError, match="read-only"):
        einsums.RuntimeTensorD.borrow("x", read_only)
    with pytest.raises(TypeError, match="buffer"):
        einsums.RuntimeTensorD.borrow("x", [1.0, 2.0])


def test_a_borrow_accepts_any_buffer_and_empty_or_scalar_arrays():
    raw = bytearray(np.arange(6, dtype=np.float64).tobytes())
    tensor = einsums.RuntimeTensorD.borrow("raw", memoryview(raw).cast("d", (2, 3)))
    assert tuple(tensor.shape) == (3, 2)
    np.asarray(tensor)[0, 1] = 42.0
    assert np.frombuffer(raw, dtype=np.float64)[3] == 42.0

    assert tuple(einsums.RuntimeTensorD.borrow("empty", np.zeros((0, 3))).shape) == (3, 0)
    assert einsums.RuntimeTensorD.borrow("scalar", np.array(2.5)).rank() == 0
