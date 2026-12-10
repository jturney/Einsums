#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""A ``.etn`` entry as the storage behind a tensor a graph reads but never holds.

``cg.annotate(tensor, backing=einsums.io.etn(path, entry))`` on a tensor
declared on the graph. Every replay fills it from the file; the expected
values come from numpy over what was written. With ``write=True`` the graph
produces the tensor and the entry receives it, checked by reading the file
back.
"""

import os
import tempfile

import numpy as np
import pytest

import einsums
import einsums.graph as cg
from einsums.testing import ALL_DTYPES, assert_close


@pytest.fixture
def etn_path():
    fd, path = tempfile.mkstemp(suffix=".etn", prefix="einsums_backing_")
    os.close(fd)
    os.remove(path)
    yield path
    if os.path.exists(path):
        os.remove(path)


def _filled(name, shape, dtype, scale):
    values = scale * (np.arange(int(np.prod(shape)), dtype=np.float64) % 17 - 8.0).reshape(shape)
    if np.dtype(dtype).kind == "c":
        values = values - 0.25j * values
    tensor = einsums.create_zero_tensor(name, list(shape), dtype=dtype)
    np.asarray(tensor, copy=False)[:] = values.astype(dtype)
    return tensor


def _product_graph(path, dtype, A, C):
    """C[i,j] = A[i,k] B[k,j], with B declared on the graph and backed by the file."""
    g = cg.Graph("backed_product")
    B = g.declare_tensor("B", [4, 3], dtype=dtype)
    cg.annotate(B, tag="eri", backing=einsums.io.etn(path, "B"), graph=g)
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, A, B)
    return g, B


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_backed_tensor_replays_against_numpy(etn_path, dtype):
    b = _filled("B", (4, 3), dtype, 0.5)
    einsums.io.write(etn_path, "B", b)
    A = _filled("A", (5, 4), dtype, 0.25)
    C = einsums.create_zero_tensor("C", [5, 3], dtype=dtype)

    g, B = _product_graph(etn_path, dtype, A, C)
    assert g.tensor_backing(B).kind == "tensor_io.etn"
    assert g.tensor_tag(B).name == "eri"

    g.apply(cg.default_pass_manager())
    g.execute()
    expected = np.asarray(A, copy=False) @ np.asarray(b, copy=False)
    assert_close(np.asarray(C, copy=False), expected, dtype=dtype)


def test_saved_graph_keeps_the_backing(etn_path, tmp_path):
    b = _filled("B", (4, 3), "float64", 0.5)
    einsums.io.write(etn_path, "B", b)
    A = _filled("A", (5, 4), "float64", 0.25)
    C = einsums.create_zero_tensor("C", [5, 3], dtype="float64")
    g, _ = _product_graph(etn_path, "float64", A, C)

    saved = str(tmp_path / "backed.eig.json")
    cg.save_graph(g, saved)
    loaded = cg.load_graph(saved)

    A2 = _filled("A2", (5, 4), "float64", 0.25)
    C2 = einsums.create_zero_tensor("C2", [5, 3], dtype="float64")
    cg.bind(loaded, {"A": A2, "C": C2})
    loaded.apply(cg.default_pass_manager())
    loaded.execute()
    expected = np.asarray(A2, copy=False) @ np.asarray(b, copy=False)
    assert_close(np.asarray(C2, copy=False), expected, dtype="float64")


def test_a_process_that_only_loads_finds_the_kind(etn_path, tmp_path):
    """The .etn kind registers itself at start-up, not on first use of einsums.io.etn.

    A process that loads a saved graph and never builds a backing itself is the
    case a lazily registered kind would fail, so it runs in a fresh interpreter.
    """
    import subprocess
    import sys

    einsums.io.write(etn_path, "B", _filled("B", (4, 3), "float64", 0.5))
    A = _filled("A", (5, 4), "float64", 0.25)
    C = einsums.create_zero_tensor("C", [5, 3], dtype="float64")
    g, _ = _product_graph(etn_path, "float64", A, C)
    saved = str(tmp_path / "backed.eig.json")
    cg.save_graph(g, saved)

    script = (
        "import einsums.graph as cg\n"
        f"g = cg.load_graph({saved!r})\n"
        "print('loaded')\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr
    assert "loaded" in result.stdout


def test_a_tensor_the_caller_holds_cannot_be_backed(etn_path):
    einsums.io.write(etn_path, "B", _filled("B", (4, 3), "float64", 0.5))
    g = cg.Graph("held")
    held = einsums.create_zero_tensor("B", [4, 3], dtype="float64")
    with pytest.raises(ValueError, match="already allocated"):
        cg.annotate(held, backing=einsums.io.etn(etn_path, "B"), graph=g)


def test_annotate_needs_something_to_say():
    with pytest.raises(TypeError, match="spaces=, tag=, backing="):
        cg.annotate(einsums.create_zero_tensor("X", [2], dtype="float64"), graph=cg.Graph("empty"))


def _read_back(path, entry, shape, dtype):
    out = einsums.create_zero_tensor(entry, list(shape), dtype=dtype)
    einsums.io.read(path, entry, out)
    return np.asarray(out, copy=False).copy()


def _producer_graph(path, dtype, A, B, name="produce"):
    """T[i,j] = A[i,k] B[k,j] into a tensor declared on the graph and backed for writing."""
    g = cg.Graph(name)
    T = g.declare_tensor("T", [A.shape[0], B.shape[1]], dtype=dtype)
    cg.annotate(T, backing=einsums.io.etn(path, "T", write=True), graph=g)
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", T, A, B)
    return g, T


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_a_backing_can_be_given_at_declaration(etn_path, dtype):
    b = _filled("B", (4, 3), dtype, 0.5)
    einsums.io.write(etn_path, "B", b)
    A = _filled("A", (5, 4), dtype, 0.25)

    g = cg.Graph("declared_backings")
    B = g.declare_tensor("B", [4, 3], dtype=dtype, backing=einsums.io.etn(etn_path, "B"))
    T = g.declare_tensor("T", [5, 3], dtype=dtype, backing=einsums.io.etn(etn_path, "T", write=True))
    assert not g.tensor_backing(B).write
    assert g.tensor_backing(T).write
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", T, A, B)

    g.apply(cg.default_pass_manager())
    g.execute()
    expected = np.asarray(A, copy=False) @ np.asarray(b, copy=False)
    assert_close(_read_back(etn_path, "T", (5, 3), dtype), expected, dtype=dtype)


def test_a_backing_refused_at_declaration_declares_nothing(etn_path):
    einsums.io.write(etn_path, "B", _filled("B", (4, 3), "float64", 0.5))
    g = cg.Graph("refused")
    with pytest.raises(ValueError, match=r"the tensor is \[3,4\] and the storage holds \[4,3\]"):
        g.declare_tensor("B", [3, 4], dtype="float64", backing=einsums.io.etn(etn_path, "B"))
    with pytest.raises(ValueError, match="declared as an intermediate"):
        g.declare_tensor("B", [4, 3], True, dtype="float64", backing=einsums.io.etn(etn_path, "B"))
    assert g.num_tensors() == 0


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_a_write_backed_tensor_is_stored_to_its_entry(etn_path, dtype):
    A = _filled("A", (5, 4), dtype, 0.25)
    B = _filled("B", (4, 3), dtype, 0.5)
    assert not os.path.exists(etn_path)
    g, T = _producer_graph(etn_path, dtype, A, B)
    assert os.path.exists(etn_path)
    assert g.tensor_backing(T).write
    assert g.verify() == []

    g.apply(cg.default_pass_manager())
    g.execute()
    expected = np.asarray(A, copy=False) @ np.asarray(B, copy=False)
    assert_close(_read_back(etn_path, "T", (5, 3), dtype), expected, dtype=dtype)


def test_a_write_backing_reuses_a_matching_entry_and_refuses_another(etn_path):
    einsums.io.write(etn_path, "T", _filled("T", (5, 3), "float64", -9.0))
    einsums.io.write(etn_path, "X", _filled("X", (2, 2), "float64", 3.0))
    A = _filled("A", (5, 4), "float64", 0.25)
    B = _filled("B", (4, 3), "float64", 0.5)
    g, _ = _producer_graph(etn_path, "float64", A, B)
    g.apply(cg.default_pass_manager())
    g.execute()
    expected = np.asarray(A, copy=False) @ np.asarray(B, copy=False)
    assert_close(_read_back(etn_path, "T", (5, 3), "float64"), expected, dtype="float64")
    assert_close(_read_back(etn_path, "X", (2, 2), "float64"), np.asarray(_filled("X", (2, 2), "float64", 3.0), copy=False),
                 dtype="float64")

    wide = _filled("B", (4, 6), "float64", 0.5)
    with pytest.raises(ValueError, match="of another shape or type"):
        _producer_graph(etn_path, "float64", A, wide, name="reshaped")


def test_a_write_backing_nothing_writes_fails_verify(etn_path):
    g = cg.Graph("unwritten")
    T = g.declare_tensor("T", [2, 3], dtype="float64")
    cg.annotate(T, backing=einsums.io.etn(etn_path, "T", write=True), graph=g)
    problems = g.verify()
    assert len(problems) == 1
    assert "no node writes it" in problems[0]


def test_slab_streaming_produces_the_entry_a_block_at_a_time(etn_path):
    A = _filled("A", (5, 4), "float64", 0.25)
    B = _filled("B", (4, 7), "float64", 0.5)
    E = _filled("E", (7, 2), "float64", 0.75)
    D = einsums.create_zero_tensor("D", [5, 2], dtype="float64")
    g, T = _producer_graph(etn_path, "float64", A, B)
    with cg.capture(g):
        einsums.einsum("il <- ij ; jl", D, T, E)

    stream = cg.SlabStreaming()
    stream.set_slab_budget(2 * 5 * 8)
    pm = cg.PassManager()
    pm.add(stream)
    pm.add(cg.Materialization())
    g.apply(pm)
    assert stream.num_written == 1
    assert stream.num_streamed == 2
    g.execute()

    a, b, e = (np.asarray(x, copy=False) for x in (A, B, E))
    assert_close(_read_back(etn_path, "T", (5, 7), "float64"), a @ b, dtype="float64")
    assert_close(np.asarray(D, copy=False), (a @ b) @ e, dtype="float64")


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_a_tensor_is_declared_from_its_read_backing_alone(etn_path, dtype):
    b = _filled("B", (4, 3), dtype, 0.5)
    einsums.io.write(etn_path, "B", b)
    A = _filled("A", (5, 4), dtype, 0.25)
    C = einsums.create_zero_tensor("C", [5, 3], dtype=dtype)

    g = cg.Graph("from_backing")
    backing = einsums.io.etn(etn_path, "B")
    assert backing.dtype == np.dtype(dtype).name
    B = g.declare_tensor("B", backing=backing)
    assert list(B.shape) == [4, 3]
    suffix = {"float32": "F", "float64": "D", "complex64": "C", "complex128": "Z"}[np.dtype(dtype).name]
    assert type(B).__name__ == "RuntimeTensor" + suffix
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, A, B)
    g.apply(cg.default_pass_manager())
    g.execute()
    expected = np.asarray(A, copy=False) @ np.asarray(b, copy=False)
    assert_close(np.asarray(C, copy=False), expected, dtype=dtype)

    # With the extents given, the element type still comes from the backing.
    g2 = cg.Graph("dims_given")
    B2 = g2.declare_tensor("B", [4, 3], backing=einsums.io.etn(etn_path, "B"))
    assert g2.tensor_backing(B2).dtype == np.dtype(dtype).name


def test_a_declaration_from_a_backing_refuses_what_it_cannot_honour(etn_path):
    einsums.io.write(etn_path, "B", _filled("B", (4, 3), "float64", 0.5))
    g = cg.Graph("refused")
    with pytest.raises(ValueError, match="the tensor holds float32 and the storage holds float64"):
        g.declare_tensor("B", backing=einsums.io.etn(etn_path, "B"), dtype="float32")
    with pytest.raises(ValueError, match="a write backing takes its shape from the tensor"):
        g.declare_tensor("T", backing=einsums.io.etn(etn_path, "T", write=True))
    assert einsums.io.etn(etn_path, "T", write=True).dtype is None
    assert g.num_tensors() == 0


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_a_write_backed_tensor_declared_at_zero_sums_its_writers(etn_path, dtype):
    A = _filled("A", (5, 4), dtype, 0.25)
    B = _filled("B", (4, 3), dtype, 0.5)
    B2 = _filled("B2", (4, 3), dtype, 0.75)

    g = cg.Graph("summed")
    T = g.declare_zero_tensor("T", [5, 3], dtype=dtype, backing=einsums.io.etn(etn_path, "T", write=True))
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", T, A, B, c_pf=1.0)
        einsums.einsum("ij <- ik ; kj", T, A, B2, c_pf=1.0)
    assert g.verify() == []
    g.apply(cg.default_pass_manager())
    g.execute()
    g.execute()
    a = np.asarray(A, copy=False)
    expected = a @ np.asarray(B, copy=False) + a @ np.asarray(B2, copy=False)
    assert_close(_read_back(etn_path, "T", (5, 3), dtype), expected, dtype=dtype)


def test_etn_file_names_the_path_once(etn_path):
    einsums.io.write(etn_path, "B", _filled("B", (4, 3), "float64", 0.5))
    ints = einsums.io.EtnFile(etn_path)
    assert ints.path == etn_path
    assert ints.entry("B").describe() == einsums.io.etn(etn_path, "B").describe()
    assert ints.entry("T", write=True).write

    g = cg.Graph("named_once")
    B = g.declare_tensor("B", backing=ints.entry("B"))
    assert list(B.shape) == [4, 3]


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_an_update_backed_tensor_carries_its_value_from_replay_to_replay(etn_path, dtype):
    t0 = _filled("t", (4, 3), dtype, 0.5)
    einsums.io.write(etn_path, "t", t0)
    A = _filled("A", (4, 4), dtype, 0.125)
    B = _filled("B", (4, 4), dtype, 0.25)

    g = cg.Graph("update")
    t = g.declare_tensor("t", backing=einsums.io.EtnFile(etn_path).entry("t", update=True))
    r = g.declare_zero_tensor("r", [4, 3], dtype=dtype)
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", r, A, t, c_pf=1.0)  # the value the replay started from
        einsums.einsum("ij <- ik ; kj", t, B, r)            # the next one
    assert g.verify() == []
    assert g.tensor_backing(t).update
    g.apply(cg.default_pass_manager())

    a, b = np.asarray(A, copy=False), np.asarray(B, copy=False)
    expected = np.asarray(t0, copy=False).copy()
    for _ in range(3):
        g.execute()
        expected = b @ (a @ expected)
        assert_close(_read_back(etn_path, "t", (4, 3), dtype), expected, dtype=dtype)
        assert list(einsums.io.TensorFile(etn_path).tensor_names()) == ["t"]


def _box_streaming(g, budget):
    stream = cg.SlabStreaming()
    stream.set_slab_budget(budget)
    pm = cg.PassManager()
    pm.add(stream)
    pm.add(cg.Materialization())
    g.apply(pm)
    return stream


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_an_update_backed_tensor_written_a_box_at_a_time_keeps_what_no_box_writes(etn_path, dtype):
    # One graph of several writes only some blocks of a tensor another graph made, as an integral
    # stage run one graph per AO block does. Each box streams into the storage, which starts the
    # replay's new value as the old one, so the elements no box writes keep their value; held whole,
    # the tensor moved in and out of memory in full on every replay.
    t0 = _filled("t", (8, 6), dtype, 0.5)
    einsums.io.write(etn_path, "t", t0)
    A = _filled("A", (4, 4), dtype, 0.125)
    B = _filled("B", (4, 4), dtype, 0.25)
    C = _filled("C", (4, 3), dtype, 0.75)
    r = einsums.create_zero_tensor("r", [4, 3], dtype=dtype)

    g = cg.Graph("boxes")
    t = g.declare_tensor("t", backing=einsums.io.etn(etn_path, "t", update=True))
    with cg.capture(g):
        # A read before the first write sees the value the replay started from.
        einsums.einsum("ij <- ik ; kj", r, A, cg.view(t, [(4, 8), (3, 6)]))
        einsums.einsum("ij <- ik ; kj", cg.view(t, [(0, 4), (0, 3)]), B, r)
        einsums.einsum("ij <- ik ; kj", cg.view(t, [(4, 8), (0, 3)]), A, C)
    stream = _box_streaming(g, 4 * 3 * np.dtype(dtype).itemsize)
    assert g.verify() == []
    assert any(d.code == "slab-streaming.writers-together" for d in stream.decisions), stream.explain()
    assert sum(d.code == "slab-streaming.streamed-box" and "writes" in d.text for d in stream.decisions) == 2, stream.explain()

    a, b, c = (np.asarray(x, copy=False) for x in (A, B, C))
    expected = np.asarray(t0, copy=False).copy()
    box = 4 * 3 * np.dtype(dtype).itemsize
    for _ in range(3):
        g.execute()
        expected[:4, :3] = b @ (a @ expected[4:, 3:])
        expected[4:, :3] = a @ c
        assert_close(_read_back(etn_path, "t", (8, 6), dtype), expected, dtype=dtype)
        assert list(einsums.io.TensorFile(etn_path).tensor_names()) == ["t"]
        (run,) = [x for x in g.last_run().backings if x.tensor == "t"]
        assert (run.writes, run.bytes_written, run.publishes) == (2, 2 * box, 1)


def test_an_update_backed_tensor_read_after_a_box_is_written_is_held_whole(etn_path):
    # The storage holds the value the replay started from until the replay ends, so a box streamed
    # into it could not be read back there: a tensor read after its first write is held whole.
    t0 = _filled("t", (8, 6), "float64", 0.5)
    einsums.io.write(etn_path, "t", t0)
    A = _filled("A", (4, 4), "float64", 0.125)
    C = _filled("C", (4, 3), "float64", 0.75)
    r = einsums.create_zero_tensor("r", [4, 3], dtype="float64")

    g = cg.Graph("read_after")
    t = g.declare_tensor("t", backing=einsums.io.etn(etn_path, "t", update=True))
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", cg.view(t, [(0, 4), (0, 3)]), A, C)
        einsums.einsum("ij <- ik ; kj", r, A, cg.view(t, [(0, 4), (0, 3)]))
    stream = _box_streaming(g, 4 * 3 * 8)
    assert any(d.code == "slab-streaming.update-read-after-write" for d in stream.decisions), stream.explain()
    g.execute()
    a, c = np.asarray(A, copy=False), np.asarray(C, copy=False)
    expected = np.asarray(t0, copy=False).copy()
    expected[:4, :3] = a @ c
    assert_close(_read_back(etn_path, "t", (8, 6), "float64"), expected, dtype="float64")
    assert_close(np.asarray(r, copy=False), a @ (a @ c), dtype="float64")


def test_an_update_backing_removes_a_scratch_entry_a_crash_left_behind(etn_path):
    # The scratch entry a crash left may hold part of a value; a box written into it would publish
    # the rest of that value.
    t0 = _filled("t", (8, 6), "float64", 0.5)
    einsums.io.write(etn_path, "t", t0)
    einsums.io.write(etn_path, "t.next", _filled("stale", (8, 6), "float64", 99.0))
    A = _filled("A", (4, 4), "float64", 0.125)
    C = _filled("C", (4, 3), "float64", 0.75)

    g = cg.Graph("leftover")
    t = g.declare_tensor("t", backing=einsums.io.etn(etn_path, "t", update=True))
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", cg.view(t, [(4, 8), (3, 6)]), A, C)
    _box_streaming(g, 4 * 3 * 8)
    g.execute()
    expected = np.asarray(t0, copy=False).copy()
    expected[4:, 3:] = np.asarray(A, copy=False) @ np.asarray(C, copy=False)
    assert_close(_read_back(etn_path, "t", (8, 6), "float64"), expected, dtype="float64")
    assert list(einsums.io.TensorFile(etn_path).tensor_names()) == ["t"]


def test_an_update_backing_refuses_write_and_order(etn_path):
    einsums.io.write(etn_path, "t", _filled("t", (4, 3), "float64", 0.5))
    with pytest.raises(ValueError, match="takes neither write nor order"):
        einsums.io.etn(etn_path, "t", write=True, update=True)
    with pytest.raises(ValueError, match="takes neither write nor order"):
        einsums.io.etn(etn_path, "t", order=[1, 0], update=True)
    update = einsums.io.etn(etn_path, "t", update=True)
    assert update.write and update.update and update.dtype == "float64"


def test_last_run_counts_what_an_update_backing_moved(etn_path):
    einsums.io.write(etn_path, "t", _filled("t", (4, 3), "float64", 0.5))
    A = _filled("A", (4, 4), "float64", 0.125)
    g = cg.Graph("counted")
    t = g.declare_tensor("t", backing=einsums.io.etn(etn_path, "t", update=True))
    r = g.declare_zero_tensor("r", [4, 3], dtype="float64")
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", r, A, t, c_pf=1.0)
        einsums.einsum("ij <- ik ; kj", t, A, r)
    g.apply(cg.default_pass_manager())
    g.execute()
    (run,) = [b for b in g.last_run().backings if b.tensor == "t"]
    assert (run.reads, run.writes, run.publishes) == (1, 1, 1)
    assert run.bytes_read == run.bytes_written == 4 * 3 * 8
    assert run.storage.startswith("tensor_io.etn (entry=t")


def test_decisions_name_what_slab_streaming_did_by_code(etn_path):
    einsums.io.write(etn_path, "L", _filled("L", (4, 16), "float64", 0.5))
    S = _filled("S", (4, 4), "float64", 0.25)
    C = einsums.create_zero_tensor("C", [4, 16], dtype="float64")
    g = cg.Graph("coded")
    L = g.declare_tensor("L", backing=einsums.io.etn(etn_path, "L"))
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, S, L)
    stream = cg.SlabStreaming()
    stream.set_slab_budget(4 * 4 * 8)
    pm = cg.PassManager()
    pm.add(stream)
    pm.add(cg.Materialization())
    g.apply(pm)

    (read,) = [d for d in stream.decisions if d.code == "slab-streaming.streamed-read"]
    assert read.kind == cg.DecisionKind.Applied
    assert read.pass_name == "SlabStreaming"
    assert read.graph == "coded"
    assert list(read.tensors) == ["L"]
    assert (read.fact("block"), read.fact("extent"), read.fact("bytes")) == (4, 16, 4 * 16 * 8)
    assert read.text.startswith("SlabStreaming: '")
    # The manager hands back every pass's decisions, Materialization's among them.
    codes = {d.code for d in pm.decisions}
    assert "slab-streaming.streamed-read" in codes
    assert "materialization.summary" in codes


@pytest.mark.parametrize("executor", [None, "sequential", "openmp"])
def test_the_waggle_bridge_labels_the_zones_a_replay_records(etn_path, tmp_path, executor):
    import einsums.profile as prof

    if not prof.available():
        pytest.skip("requires EINSUMS_WITH_PROFILER=ON; this build records nothing")
    einsums.io.write(etn_path, "Bridged", _filled("Bridged", (4, 3), "float64", 0.5))
    A = _filled("A", (5, 4), "float64", 0.25)
    C = einsums.create_zero_tensor("C", [5, 3], dtype="float64")
    g = cg.Graph("bridged")
    B = g.declare_tensor("Bridged", backing=einsums.io.etn(etn_path, "Bridged"))
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, A, B)
    g.apply(cg.default_pass_manager())
    g.set_observer(cg.WaggleBridge())
    if executor is None:
        g.execute()
    else:
        g.execute(cg.SequentialExecutor() if executor == "sequential" else cg.OpenMPExecutor())
    prof.flush()
    out = tmp_path / "profile.json"
    prof.export_json(str(out))
    text = out.read_text()
    assert "read Bridged" in text
    assert "bridged" in text


_GRID = [[2, 1], [2, 1]]


def _tiled(name, tiles, values):
    """A 3 x 3 TiledRuntimeTensorD over two irreps per axis, storing ``tiles`` cut from ``values``."""
    t = einsums.TiledRuntimeTensorD(name, _GRID)
    for coords in tiles:
        t.add_tile(list(coords))
    t.materialize()
    off, sz = t.tile_offsets(), t.tile_sizes()
    for i, j in tiles:
        np.asarray(t.tile_view([i, j]), copy=False)[...] = values[off[0][i] : off[0][i] + sz[0][i], off[1][j] : off[1][j] + sz[1][j]]
    return t


def _store_tiled(path, name, t):
    """Write a tiled tensor to the file, as a driver storing its integrals or amplitudes does."""
    f = einsums.io.TensorFile(path, einsums.io.Mode.Write)
    f.write(name, t)
    del f


def _dense(t):
    """The dense picture of a 3 x 3 tiled tensor, absent tiles zero."""
    off, sz = t.tile_offsets(), t.tile_sizes()
    out = np.zeros((3, 3))
    for i in range(2):
        for j in range(2):
            if t.has_tile([i, j]):
                out[off[0][i] : off[0][i] + sz[0][i], off[1][j] : off[1][j] + sz[1][j]] = np.asarray(t.tile_view([i, j]))
    return out


def test_a_read_backed_tiled_tensor_is_read_tile_by_tile(etn_path):
    rng = np.random.default_rng(11)
    a = _tiled("A", [(0, 0), (1, 0), (1, 1)], rng.standard_normal((3, 3)))
    _store_tiled(etn_path, "A", a)
    B = _tiled("B", [(0, 0), (0, 1), (1, 1)], rng.standard_normal((3, 3)))
    C = einsums.TiledRuntimeTensorD("C", _GRID)

    g = cg.Graph("read_backed_tiled")
    A = einsums.TiledRuntimeTensorD("A", _GRID)
    cg.annotate(A, backing=einsums.io.etn(etn_path, "A"), graph=g)
    assert g.tensor_backing(A).tile_sizes == _GRID
    assert A.num_filled_tiles() == 3
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, A, B)
    g.apply(cg.default_pass_manager())
    for _ in range(2):
        g.execute()
        assert_close(_dense(C), _dense(a) @ _dense(B), dtype="float64")


def test_an_update_backed_tiled_tensor_carries_its_tiles_from_replay_to_replay(etn_path):
    rng = np.random.default_rng(12)
    t0 = _tiled("T", [(0, 0), (1, 1)], rng.standard_normal((3, 3)))
    _store_tiled(etn_path, "T", t0)
    A = _tiled("A", [(0, 0), (1, 0), (1, 1)], 0.5 * rng.standard_normal((3, 3)))
    B = _tiled("B", [(0, 0), (1, 1)], 0.5 * rng.standard_normal((3, 3)))
    R = einsums.TiledRuntimeTensorD("R", _GRID)

    g = cg.Graph("update_backed_tiled")
    T = einsums.TiledRuntimeTensorD("T", _GRID)
    cg.annotate(T, backing=einsums.io.EtnFile(etn_path).entry("T", update=True), graph=g)
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", R, A, T)  # the value the replay started from
        einsums.einsum("ij <- ik ; kj", T, B, R)  # the next one
    g.apply(cg.default_pass_manager())

    expected = _dense(t0)
    for _ in range(3):
        g.execute()
        expected = _dense(B) @ (_dense(A) @ expected)
        back = einsums.TiledRuntimeTensorD("back", [[3], [3]])
        f = einsums.io.TensorFile(etn_path, einsums.io.Mode.Read)
        f.read("T", back)
        assert f.tensor_names() == ["T"]
        del f
        assert_close(_dense(back), expected, dtype="float64")
