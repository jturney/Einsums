#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""What a graph reports about itself: its shape, its interface, and what its last replay did."""

import numpy as np
import pytest

import einsums
import einsums.graph as cg


def _filled(name, shape, scale):
    tensor = einsums.create_zero_tensor(name, list(shape), dtype="float64")
    np.asarray(tensor, copy=False)[:] = scale * (np.arange(int(np.prod(shape)), dtype=np.float64) % 7 - 3.0).reshape(shape)
    return tensor


def _product():
    """C = A B, then D = C B^T: two contractions over caller-held tensors."""
    A = _filled("A", (4, 3), 0.5)
    B = _filled("B", (3, 5), 0.25)
    C = einsums.create_zero_tensor("C", [4, 5], dtype="float64")
    D = einsums.create_zero_tensor("D", [4, 3], dtype="float64")
    g = cg.Graph("observed")
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", C, A, B)
        einsums.einsum("ik <- ij ; kj", D, C, B)
    return g


def test_dot_names_every_tensor_and_operation():
    g = _product()
    dot = g.to_dot()
    assert dot.startswith('digraph "observed" {')
    assert dot.rstrip().endswith("}")
    for name in ("A", "B", "C", "D"):
        assert f'label="{name}\\n' in dot
    assert dot.count("shape=ellipse") == g.num_nodes()


def test_summary_is_text_naming_the_graph():
    g = _product()
    summary = g.summary()
    assert "observed" in summary
    assert summary.count("\n") >= g.num_nodes()


def test_timing_report_has_one_entry_per_node_run():
    g = _product()
    assert g.timing_report() == []
    g.execute()
    report = g.timing_report()
    assert len(report) == g.num_nodes()
    assert all(entry.duration_ms >= 0.0 for entry in report)
    assert all(entry.label for entry in report)
    assert {entry.kind for entry in report} == {cg.OpKind.Einsum}


def test_manifest_lists_the_interface_with_its_contract():
    g = _product()
    entries = {entry.name: entry for entry in g.manifest()}
    assert sorted(entries) == sorted(g.manifest_names())
    assert entries["A"].direction == "input"
    assert entries["D"].direction == "output"
    # C is written by the first contraction and read by the second.
    assert entries["C"].direction == "inout"
    assert entries["A"].dtype == "float64"
    assert list(entries["A"].dims) == [4, 3]
    assert entries["A"].rank == 2
    assert entries["A"].scope == "graph"


def test_last_run_reports_nodes_and_memory_of_the_replay():
    g = _product()
    assert list(g.last_run().nodes) == []
    g.execute()
    run = g.last_run()
    assert run.wall_ms > 0.0
    assert len(run.nodes) == g.num_nodes()
    assert all(node.runs == 1 and node.graph == "observed" for node in run.nodes)
    assert sum(node.ms for node in run.nodes) <= run.wall_ms
    # Every tensor is the caller's: the graph allocated nothing of its own.
    assert run.peak_bytes == 0
    assert list(run.backings) == []


def test_a_width_set_by_hand_survives_replays_and_changes_no_result():
    A = _filled("A", (16, 16), 0.5)
    out = einsums.create_zero_tensor("out", [16, 16], dtype="float64")
    g = cg.Graph("hand_set")
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", out, A, A)
    g.set_executor(cg.DataflowExecutor())
    g.execute()
    want = np.asarray(out).copy()
    node = g.last_run().nodes[0]

    # A cold plan opens a trial; a width set by hand closes it, so no replay re-plans over it.
    g.plan_threads()
    g.set_thread_width(node.id, 2)
    assert not g.thread_replan_armed
    for _ in range(3):
        g.execute()
        assert not g.thread_replan_armed
        # The node ran at the width it was given, or at 1 on a machine with one thread to give.
        assert g.last_run().nodes[0].width in (1, 2)
        np.testing.assert_allclose(np.asarray(out), want, rtol=1e-12)

    with pytest.raises(IndexError):
        g.set_thread_width(node.id + 1000, 2)


def test_last_run_counts_the_intermediates_the_graph_holds():
    A = _filled("A", (8, 8), 0.5)
    out = einsums.create_zero_tensor("out", [8, 8], dtype="float64")
    g = cg.Graph("held")
    X = g.declare_tensor("X", [8, 8], intermediate=True)
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", X, A, A)
        einsums.einsum("ij <- ik ; kj", out, X, A)
    g.apply(cg.default_pass_manager())
    for _ in range(2):
        g.execute()
        assert g.last_run().peak_bytes == 8 * 8 * 8


def _wide_product():
    """X = A B, then out = X y, where X (64 x 64) is the only large tensor."""
    A = _filled("A", (64, 4), 0.5)
    B = _filled("B", (4, 64), 0.25)
    y = _filled("y", (64,), 1.0)
    out = einsums.create_zero_tensor("out", [64], dtype="float64")
    g = cg.Graph("wide")
    X = g.declare_tensor("X", [64, 64], intermediate=True)
    with cg.capture(g):
        einsums.einsum("ij <- ik ; kj", X, A, B)
        einsums.einsum("i <- ij ; j", out, X, y)
    expected = (np.asarray(A) @ np.asarray(B)) @ np.asarray(y)
    return g, out, expected


def test_a_pipeline_plans_against_its_own_max_memory():
    # The option's budget is the machine's, which X fits. A pipeline given a budget X does not
    # fit slices it, and the replay is held to that budget, not the option's.
    whole = 64 * 64 * 8
    budget = 20000

    g, out, expected = _wide_product()
    g.apply(cg.default_pass_manager())
    g.execute()
    assert g.planned_memory_budget() is None
    assert g.last_run().peak_bytes == whole
    assert g.last_run().budget_bytes > budget
    np.testing.assert_allclose(np.asarray(out), expected)

    g, out, expected = _wide_product()
    pm = cg.default_pass_manager(max_memory=budget)
    assert pm.max_memory() == budget
    g.apply(pm)
    g.execute()
    assert g.planned_memory_budget() == budget
    assert g.last_run().budget_bytes == budget
    assert g.last_run().peak_bytes < whole
    assert g.last_run().peak_bytes + g.last_run().resident_bytes <= budget
    np.testing.assert_allclose(np.asarray(out), expected)
    # The option itself is left alone.
    assert cg.default_pass_manager().max_memory() is None


def test_max_memory_takes_a_size_string_or_bytes():
    assert cg.default_pass_manager(max_memory="4GB").max_memory() == 4 * 1024**3
    assert cg.default_pass_manager(max_memory="512mb").max_memory() == 512 * 1024**2
    assert cg.default_pass_manager(max_memory=0).max_memory() == 0
    with pytest.raises(TypeError):
        cg.default_pass_manager(max_memory=1.5)
    with pytest.raises(TypeError):
        cg.default_pass_manager(max_memory=True)
    with pytest.raises(ValueError):
        cg.default_pass_manager(max_memory=-1)
    with pytest.raises(RuntimeError):
        cg.default_pass_manager(max_memory="lots")


def test_an_event_log_hears_the_replay_and_writes_a_chrome_trace(tmp_path):
    import json

    g = _product()
    log = cg.EventLog()
    g.set_observer(log)
    g.execute()
    events = log.events
    kinds = [e.kind for e in events]
    assert kinds[0] == cg.EventKind.ReplayStart
    assert kinds[-1] == cg.EventKind.ReplayEnd
    ends = [e for e in events if e.kind == cg.EventKind.NodeEnd]
    assert len(ends) == g.num_nodes()
    assert all(e.graph == "observed" and e.ms >= 0.0 and e.label for e in ends)
    assert kinds.count(cg.EventKind.NodeStart) == len(ends)

    path = tmp_path / "replay.json"
    log.write_chrome_trace(str(path))
    trace = json.loads(path.read_text())
    spans = [t for t in trace["traceEvents"] if t["ph"] == "X"]
    assert len(spans) == len(ends)
    assert {t["name"] for t in spans} == {e.label for e in ends}

    g.set_observer(None)
    log.clear()
    g.execute()
    assert log.events == []
