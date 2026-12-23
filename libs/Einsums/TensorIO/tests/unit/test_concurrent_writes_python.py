# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""Several processes writing one ``.etn`` file: every entry lands with its own elements, and a
process killed while it holds the file leaves its last commit and lets the next writer in."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import einsums


def _start(script, *args):
    """Run @p script in another interpreter that finds the same einsums as this one."""
    env = dict(os.environ)
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(einsums.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH")) if p)
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script), *map(str, args)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _values(n):
    return 1000.0 * (n + 1) + np.arange(12.0).reshape(3, 4)


def _tensor(n):
    tensor = einsums.create_zero_tensor("t", [3, 4], dtype="float64")
    np.asarray(tensor)[...] = _values(n)
    return tensor


def _check(path, names):
    file = einsums.io.TensorFile(path, einsums.io.TensorFile.Mode.Read)
    assert sorted(file.tensor_names()) == sorted(names)
    for name, n in names.items():
        got = einsums.create_zero_tensor("got", [3, 4], dtype="float64")
        file.read(name, got)
        np.testing.assert_array_equal(np.asarray(got), _values(n))


def test_processes_and_their_threads_write_one_file(tmp_path):
    path = str(tmp_path / "shared.etn")
    writer = """
        import sys, threading
        import numpy as np
        import einsums
        path, first = sys.argv[1], int(sys.argv[2])
        errors = []
        def write(n):
            try:
                tensor = einsums.create_zero_tensor("t", [3, 4], dtype="float64")
                np.asarray(tensor)[...] = 1000.0 * (n + 1) + np.arange(12.0).reshape(3, 4)
                einsums.io.write(path, f"t{n}", tensor)
            except Exception as error:
                errors.append(str(error))
        print("ready", flush=True)
        sys.stdin.readline()
        def run(start):
            for n in range(start, first + 16, 2):
                write(n)
        threads = [threading.Thread(target=run, args=(first + t,)) for t in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        sys.exit("\\n".join(errors) if errors else 0)
    """
    writers = [_start(writer, path, 16 * p) for p in range(3)]
    try:
        # They write only once all of them have loaded, so their writes overlap.
        for process in writers:
            assert process.stdout.readline().strip() == "ready"
        for process in writers:
            process.stdin.write("\n")
            process.stdin.flush()
        for process in writers:
            _, stderr = process.communicate(timeout=120)
            assert process.returncode == 0, stderr
    finally:
        for process in writers:
            process.kill()
            process.wait()
    _check(path, {f"t{n}": n for n in range(48)})


def test_a_process_killed_while_it_holds_the_file_leaves_the_last_commit(tmp_path):
    path = str(tmp_path / "killed.etn")
    einsums.io.write(path, "kept", _tensor(0))
    holder = _start(
        """
        import sys
        import numpy as np
        import einsums
        file = einsums.io.TensorFile(sys.argv[1])
        file.write("lost", einsums.create_zero_tensor("t", [3, 4], dtype="float64"))
        print("holding", flush=True)
        sys.stdin.readline()
        """,
        path,
    )
    try:
        assert holder.stdout.readline().strip() == "holding"
        holder.kill()
        holder.wait(timeout=60)
    finally:
        holder.kill()
        holder.wait()
    _check(path, {"kept": 0})
    einsums.io.write(path, "after", _tensor(1))
    _check(path, {"kept": 0, "after": 1})


def test_a_handle_with_uncommitted_changes_refuses_other_writers(tmp_path):
    path = str(tmp_path / "held.etn")
    file = einsums.io.TensorFile(path)
    file.write("a", _tensor(0))
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        einsums.io.write(path, "b", _tensor(1))
    file.flush()
    einsums.io.write(path, "b", _tensor(1))
    file.close()
    _check(path, {"a": 0, "b": 1})
