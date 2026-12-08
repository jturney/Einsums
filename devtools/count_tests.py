# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.

"""Inventory the Einsums test suite, per module.

Run through devtools/count_tests.sh, which picks the interpreter the build was
configured with (the einsums extension and pytest live in that environment).

For every module under libs/ it reports:

  C++ (Catch2)  files, source cases (one per TEST_CASE-style macro) and actual
                cases (Catch2 --list-tests: TEMPLATE cases expanded per type,
                hidden cases excluded)
  Python        files, source cases (one per `def test_`) and actual cases
                (pytest collection: parametrize and the dtype fixture expanded)
  Fuzzers       fuzz  - the actual cases above that are fuzzers
                draws - how many random inputs those cases generate per run

What counts as a fuzzer, and what one draws:

  Catch2      a case tagged [fuzz]. Its draws are read from the case body:
              GENERATE(range(a, b)) draws b - a, and a `for (...; x < N; ...)`
              loop draws N (a literal, or a constexpr constant in the file).
              A body with neither shows "?".
  Hypothesis  a collected @given item; draws up to its max_examples.
  Seeded      a collected item of a seed-parametrized fuzzer
              (parametrize("seed", fuzz_seeds(n))); one item per seed, so
              each item is one draw.

Benchmarks (tests/performance) are reported on their own line and are not part
of the test totals.

The actual and fuzzer columns need a build: the Catch2 binaries and
<build>/lib/einsums. Only binaries the current build.ninja produces are run, so
a deleted or renamed test whose old binary is still in the build tree is not
counted. Without a build those columns read "n/a".

Fuzzer counts honor EINSUMS_FUZZ_SCALE and EINSUMS_FUZZ_MAX_SEEDS for the
Python fuzzers, so they show what a run in the current environment draws.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CATCH_MACRO = re.compile(
    r"^[ \t]*(TEST_CASE|TEMPLATE_TEST_CASE|TEMPLATE_TEST_CASE_SIG|TEMPLATE_LIST_TEST_CASE|"
    r"TEMPLATE_PRODUCT_TEST_CASE|SCENARIO)\s*\(",
    re.MULTILINE,
)
PY_TEST_DEF = re.compile(r"^\s*def\s+test_", re.MULTILINE)
# libs/<group>/<Module>/tests/<tier>/...
TEST_PATH = re.compile(r"^libs/(?P<module>.+?)/tests/(?P<tier>[^/]+)/")
NINJA_TEST_BINARY = re.compile(r"^build (libs/\S+/tests/\S+_test):", re.MULTILINE)
CATCH_LIST_COUNT = re.compile(r"^(\d+) test cases?", re.MULTILINE)
GENERATE_RANGE = re.compile(r"GENERATE\s*\(\s*range\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*\)")
FOR_BOUND = re.compile(r"\bfor\s*\([^;]*;\s*\w+\s*<\s*(\w+)\s*;")
NO_ATTACH = "--einsums:debug:no-attach-debugger"


@dataclass
class Counts:
    files: int = 0
    source: int = 0
    actual: int | None = None  # None: no build information

    def add_actual(self, n: int) -> None:
        self.actual = (self.actual or 0) + n


@dataclass
class Fuzz:
    cases: int = 0
    draws: int = 0
    unknown: bool = False  # some case's draws could not be read


@dataclass
class FuzzFile:
    kind: str
    cases: int = 0
    draws: int = 0
    unknown: bool = False
    tests: set[str] = field(default_factory=set)


@dataclass
class CatchCase:
    name: str
    first_line: int  # the macro
    last_line: int  # the line holding the opening brace; __LINE__ lands in between
    draws: int | None


def module_and_tier(rel: str) -> tuple[str, str] | None:
    m = TEST_PATH.match(rel)
    if m is None:
        return None
    module = m["module"].removeprefix("Einsums/").replace("EinsumsExperimental/", "Experimental/")
    return module, m["tier"]


def catch_cases(text: str) -> list[CatchCase]:
    """Every Catch2 case in a source file, with the draws its body declares."""
    constants = {name: int(v) for name, v in re.findall(r"constexpr[^=;]*?\b(\w+)\s*=\s*(\d+)\s*;", text)}
    starts = [m.start() for m in CATCH_MACRO.finditer(text)]
    cases = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        brace = text.find("{", start, end)
        header = text[start : brace if brace >= 0 else end]
        body = text[brace:end] if brace >= 0 else ""
        name = re.search(r'"((?:[^"\\]|\\.)*)"', header)
        draws = None
        if m := GENERATE_RANGE.search(body):
            draws = int(m[2]) - int(m[1])
        elif m := FOR_BOUND.search(body):
            bound = m[1]
            draws = int(bound) if bound.isdigit() else constants.get(bound)
        cases.append(
            CatchCase(
                name=name[1] if name else "?",
                first_line=text.count("\n", 0, start) + 1,
                last_line=text.count("\n", 0, brace if brace >= 0 else start) + 1,
                draws=draws,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Static scan
# ---------------------------------------------------------------------------
def scan_sources(cpp: dict, bench: dict, py: dict, cases_by_file: dict) -> None:
    for path in sorted((REPO_ROOT / "libs").rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        where = module_and_tier(rel)
        if where is None:
            continue
        module, tier = where
        if path.suffix == ".cpp":
            text = path.read_text(errors="replace")
            cases = catch_cases(text)
            cases_by_file[rel] = cases
            c = (bench if tier == "performance" else cpp)[module]
            c.files += 1
            c.source += len(cases)
        elif path.name.startswith("test_") and path.name.endswith("_python.py"):
            c = py[module]
            c.files += 1
            c.source += len(PY_TEST_DEF.findall(path.read_text(errors="replace")))


# ---------------------------------------------------------------------------
# C++ actual + fuzzers: Catch2 listings of the binaries the build produces
# ---------------------------------------------------------------------------
def run_listing(binary: Path, *extra: str) -> str | None:
    try:
        # stdin from /dev/null: the debugger-attach probe otherwise reads the
        # caller's stdin; the no-attach flag keeps it non-interactive.
        return subprocess.run(
            [str(binary), "--list-tests", *extra, NO_ATTACH],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def list_binary(binary: Path) -> tuple[int | None, list[tuple[str, int]]]:
    """(case count, [(source file, line)] of its [fuzz] cases) for one binary."""
    out = run_listing(binary)
    m = CATCH_LIST_COUNT.search(out or "")
    count = int(m[1]) if m else None
    fuzz = []
    xml = run_listing(binary, "[fuzz]", "--reporter", "xml")
    if xml:
        with contextlib.suppress(ET.ParseError):
            for tc in ET.fromstring(xml[xml.find("<") :]).iter("TestCase"):
                file = tc.findtext("SourceInfo/File") or ""
                line = int(tc.findtext("SourceInfo/Line") or 0)
                fuzz.append((file, line))
    return count, fuzz


def source_rel(file: str, build: Path) -> str | None:
    """A Catch2 SourceInfo path (relative to the build dir, or absolute) as a repo path."""
    p = Path(file)
    p = (p if p.is_absolute() else build / p).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return None


def count_cpp_actual(build: Path, cpp: dict, bench: dict, cases_by_file: dict, fuzz: dict, fuzz_files: dict) -> list[str]:
    ninja = build / "build.ninja"
    if not ninja.is_file():
        return []
    binaries = [rel for rel in NINJA_TEST_BINARY.findall(ninja.read_text()) if (build / rel).is_file()]
    for table in (cpp, bench):
        for c in table.values():
            c.actual = 0
    failed = []
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        for rel, (n, fuzz_cases) in zip(binaries, pool.map(lambda r: list_binary(build / r), binaries)):
            where = module_and_tier(rel)
            if where is None:
                continue
            module, tier = where
            if n is None:
                failed.append(rel)
                continue
            (bench if tier == "performance" else cpp)[module].add_actual(n)
            for file, line in fuzz_cases:
                src = source_rel(file, build)
                case = next(
                    (c for c in cases_by_file.get(src, []) if c.first_line <= line <= c.last_line),
                    None,
                )
                draws = case.draws if case else None
                f, ff = fuzz[module], fuzz_files.setdefault(src or file, FuzzFile("catch2"))
                f.cases += 1
                ff.cases += 1
                ff.tests.add(case.name if case else f"line {line}")
                if draws is None:
                    f.unknown = ff.unknown = True
                else:
                    f.draws += draws
                    ff.draws += draws
    return failed


# ---------------------------------------------------------------------------
# Python actual + fuzzers: pytest collection with a small in-process plugin
# ---------------------------------------------------------------------------
class _Collector:
    def __init__(self) -> None:
        self.items: list = []
        self.errors: list[str] = []

    def pytest_collectreport(self, report) -> None:
        if report.failed:
            self.errors.append(report.nodeid or "<root>")

    def pytest_collection_finish(self, session) -> None:
        self.items = list(session.items)


def count_python_actual(build: Path, py: dict, fuzz: dict, fuzz_files: dict) -> list[str] | None:
    """Fill the Python actual and fuzzer counts; return collection errors, or None if unavailable."""
    if not (build / "lib" / "einsums" / "__init__.py").is_file():
        return None
    try:
        import pytest
    except ImportError:
        return None
    sys.path.insert(0, str(build / "lib"))
    try:
        import hypothesis
    except ImportError:
        hypothesis = None

    collector = _Collector()
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        pytest.main(
            [
                "libs",
                "-p", "no:cacheprovider",
                # Pinned rather than inherited so the count does not move with
                # pytest.ini, and so the test_*_python.py convention is what counts.
                "--override-ini=norecursedirs=.git .hypothesis __pycache__ build *.egg-info",
                "--override-ini=python_files=test_*_python.py",
                "--collect-only",
                "-q",
            ],
            plugins=[collector],
        )
    if not collector.items:
        # Nothing collected means a broken interpreter or import, not an empty
        # suite: say n/a rather than a misleading 0.
        return None

    for c in py.values():
        c.actual = 0
    default_examples = hypothesis.settings.default.max_examples if hypothesis else 100
    for item in collector.items:
        rel = Path(str(item.path)).resolve().relative_to(REPO_ROOT).as_posix()
        where = module_and_tier(rel)
        if where is None:
            continue
        module = where[0]
        py[module].add_actual(1)

        func = getattr(item, "obj", None)
        params = getattr(getattr(item, "callspec", None), "params", {})
        if getattr(func, "is_hypothesis_test", False):
            s = getattr(func, "_hypothesis_internal_use_settings", None)
            kind, draws = "hypothesis", (s.max_examples if s is not None else default_examples)
        elif "seed" in params:
            kind, draws = "seeded", 1
        else:
            continue
        fuzz[module].cases += 1
        fuzz[module].draws += draws
        ff = fuzz_files.setdefault(rel, FuzzFile(kind))
        ff.cases += 1
        ff.draws += draws
        ff.tests.add(getattr(item, "originalname", item.name))
    return collector.errors


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt(v, present: bool = True) -> str:
    if not present:
        return "-"
    return "n/a" if v is None else str(v)


def draws_str(f: Fuzz | FuzzFile) -> str:
    return f"{f.draws}+?" if f.unknown else str(f.draws)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("build_dir", nargs="?", default=os.environ.get("BUILD_DIR", "build"))
    parser.add_argument("--no-fuzzer-list", action="store_true", help="omit the per-file fuzzer listing")
    args = parser.parse_args()

    build = Path(args.build_dir)
    if not build.is_absolute():
        build = REPO_ROOT / build
    os.chdir(REPO_ROOT)

    cpp: dict[str, Counts] = defaultdict(Counts)
    bench: dict[str, Counts] = defaultdict(Counts)
    py: dict[str, Counts] = defaultdict(Counts)
    fuzz: dict[str, Fuzz] = defaultdict(Fuzz)
    fuzz_files: dict[str, FuzzFile] = {}
    cases_by_file: dict[str, list[CatchCase]] = {}

    scan_sources(cpp, bench, py, cases_by_file)
    cpp_failed = count_cpp_actual(build, cpp, bench, cases_by_file, fuzz, fuzz_files)
    py_errors = count_python_actual(build, py, fuzz, fuzz_files)
    have_cpp = all(c.actual is not None for c in cpp.values())
    have_py = py_errors is not None

    modules = sorted(set(cpp) | set(py), key=str.lower)
    w = max(len(m) for m in modules + ["Benchmarks"]) + 2
    row = "{:>7}{:>8}{:>8}  {:>7}{:>8}{:>8}  {:>7}{:>9}"
    head1 = f"{'':<{w}}{'C++ (Catch2)':^23}  {'Python (pytest)':^23}  {'Fuzzers':^16}"
    head2 = f"{'Module':<{w}}" + row.format("files", "source", "actual", "files", "source", "actual", "fuzz", "draws")
    rule = "-" * len(head2)

    print(f"Einsums test inventory   (build: {args.build_dir})")
    print("=" * len(head2))
    print(head1)
    print(head2)
    print(rule)

    tot_c, tot_p, tot_f = Counts(0, 0, 0), Counts(0, 0, 0), Fuzz()
    for m in modules:
        c, p, f = cpp.get(m), py.get(m), fuzz.get(m)
        has_fuzz = f is not None and f.cases > 0
        cols = []
        for x in (c, p):
            cols += [fmt(x and x.files, bool(x)), fmt(x and x.source, bool(x)), fmt(x and x.actual, bool(x))]
        cols += [fmt(f and f.cases, has_fuzz), draws_str(f) if has_fuzz else "-"]
        print(f"{m:<{w}}" + row.format(*cols))
        for x, t in ((c, tot_c), (p, tot_p)):
            if x:
                t.files += x.files
                t.source += x.source
                t.actual = None if (x.actual is None or t.actual is None) else t.actual + x.actual
        if f:
            tot_f.cases += f.cases
            tot_f.draws += f.draws
            tot_f.unknown |= f.unknown

    print(rule)
    have_fuzz = have_cpp and have_py
    print(f"{'Total':<{w}}" + row.format(
        tot_c.files, tot_c.source, fmt(tot_c.actual if have_cpp else None),
        tot_p.files, tot_p.source, fmt(tot_p.actual if have_py else None),
        fmt(tot_f.cases if have_fuzz else None), draws_str(tot_f) if have_fuzz else "n/a"))

    b_act = None if any(b.actual is None for b in bench.values()) else sum(b.actual for b in bench.values())
    print(f"{'Benchmarks':<{w}}" + "{:>7}{:>8}{:>8}  (tests/performance; not in the totals)".format(
        sum(b.files for b in bench.values()), sum(b.source for b in bench.values()), fmt(b_act)))

    print()
    print(f"Test files              {tot_c.files + tot_p.files}")
    print(f"Source cases            {tot_c.source + tot_p.source}")
    actual = (tot_c.actual + tot_p.actual) if (have_cpp and have_py) else None
    print(f"Actual cases            {fmt(actual)}")
    if actual is not None:
        # Each fuzz case is one actual case; count it by what it draws instead.
        executed = actual - tot_f.cases + tot_f.draws
        print(f"Actual cases + draws    {executed}{'+?' if tot_f.unknown else ''}"
              "   (each fuzz case counted as the inputs it draws)")

    if fuzz_files and not args.no_fuzzer_list:
        print()
        print("Fuzzers by file")
        fw = max(len(k.removeprefix("libs/Einsums/")) for k in fuzz_files) + 2
        print(f"{'File':<{fw}}{'kind':<12}{'tests':>6}{'cases':>7}{'draws':>8}")
        for rel, f in sorted(fuzz_files.items(), key=lambda kv: (kv[1].kind, -kv[1].draws, kv[0])):
            short = rel.removeprefix("libs/Einsums/")
            print(f"{short:<{fw}}{f.kind:<12}{len(f.tests):>6}{f.cases:>7}{draws_str(f):>8}")

    print()
    print("source   = macros / `def test_` in source")
    print("actual   = TEMPLATE expanded (C++, non-hidden) / parametrize + dtype fixture collected (Python)")
    print("fuzz     = actual cases that are fuzzers: Catch2 [fuzz], Hypothesis @given, seed-parametrized")
    print("draws    = inputs they generate: GENERATE range or loop bound (C++), max_examples (Hypothesis,")
    print("           an upper bound), one per seed (seeded); \"+?\" marks a [fuzz] case whose count is unread")
    scale = {k: os.environ[k] for k in ("EINSUMS_FUZZ_SCALE", "EINSUMS_FUZZ_MAX_SEEDS") if k in os.environ}
    if scale:
        print("Python fuzz counts scaled by " + ", ".join(f"{k}={v}" for k, v in scale.items()))

    if cpp_failed:
        print(f"\nWARNING: {len(cpp_failed)} C++ binaries did not list their tests and are missing from actual:",
              file=sys.stderr)
        for rel in cpp_failed:
            print(f"  {rel}", file=sys.stderr)
    if py_errors:
        print(f"\nWARNING: {len(py_errors)} Python files failed to collect and are missing from actual:",
              file=sys.stderr)
        for e in py_errors:
            print(f"  {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
