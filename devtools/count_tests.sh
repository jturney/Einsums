#!/usr/bin/env bash
#
# count_tests.sh - Inventory the Einsums test suite per module, with fuzzers.
#
# The work is done by count_tests.py (see its docstring for what every column
# means). This wrapper only chooses the interpreter to run it with.
#
# Usage: devtools/count_tests.sh [build-dir] [--no-fuzzer-list]
#        build-dir defaults to $BUILD_DIR, else build.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BUILD_DIR="${BUILD_DIR:-build}"
for arg in "$@"; do
    case "${arg}" in
        -*) ;;
        *) BUILD_DIR="${arg}" ;;
    esac
done

# Use the interpreter the build was configured with, not whatever `python` the
# caller happens to have on PATH. The einsums module under <build>/lib is an
# extension built against one specific interpreter, and pytest lives in that
# environment -- a bare `python` outside the conda env has neither, collection
# fails, and the Python counts read n/a. $PYTHON overrides; otherwise take it
# from CMakeCache (FindPython's internal entry, then pybind11's), then fall back.
py_exe="${PYTHON:-}"
if [ -z "${py_exe}" ] && [ -f "${BUILD_DIR}/CMakeCache.txt" ]; then
    py_exe=$(sed -n 's/^_Python_EXECUTABLE:INTERNAL=//p'              "${BUILD_DIR}/CMakeCache.txt" | head -1)
    [ -n "${py_exe}" ] || \
    py_exe=$(sed -n 's/^PYBIND11_PYTHON_EXECUTABLE_LAST:INTERNAL=//p' "${BUILD_DIR}/CMakeCache.txt" | head -1)
fi
if [ -z "${py_exe}" ] || [ ! -x "${py_exe}" ]; then
    py_exe=$(command -v python3 || command -v python || true)
fi
if [ -z "${py_exe}" ]; then
    echo "count_tests.sh: no python interpreter found (set PYTHON)" >&2
    exit 1
fi

exec "${py_exe}" "${SCRIPT_DIR}/count_tests.py" "$@"
