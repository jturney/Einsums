#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""Python package shell for einsums.

Importing ``einsums``, or any subpackage like ``einsums.rc``, loads the
compiled extension ``einsums._core`` so that its bindings, both types and
functions, are registered immediately. This is what lets an external module
that merely receives an einsums object, such as psi4 returning a
``TiledRuntimeTensor``, work after a plain ``import einsums``, with no need
to ``import einsums._core`` explicitly.

Loading ``_core`` only registers the bindings; it does NOT start the C++
runtime. Runtime startup through ``einsums::initialize`` is deferred to the
first real use via :func:`_ensure_initialized`, so ``einsums.rc`` can still be
configured first and is read at init time.

Typical usage::

    import einsums.rc
    einsums.rc.threads = 8         # optional pre-init config

    import einsums
    einsums.gemm(...)              # runtime initializes here, using rc

``import einsums.rc`` is optional. ``einsums.rc`` is always present with
default ``None`` values, and the runtime initializes from those defaults
on first use if nothing was configured.
"""

import importlib as _importlib
import itertools as _itertools
import numbers as _numbers
import os as _os
import sys as _sys

from . import rc  # noqa: F401  (exposed as einsums.rc)
from .rc import LogLevel  # noqa: F401  (exposed as einsums.LogLevel)

# ----------------------------------------------------------------------
# Command-line options
# ----------------------------------------------------------------------
# A C++ program forwards its argv to einsums::initialize, so ``--einsums:*``
# flags work out of the box. A Python process has no such handoff: the runtime
# is started from einsums.rc (see PyEinsumsMain.cpp::argv_from_rc), so a flag
# typed on the python command line used to be silently ignored -- including
# ``--einsums:debug:no-attach-debugger``, whose absence turns a crash into a
# process that hangs forever waiting for a debugger.
#
# Claim the ``--einsums:`` namespace here, at IMPORT time, and hand the flags to
# the runtime at init. Import time is deliberate: it is deterministic and
# happens before the script parses its own arguments, whereas runtime startup is
# lazy (first real use) and could land either side of an argparse call.
#
# The flags are REMOVED from sys.argv so scripts using argparse do not fail on
# unrecognized arguments; read einsums.cli_options if you need to see them.
def _extract_cli_options(argv: list[str]) -> list[str]:
    """Pull ``--einsums:*`` tokens out of *argv* (mutating it) and return them."""
    taken = [a for a in argv[1:] if a.startswith("--einsums:")]
    if taken:
        argv[:] = [argv[0]] + [a for a in argv[1:] if not a.startswith("--einsums:")]
    return taken


#: ``--einsums:*`` flags claimed from the command line at import, in order.
cli_options: list[str] = _extract_cli_options(_sys.argv)

# ----------------------------------------------------------------------
# Windows DLL search path
# ----------------------------------------------------------------------
# Since CPython 3.8 the dependent DLLs of an extension module are resolved
# only from the directory holding the extension, the directories registered
# with os.add_dll_directory, and the system directories. PATH and the working
# directory are deliberately not searched, so an activated conda environment
# is not enough: Einsums.dll's own dependencies (BLAS, HDF5, fmt) live in
# ``<env>/Library/bin`` and would not be found. Register the directories that
# can hold them before _core is imported.
#
# Einsums.dll itself is copied next to _core by the build (see
# einsums_finalize_pybind), which is what a redistributable layout wants
# anyway; these entries cover its dependencies and any out-of-tree layout.
_dll_directory_handles = []


def _add_dll_directories() -> None:
    """Register the directories holding the DLLs ``_core`` links against."""
    candidates = []
    # Escape hatch, and how a build tree points at its own bin directory.
    override = _os.environ.get("EINSUMS_DLL_PATH")
    if override:
        candidates.extend(p for p in override.split(_os.pathsep) if p)
    here = _os.path.dirname(_os.path.abspath(__file__))
    # Installed layout: <prefix>/lib/einsums next to <prefix>/bin.
    candidates.append(_os.path.join(here, _os.pardir, _os.pardir, "bin"))
    # conda keeps the third-party DLLs here.
    candidates.append(_os.path.join(_sys.prefix, "Library", "bin"))

    seen = set()
    for candidate in candidates:
        path = _os.path.normpath(candidate)
        if path in seen or not _os.path.isdir(path):
            continue
        seen.add(path)
        try:
            # The returned handle removes the directory again when it is
            # closed or collected, so it has to outlive the import below.
            _dll_directory_handles.append(_os.add_dll_directory(path))
        except OSError:
            pass


if _sys.platform == "win32":
    _add_dll_directories()

# Eager-load the compiled extension so its bindings are registered as soon as
# the package is imported. This only registers types and functions; _core's
# module init does not start the runtime, as described in PyEinsumsMain.cpp.
# Runtime startup is deferred to _ensure_initialized() on first real use.
from . import _core as _core  # noqa: F401


def _ensure_initialized() -> None:
    """Start the einsums runtime from ``einsums.rc`` on first real use.

    Idempotent: ``_core._initialize_from_rc()`` no-ops once the runtime is
    running. Called lazily rather than at import time so that ``einsums.rc``
    settings made after ``import einsums`` but before the first compute still
    take effect.

    Any ``--einsums:*`` flags claimed from the command line at import
    (:data:`cli_options`) are appended after the rc-derived flags, so an
    explicit command-line flag overrides the same setting made through rc.
    """
    _core._initialize_from_rc(cli_options)


# ----------------------------------------------------------------------
# Version / build metadata
# ----------------------------------------------------------------------
# ``__version__`` and ``version_info`` follow Python convention: PEP 396 and
# a sys.version_info-style tuple. ``build_info()`` returns the heavier
# build-time metadata as a dict. It is kept callable to defer the C++ call to
# ``_core._version.*`` until someone actually asks for it.
#
# Importing this module does NOT load ``_core``; the compiled extension
# is touched lazily on first access via PEP 562.


def _load_version() -> tuple[str, tuple[int, int, int, str]]:
    """Pull version string + info tuple from the compiled ``_core._version``.

    Returns ``(__version__, version_info)``. Cached at module import for
    cheap repeat lookups, though the call itself fires ``_core``, and thus
    ``einsums::initialize``, the first time it's invoked.
    """
    v = _importlib.import_module("._core._version", __name__)
    return v.full_version_as_string(), (
        v.major_version(),
        v.minor_version(),
        v.patch_version(),
        v.tag(),
    )


def set_log_level(level) -> None:
    """Set the einsums runtime log level.

    Accepts either an :class:`einsums.LogLevel` enum member or an integer
    in the spdlog range ``0..6`` (TRACE..OFF). Out-of-range integers are
    clamped by spdlog. Compile-time disablement takes precedence:
    ``set_log_level(LogLevel.TRACE)`` cannot re-enable TRACE messages in
    a Release build.
    """
    _ensure_initialized()
    if isinstance(level, LogLevel):
        level = level.value
    _core.set_log_level(int(level))


def get_log_level() -> "LogLevel":
    """Return the current einsums runtime log level as a :class:`LogLevel`.

    Falls back to the raw integer if the current level doesn't map to a
    :class:`LogLevel` member, as with spdlog's CRITICAL and OFF, which the
    Python enum doesn't expose yet.
    """
    _ensure_initialized()
    raw = _core.get_log_level()
    try:
        return LogLevel(raw)
    except ValueError:
        return raw


def build_info() -> dict[str, str]:
    """Return a dict of build-time metadata.

    Keys: ``version``, ``type``, ``date_time``, ``configuration``,
    ``full``. Values mirror the corresponding ``einsums::*`` C++ helpers
    in ``Einsums/Version.hpp``. The build type and timestamp are
    captured at compile time, so the dict is constant across the
    lifetime of a process.
    """
    v = _importlib.import_module("._core._version", __name__)
    return {
        "version":       v.full_version_as_string(),
        "type":          v.build_type(),
        "date_time":     v.build_date_time(),
        "configuration": v.configuration_string(),
        "full":          v.full_build_string(),
    }


# ----------------------------------------------------------------------
# Capture-aware __getitem__ on RuntimeTensor classes
# ----------------------------------------------------------------------
# Outside of a graph capture, ``t[1:3, :]`` returns a non-graph
# RuntimeTensorView via the codegen's index protocol, the same behavior
# numpy users expect. Inside ``with cg.capture(g):`` though, that view
# isn't registered with the graph, so subsequent ops on it would see an
# off-graph tensor or fail to find it as a slot.
#
# We monkey-patch __getitem__ on each RuntimeTensor class once at _core
# load time so slice-only access inside capture routes through
# ``cg.view`` automatically. The view it returns aliases the parent, with
# TensorHandle::aliases set, so reads and writes through it propagate
# correctly. Anything we can't translate, such as integer indices, strided
# slices, or mismatched arity, raises a clear error so the user knows to
# either drop out of capture or use ``cg.view`` directly with a custom
# axis spec.

_RUNTIME_TENSOR_CLASS_NAMES = ("RuntimeTensorF", "RuntimeTensorD", "RuntimeTensorC", "RuntimeTensorZ")
# Views need the same capture-aware __getitem__: slicing a view such as
# ``(A.T)[1:]`` must also route through ``cg.view`` so the resulting
# sub-view aliases the parent chain. Without this it falls back to a raw
# eager slice with ``aliases == 0``, which is invisible to the scheduler.
# The scheduler can then reorder a read of it ahead of an in-place write to
# the owning tensor (bug-optimizer-scale-view-alias).
_RUNTIME_TENSOR_VIEW_CLASS_NAMES = ("RuntimeTensorViewF", "RuntimeTensorViewD", "RuntimeTensorViewC", "RuntimeTensorViewZ")
_runtime_tensor_getitem_patched = False

#: The ``einsums.graph`` module, resolved on first use and remembered.
_graph_module = None


def _capture_module():
    """Import ``einsums.graph`` once and cache it.

    The import has to be deferred - graph.py imports _core, which imports this
    module, so doing it at module load is a cycle - but deferring it is not the
    same as repeating it. ``__getitem__`` below is on the hot path of every
    graph capture, hit 18342 times building one DLPNO-MP2 iteration body on a
    six-monomer water chain, and re-entering the import machinery on each call
    costs more than the capture check it is there to guard.
    """
    global _graph_module
    if _graph_module is None:
        from . import graph
        _graph_module = graph
    return _graph_module


def _make_capture_aware_getitem(orig_getitem):
    """Wrap a RuntimeTensor's __getitem__ to dispatch to ``cg.view`` when
    we're inside a graph capture and the key is a pure slice expression."""

    def wrapper(self, key):
        _g = _graph_module or _capture_module()
        ctx = _g.CaptureContext.current()
        if not ctx.is_capturing():
            return orig_getitem(self, key)

        # Normalize key to a tuple.
        key_tuple = key if isinstance(key, tuple) else (key,)
        rank = self.rank()

        # Expand a single Ellipsis to enough full slices to fill the rank.
        if any(k is Ellipsis for k in key_tuple):
            n_ellipsis = sum(1 for k in key_tuple if k is Ellipsis)
            if n_ellipsis > 1:
                raise IndexError("only one Ellipsis allowed in index")
            ellipsis_pos = next(i for i, k in enumerate(key_tuple) if k is Ellipsis)
            n_explicit = len(key_tuple) - 1
            n_fill = rank - n_explicit
            if n_fill < 0:
                raise IndexError(
                    f"too many indices for tensor of rank {rank}: got {n_explicit} explicit + Ellipsis"
                )
            key_tuple = (
                key_tuple[:ellipsis_pos]
                + (slice(None),) * n_fill
                + key_tuple[ellipsis_pos + 1 :]
            )

        # A key shorter than the rank has implicit trailing ':' (numpy).
        if len(key_tuple) < rank:
            key_tuple = key_tuple + (slice(None),) * (rank - len(key_tuple))
        if len(key_tuple) != rank:
            raise IndexError(
                f"too many indices for tensor of rank {rank}: got {len(key_tuple)}"
            )

        # Build one (kind, a, b) spec per axis: 0=full, 1=range[a,b), 2=drop@a.
        specs = []
        has_drop = False
        for axis, k in enumerate(key_tuple):
            if isinstance(k, slice):
                if k.step is not None and k.step != 1:
                    raise IndexError(
                        f"cg.view auto-dispatch: axis {axis} has step={k.step}; only step=1 slices are supported"
                    )
                if k.start is None and k.stop is None:
                    specs.append((0, 0, 0))  # full axis
                else:
                    lo = 0 if k.start is None else int(k.start)
                    hi = self.dim(axis) if k.stop is None else int(k.stop)
                    specs.append((1, lo, hi))
            elif isinstance(k, int):
                dim = self.dim(axis)
                if k < -dim or k >= dim:
                    raise IndexError(f"index {k} out of bounds for axis {axis} with size {dim}")
                specs.append((2, k % dim, 0))  # drop (normalize negatives)
                has_drop = True
            else:
                raise IndexError(
                    f"cg.view auto-dispatch: unsupported index type {type(k).__name__} at axis {axis}"
                )

        # Rank-reducing (any int index) -> view_indexed (Drop); else the
        # rank-preserving cg.view path (unchanged).
        if has_drop:
            return _g.view_indexed(self, specs)
        return _g.view(self, [(-1, -1) if kind == 0 else (a, b) for (kind, a, b) in specs])

    return wrapper


def _patch_runtime_tensor_getitem(core):
    """Install the capture-aware ``__getitem__`` on each RuntimeTensor class.

    Idempotent: the global ``_runtime_tensor_getitem_patched`` flag
    prevents double-wrapping, which would deepen the call stack and
    confuse error reporting.
    """
    global _runtime_tensor_getitem_patched
    if _runtime_tensor_getitem_patched:
        return
    for cls_name in _RUNTIME_TENSOR_CLASS_NAMES + _RUNTIME_TENSOR_VIEW_CLASS_NAMES:
        cls = getattr(core, cls_name, None)
        if cls is None:
            continue
        orig = cls.__getitem__
        cls.__getitem__ = _make_capture_aware_getitem(orig)
    _runtime_tensor_getitem_patched = True


# ----------------------------------------------------------------------
# __setitem__ for sub-view assignment (A[block] = value)
# ----------------------------------------------------------------------
# The codegen binds __setitem__ for full-element scalar writes like A[1,2] = x.
# This wrapper adds the partial and slice cases such as A[i] = vec,
# A[1:3, :] = mat, and A[...] = B. It resolves the target sub-view via
# __getitem__, coerces the RHS to an einsums tensor of the matching shape, and
# copies it in with axpby. A tensor RHS is used directly, a scalar becomes a
# full(...) block, and an array-like is ingested with asarray. axpby is both
# stride-aware, which matters because sub-views of a column-major tensor are
# strided, and capture-aware. Full-element writes still fall through to the
# bound scalar setter.

_runtime_tensor_setitem_patched = False


def _assignment_target_shape(self, key):
    """Result shape of ``self[key]`` computed from the key + parent dims.

    Used instead of reading ``self[key].shape`` because under capture the
    sub-view's dims are a placeholder, the full parent, until execute; only
    the parent's own dims are known at capture time. Supports contiguous
    step==1 slices and rank-reducing int indices only."""
    rank = self.rank()
    kt = key if isinstance(key, tuple) else (key,)
    if any(k is Ellipsis for k in kt):
        pos = next(i for i, k in enumerate(kt) if k is Ellipsis)
        n_fill = rank - (len(kt) - 1)
        kt = kt[:pos] + (slice(None),) * n_fill + kt[pos + 1:]
    elif len(kt) < rank:
        kt = kt + (slice(None),) * (rank - len(kt))  # implicit trailing ':'
    shape = []
    for axis, k in enumerate(kt):
        if isinstance(k, int):
            continue  # rank-reducing index drops this axis
        if isinstance(k, slice):
            start, stop, step = k.indices(self.dim(axis))
            if step != 1:
                raise IndexError(f"assignment: axis {axis} step={step}; only step==1 supported")
            shape.append(stop - start)
        else:
            raise IndexError(f"assignment: unsupported index type {type(k).__name__} at axis {axis}")
    return tuple(shape)


def _make_setitem(orig_setitem):
    def wrapper(self, key, value):
        key_tuple = key if isinstance(key, tuple) else (key,)
        # int indices reduce rank; a result rank of 0 is a single element.
        n_int = sum(1 for k in key_tuple if isinstance(k, int))
        if self.rank() - n_int <= 0:
            return orig_setitem(self, key, value)  # scalar element write

        tshape = _assignment_target_shape(self, key)  # real shape (capture-safe)
        sub = self[key]  # capture-aware __getitem__ -> a sub-view aliasing self
        sub_dtype = _DTYPE_SUFFIX[type(sub).__name__[-1]]

        if _is_einsums_tensor(value):
            rhs = value
        elif isinstance(value, _numbers.Number):
            rhs = full(tshape, value, dtype=sub_dtype)
        else:
            rhs = asarray(value, dtype=sub_dtype)

        if _tensor_shape(rhs) != tshape:
            raise ValueError(
                f"shape mismatch in assignment: target {tshape} <- {_tensor_shape(rhs)}"
            )
        if _is_einsums_tensor(value) and _dtype_for_class(type(value)) != _dtype_for_class(type(sub)):
            raise TypeError(
                f"dtype mismatch in assignment: target {sub_dtype} <- {_dtype_for_class(type(value))}"
            )
        _core.linalg.axpby(1.0, rhs, 0.0, sub)  # sub = rhs (sub aliases self)

    return wrapper


_BORROW_DTYPES = {
    "RuntimeTensorF": "float32",
    "RuntimeTensorD": "float64",
    "RuntimeTensorC": "complex64",
    "RuntimeTensorZ": "complex128",
}


def _make_borrow(core, dtype):
    def borrow(cls, name, source):
        """Return a tensor over ``source``'s memory, with no copy.

        ``source`` is anything with the buffer protocol (a numpy array, a psi4
        Matrix's array) holding this class's element type, C-contiguous and
        writable. Einsums tensors are column-major, so an array of shape
        ``(m, n, ..., s)`` is read in place as the tensor of dims
        ``(s, ..., n, m)``: index it, and write einsum specs, with the axes
        reversed.

        The tensor does not own its memory. It keeps ``source`` alive, and so
        does any graph that captured it, for as long as either exists; an
        operation that writes the tensor writes ``source``.

        Raises ``TypeError`` when ``source`` exports no buffer or holds
        another element type, and ``ValueError`` when the buffer is
        read-only or not C-contiguous: a borrow never copies or converts.
        Use :func:`einsums.asarray` for a copy.
        """
        return core._borrow_tensor(str(name), source, dtype)

    return classmethod(borrow)


def _patch_runtime_tensor_borrow(core):
    """Install ``borrow`` on each RuntimeTensor class (idempotent)."""
    for cls_name, dtype in _BORROW_DTYPES.items():
        cls = getattr(core, cls_name, None)
        if cls is not None and "borrow" not in cls.__dict__:
            cls.borrow = _make_borrow(core, dtype)


def _patch_runtime_tensor_setitem(core):
    """Install sub-view-aware ``__setitem__`` on each RuntimeTensor class.

    Views (``RuntimeTensorView{F,D,C,Z}``) are patched too, symmetric with
    the capture-aware ``__getitem__``, so slice-assignment into a view of a
    view such as ``(A.T)[1:] = X`` resolves the target through ``cg.view`` and
    aliases the parent chain. Without it the write would take the eager raw
    path with ``aliases == 0``, the write-side twin of
    bug-optimizer-scale-view-alias."""
    global _runtime_tensor_setitem_patched
    if _runtime_tensor_setitem_patched:
        return
    for cls_name in _RUNTIME_TENSOR_CLASS_NAMES + _RUNTIME_TENSOR_VIEW_CLASS_NAMES:
        cls = getattr(core, cls_name, None)
        if cls is None or not hasattr(cls, "__setitem__"):
            continue
        cls.__setitem__ = _make_setitem(cls.__setitem__)
    _runtime_tensor_setitem_patched = True


# ----------------------------------------------------------------------
# A[o, v, ...] sugar for tiled tensors
# ----------------------------------------------------------------------
# TiledRuntimeTensor.view([s0, s1, ...]) takes one IndexSpace per axis and
# returns a TiledRuntimeTensorView. We add subscript sugar so the natural
# ``A[o, v, o, v]``, one IndexSpace per axis, maps onto it. This matches how
# users think about occupied and virtual orbital blocks per irrep.

_TILED_TENSOR_CLASS_NAMES = ("TiledRuntimeTensorF", "TiledRuntimeTensorD", "TiledRuntimeTensorC", "TiledRuntimeTensorZ")
_tiled_tensor_getitem_patched = False


def _tiled_getitem(self, key):
    spaces = list(key) if isinstance(key, tuple) else [key]
    return self.view(spaces)


def _patch_tiled_tensor_getitem(core):
    """Install ``__getitem__`` -> ``view`` on each TiledRuntimeTensor class,
    plus the minimal numpy-parity attributes that make sense for a tiled
    tensor (``shape``/``ndim``/``dtype``, all derivable from rank()/dim()
    and the class-name suffix). The rest of the dense ergonomics layer
    (``.T``, ``__array__``, ``copy``, ...) needs a single dense buffer and
    is deliberately NOT installed."""
    global _tiled_tensor_getitem_patched
    if _tiled_tensor_getitem_patched:
        return
    for cls_name in _TILED_TENSOR_CLASS_NAMES:
        cls = getattr(core, cls_name, None)
        if cls is None:
            continue
        cls.__getitem__ = _tiled_getitem
        cls.shape = property(_tensor_shape)
        cls.ndim = property(_tensor_ndim)
        cls.dtype = property(_tensor_dtype)
    _tiled_tensor_getitem_patched = True


# ----------------------------------------------------------------------
# numpy-parity ergonomics on RuntimeTensor / RuntimeTensorView
# ----------------------------------------------------------------------
# The compiled tensor classes already implement the buffer protocol, so
# ``np.asarray(t)`` is zero-copy. What they lack is the thin attribute
# layer numpy users reach for reflexively: ``.shape``, ``.ndim``,
# ``.dtype``, ``.T``, ``len(t)``, a useful ``repr``, an explicit
# ``__array__``, and ``@`` for matmul. We install those here, in Python,
# rather than growing the C++ surface. They are pure conveniences built
# on the handful of methods the bindings already expose: ``rank``,
# ``dim``, ``transpose_view``, and ``name`` where present.
#
# Crucially, ``@`` is NOT delegated to numpy: it dispatches to
# ``einsums.linalg.gemm`` so the operation stays on Einsums code paths,
# and it is recorded into the active graph when inside ``cg.capture``.

# Class-name suffix -> numpy dtype. RuntimeTensor{F,D,C,Z} and the View
# variants share the BLAS-style letter: F=float32, D=float64,
# C=complex64, Z=complex128.
_DTYPE_SUFFIX = {"F": "float32", "D": "float64", "C": "complex64", "Z": "complex128"}

_NUMPY_ERGONOMICS_CLASS_NAMES = _RUNTIME_TENSOR_CLASS_NAMES + (
    "RuntimeTensorViewF", "RuntimeTensorViewD", "RuntimeTensorViewC", "RuntimeTensorViewZ",
)
_numpy_ergonomics_patched = False


def _np():
    """Import numpy lazily.

    The ergonomics layer is numpy-interop sugar, so it's reasonable to
    require numpy only when one of these attributes is actually touched,
    keeping ``import einsums`` free of a hard numpy dependency.
    """
    import numpy as np  # noqa: PLC0415
    return np


def _dtype_for_class(cls):
    """numpy dtype for a RuntimeTensor(View) class, keyed on its trailing letter."""
    suffix = cls.__name__[-1]
    name = _DTYPE_SUFFIX.get(suffix)
    if name is None:
        raise TypeError(f"cannot infer dtype for {cls.__name__!r}")
    return _np().dtype(name)


def _tensor_shape(self):
    """``.shape`` -> tuple of axis sizes, built from rank()/dim() so it
    works identically on tensors and views (views don't expose dims())."""
    return tuple(int(self.dim(i)) for i in range(self.rank()))


def _tensor_ndim(self):
    return int(self.rank())


def _tensor_dtype(self):
    return _dtype_for_class(type(self))


def _tensor_T(self):
    """``.T`` -> zero-copy reversed-axis view.

    Outside capture this is the C++ ``transpose_view``, which is
    KEEP_ALIVE-tied to this tensor's storage. Inside ``cg.capture`` that raw
    transpose view is invisible to the graph: it shares the parent's data
    pointer, so the capture machinery resolves it to the parent's slot with
    non-transposed dims, a latent crash. So when capturing we route through
    ``cg.permute_view``, which records a graph-registered, parent-aliasing
    view with the correct reversed dims and strides that captured ops can
    safely consume."""
    _g = _importlib.import_module("einsums.graph")
    if _g.current_graph() is not None:
        rank = self.rank()
        return _g.permute_view(self, list(range(rank - 1, -1, -1)))
    return self.transpose_view()


def _permuted_view(self, perm):
    """Zero-copy axis-permuted view, graph-aware.

    Inside ``cg.capture`` this routes through ``cg.permute_view``, which is
    graph-registered and parent-aliasing; eagerly it uses the C++
    ``permute_view`` method. Backs ``.transpose`` and ``.swapaxes``."""
    _g = _importlib.import_module("einsums.graph")
    if _g.current_graph() is not None:
        return _g.permute_view(self, perm)
    return self.permute_view(perm)


def _normalize_axes(self, axes):
    """Resolve numpy-style ``transpose`` axis args to a perm list.

    Accepts ``transpose()``, which reverses the axes as numpy does by
    default, as well as ``transpose(0, 2, 1)`` or ``transpose((0, 2, 1))``.
    Negative axes are allowed."""
    rank = self.rank()
    if len(axes) == 0:
        return list(range(rank - 1, -1, -1))
    if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
        axes = tuple(axes[0])
    if len(axes) != rank:
        raise ValueError(f".transpose(): got {len(axes)} axes for a rank-{rank} tensor")
    perm = [int(a) % rank for a in axes]
    if sorted(perm) != list(range(rank)):
        raise ValueError(f".transpose(): {tuple(axes)} is not a permutation of 0..{rank - 1}")
    return perm


def _tensor_transpose(self, *axes):
    """``A.transpose(*axes)``: zero-copy permuted view with numpy semantics."""
    return _permuted_view(self, _normalize_axes(self, axes))


def _tensor_swapaxes(self, axis1, axis2):
    """``A.swapaxes(i, j)``: zero-copy view with two axes exchanged."""
    rank = self.rank()
    perm = list(range(rank))
    perm[axis1 % rank], perm[axis2 % rank] = perm[axis2 % rank], perm[axis1 % rank]
    return _permuted_view(self, perm)


def _tensor_copy(self):
    """``A.copy()``: a fresh dense tensor holding a copy of A, like numpy."""
    return _copy_of(self, f"{getattr(self, 'name', 'A')}_copy")


# Trailing class-name letter: F/D are already real and map to themselves; C/Z map
# to the matching real type.
_REAL_DTYPE_SUFFIX = {"F": "float32", "D": "float64", "C": "float32", "Z": "float64"}


def _is_complex_tensor(self):
    return type(self).__name__[-1] in ("C", "Z")


def _real_dtype_name(self):
    """Real-valued dtype name matching this tensor's precision (Z->float64, C->float32)."""
    return _REAL_DTYPE_SUFFIX[type(self).__name__[-1]]


def _tensor_conj(self):
    """``A.conj()`` returns a new tensor holding the complex conjugate of A.

    Follows numpy.conj semantics and returns a fresh tensor; for real dtypes this
    is just a copy. Graph-aware: inside ``cg.capture`` the copy and conjugation are
    recorded as graph nodes."""
    out = _copy_of(self, f"conj({getattr(self, 'name', 'A')})")
    _core.linalg.conj(out)  # in-place on the copy; no-op for real dtypes
    return out


def _tensor_real(self):
    """``A.real`` returns the real part as a new real-valued tensor, a copy if A is real."""
    if not _is_complex_tensor(self):
        return _tensor_copy(self)
    out = _alloc_output(f"real({getattr(self, 'name', 'A')})", list(self.shape), _real_dtype_name(self))
    _core.linalg.real(out, self)
    return out


def _tensor_imag(self):
    """``A.imag`` returns the imaginary part as a new real-valued tensor, zeros if A is real."""
    out = _alloc_output(f"imag({getattr(self, 'name', 'A')})", list(self.shape), _real_dtype_name(self))
    if _is_complex_tensor(self):
        _core.linalg.imag(out, self)
    return out


def _tensor_abs(self):
    """``abs(A)`` returns the element-wise magnitude as a new real-valued tensor."""
    out = _alloc_output(f"abs({getattr(self, 'name', 'A')})", list(self.shape), _real_dtype_name(self))
    _core.linalg.abs(out, self)
    return out


def _tensor_H(self):
    """``A.H`` is the conjugate-transpose, or adjoint: reverse axes then conjugate.

    Returns a fresh owning tensor rather than a view. It copies the transpose of
    ``self`` then conjugates in place, since conj(A^T) == A^H. Materializing avoids
    handing back a view of a temporary, which would dangle after graph execute; the
    only intermediate view is over ``self``, which is always alive. Graph-aware: the
    transpose-copy and the conjugation are recorded as nodes inside cg.capture."""
    out = _tensor_copy(_tensor_T(self))
    _core.linalg.conj(out)
    return out


def _is_capturing():
    """True when inside ``cg.capture`` (see _alloc_output for the import note)."""
    return _importlib.import_module("einsums.graph").current_graph() is not None


def _tensor_sum(self):
    """``A.sum()`` -> sum of all elements (einsums.linalg.sum).

    Eager mode returns a Python scalar. Inside ``cg.capture`` it returns a
    graph ``[1]`` tensor whose element you read after execute. Works on
    views."""
    dtype_name = _DTYPE_SUFFIX[type(self).__name__[-1]]
    out = _alloc_output(f"sum({getattr(self, 'name', 'A')})", [1], dtype_name)
    _core.linalg.sum(out, self)
    return out if _is_capturing() else out[0]


def _tensor_mean(self):
    """``A.mean()`` -> sum / size."""
    n = self.size  # `size` is a property, not a method
    if n == 0:
        raise ValueError("mean of an empty tensor")
    s = _tensor_sum(self)
    if _is_capturing():
        _core.linalg.scale(1.0 / n, s)  # s is a graph [1] tensor
        return s
    return s / n


def _tensor_max(self):
    """``A.max()`` -> maximum element (real dtypes; einsums.linalg.max).

    Complex has no natural ordering, so use ``linalg.norm(MAXABS, A)`` for the
    largest magnitude. Eager returns a scalar; capture returns a graph ``[1]``."""
    dtype_name = _DTYPE_SUFFIX[type(self).__name__[-1]]
    if dtype_name.startswith("complex"):
        raise TypeError(
            "einsums '.max()' is not defined for complex tensors; "
            "use einsums.linalg.norm(einsums.linalg.Norm.MAXABS, A) for the largest magnitude"
        )
    out = _alloc_output(f"max({getattr(self, 'name', 'A')})", [1], dtype_name)
    _core.linalg.max(out, self)
    return out if _is_capturing() else out[0]


def _tensor_min(self):
    """``A.min()`` -> minimum element (real dtypes; einsums.linalg.min).

    The partner of ``A.max()``: NaN anywhere gives NaN, as ``numpy.min`` does.
    Eager returns a scalar; capture returns a graph ``[1]``."""
    dtype_name = _DTYPE_SUFFIX[type(self).__name__[-1]]
    if dtype_name.startswith("complex"):
        raise TypeError(
            "einsums '.min()' is not defined for complex tensors; "
            "complex numbers have no order"
        )
    out = _alloc_output(f"min({getattr(self, 'name', 'A')})", [1], dtype_name)
    _core.linalg.min(out, self)
    return out if _is_capturing() else out[0]


def _tensor_len(self):
    rank = self.rank()
    if rank == 0:
        raise TypeError("len() of unsized (rank-0) tensor")
    return int(self.dim(0))


def _tensor_repr(self):
    cls = type(self).__name__
    shape = _tensor_shape(self)
    dtype = _DTYPE_SUFFIX.get(cls[-1], "?")
    name = getattr(self, "name", None)
    if isinstance(name, str) and name:
        return f"{cls}(name={name!r}, shape={shape}, dtype={dtype})"
    return f"{cls}(shape={shape}, dtype={dtype})"


def _tensor_array(self, dtype=None, copy=None):
    """numpy's ``__array__`` protocol.

    Goes through ``memoryview(self)``, the buffer protocol, rather than
    ``np.asarray(self)``, since the latter would re-enter this very method and
    recurse. The base result aliases tensor storage; we only copy when
    numpy asks via ``copy=True`` or a dtype cast forces it.
    """
    np = _np()
    arr = np.asarray(memoryview(self))
    if dtype is not None:
        arr = arr.astype(dtype, copy=bool(copy))
    elif copy:
        arr = arr.copy()
    return arr


def _is_einsums_tensor(obj):
    return type(obj).__name__ in _NUMPY_ERGONOMICS_CLASS_NAMES


def _alloc_output(name, shape, dtype_name):
    """Allocate a fresh zero output tensor for an operator result.

    Inside ``cg.capture`` the output must be owned by the active graph
    via ``graph.create_zero_tensor`` so it outlives ``graph.execute()``. A
    process-owned tensor can be garbage-collected mid-chain, for instance the
    first intermediate of ``(A + B) - A``, which the executor reports as
    "tensor ... appears to have been destroyed". Outside capture, eager
    process-owned allocation is correct.
    """
    # NB: ``from . import graph`` would hit this package's __getattr__, which
    # forwards "graph" to the C-extension ``_core.graph``. That submodule has
    # CaptureContext but NOT current_graph, so we use import_module to resolve
    # the real Python shell ``einsums/graph.py``.
    _g = _importlib.import_module("einsums.graph")
    g = _g.current_graph()
    if g is not None:
        # intermediate=False: the caller gets a Python handle to this result and
        # may read it after execute(), so DeadNodeElimination must not prune its
        # producer even when nothing downstream in the graph consumes it.
        return g.create_zero_tensor(name, [int(s) for s in shape], dtype=dtype_name, intermediate=False)
    return _core.create_zero_tensor(name, [int(s) for s in shape], dtype=dtype_name)


def _tensor_matmul(self, other):
    """``A @ B`` -> einsums gemm (matrix-matrix) or gemv (matrix-vector).

    Stays on Einsums code paths instead of falling through to numpy. When
    invoked inside ``with cg.capture(g):`` the gemm/gemv call is recorded
    into the active graph, because the C++ capture context intercepts it, so
    ``@`` composes inside a captured workflow. Supported, matching numpy:
      * (m,k) @ (k,n) -> (m,n)   gemm
      * (m,k) @ (k,)  -> (m,)    gemv
      * (k,)  @ (k,n) -> (n,)    gemv, computing A^T x
    Two vectors form an inner product and raise, directing you to
    einsums.linalg.dot; higher, batched ranks are not supported. dtypes must
    match.
    """
    if not _is_einsums_tensor(other):
        raise TypeError(
            "einsums '@' supports only another einsums tensor/view on the "
            f"right-hand side, got {type(other).__name__!r}. Convert it to an "
            "einsums tensor first to keep the operation on Einsums."
        )
    if _dtype_for_class(type(self)) != _dtype_for_class(type(other)):
        raise TypeError(
            f"einsums '@' requires matching dtypes; got {_dtype_for_class(type(self))} "
            f"and {_dtype_for_class(type(other))}"
        )

    ra, rb = self.rank(), other.rank()
    dtype_name = _DTYPE_SUFFIX[type(self).__name__[-1]]
    out_name = f"{getattr(self, 'name', 'A')}@{getattr(other, 'name', 'B')}"

    if ra == 2 and rb == 2:  # matrix-matrix: gemm
        if self.dim(1) != other.dim(0):
            raise ValueError(f"matmul shape mismatch: {_tensor_shape(self)} @ {_tensor_shape(other)}")
        C = _alloc_output(out_name, [self.dim(0), other.dim(1)], dtype_name)
        _core.linalg.gemm(1.0, self, other, 0.0, C)  # beta=0 overwrites C's zero init
        return C

    if ra == 2 and rb == 1:  # matrix-vector: y = A x
        if self.dim(1) != other.dim(0):
            raise ValueError(f"matvec shape mismatch: {_tensor_shape(self)} @ {_tensor_shape(other)}")
        y = _alloc_output(out_name, [self.dim(0)], dtype_name)
        _core.linalg.gemv(1.0, self, other, 0.0, y)
        return y

    if ra == 1 and rb == 2:  # vector-matrix: y = A^T x
        if self.dim(0) != other.dim(0):
            raise ValueError(f"vecmat shape mismatch: {_tensor_shape(self)} @ {_tensor_shape(other)}")
        y = _alloc_output(out_name, [other.dim(1)], dtype_name)
        _core.linalg.gemv(1.0, other, self, 0.0, y, trans_a=True)
        return y

    if ra == 1 and rb == 1:
        raise ValueError(
            "einsums '@' on two vectors is an inner product; use einsums.linalg.dot(v, w)"
        )
    raise ValueError(
        f"einsums '@' supports rank-2 @ rank-2 (gemm) and matrix-vector (gemv); "
        f"got rank {ra} @ rank {rb}"
    )


# ----------------------------------------------------------------------
# Tier-2 arithmetic operators -> einsums.linalg (axpy / scale / direct_product)
# ----------------------------------------------------------------------
# numpy-style operators that return a NEW tensor, never mutating their
# operands, and dispatch to Einsums BLAS-level ops rather than numpy:
#
#   A + B, A - B   -> two axpy into a fresh zero output
#   c * A, A * c   -> axpy(c, A, zeros)           (scalar scaling)
#   A * B          -> direct_product (element-wise / Hadamard, like numpy)
#   A / c          -> axpy(1/c, A, zeros)
#   -A, +A         -> axpy(±1, A, zeros)
#
# In-place forms map straight onto the in-place BLAS ops:
#   A += B, A -= B -> axpy(±1, B, A)
#   A *= c, A /= c -> scale(c | 1/c, A)
#
# All of these record into the active graph when used inside cg.capture,
# because the underlying axpy/scale/direct_product are capture-aware, exactly
# like __matmul__. Non-einsums, non-scalar operands raise TypeError so the
# operation never silently falls through to numpy; use np.asarray(t) to
# opt into numpy math explicitly.


def _same_shape(a, b):
    return a.rank() == b.rank() and all(a.dim(i) == b.dim(i) for i in range(a.rank()))


def _zeros_like(self, name):
    """Fresh, fully-allocated zero tensor matching self's shape and dtype.

    Always a dense RuntimeTensor (never a view), so it's a valid output
    target for axpy/scale/direct_product."""
    dtype_name = _DTYPE_SUFFIX[type(self).__name__[-1]]
    shape = [int(self.dim(i)) for i in range(self.rank())]
    return _alloc_output(name, shape, dtype_name)


def _require_same_shape(op, self, other):
    if not _same_shape(self, other):
        raise ValueError(
            f"shape mismatch for '{op}': {_tensor_shape(self)} vs {_tensor_shape(other)}"
        )


def _reject_operand(op, other):
    """Raise a clear TypeError for an unsupported operand so the op never
    silently leaves Einsums via numpy's buffer protocol. Reached only for
    operands that are neither an einsums tensor nor a scalar."""
    raise TypeError(
        f"einsums '{op}' expects an einsums tensor or a scalar, "
        f"got {type(other).__name__!r}. Use np.asarray(t) for numpy math."
    )


def _copy_of(self, name):
    """Fresh graph-/process-owned dense tensor holding a copy of self."""
    out = _zeros_like(self, name)
    _core.linalg.axpy(1.0, self, out)
    return out


def _tensor_add(self, other):
    # scalar -> in-place shift on a copy; tensor -> elementwise sum.
    if isinstance(other, _numbers.Number):
        out = _copy_of(self, f"{getattr(self, 'name', 'A')}+c")
        _core.linalg.shift(other, out)
        return out
    if not _is_einsums_tensor(other):
        _reject_operand("+", other)
    _require_same_shape("+", self, other)
    out = _zeros_like(self, f"{getattr(self, 'name', 'A')}+{getattr(other, 'name', 'B')}")
    _core.linalg.axpy(1.0, self, out)
    _core.linalg.axpy(1.0, other, out)
    return out


def _tensor_sub(self, other):
    if isinstance(other, _numbers.Number):
        out = _copy_of(self, f"{getattr(self, 'name', 'A')}-c")
        _core.linalg.shift(-other, out)
        return out
    if not _is_einsums_tensor(other):
        _reject_operand("-", other)
    _require_same_shape("-", self, other)
    out = _zeros_like(self, f"{getattr(self, 'name', 'A')}-{getattr(other, 'name', 'B')}")
    _core.linalg.axpy(1.0, self, out)
    _core.linalg.axpy(-1.0, other, out)
    return out


def _tensor_radd(self, other):
    # c + A == A + c (only the scalar case reaches __radd__).
    if isinstance(other, _numbers.Number):
        return _tensor_add(self, other)
    _reject_operand("+", other)


def _tensor_rsub(self, other):
    # c - A == (-A) + c.
    if isinstance(other, _numbers.Number):
        out = _zeros_like(self, f"c-{getattr(self, 'name', 'A')}")
        _core.linalg.axpy(-1.0, self, out)  # out = -A
        _core.linalg.shift(other, out)      # out = c - A
        return out
    _reject_operand("-", other)


def _tensor_mul(self, other):
    # scalar -> scaling; tensor -> element-wise (Hadamard), matching numpy '*'.
    if isinstance(other, _numbers.Number):
        out = _zeros_like(self, f"{getattr(self, 'name', 'A')}*c")
        _core.linalg.axpy(other, self, out)
        return out
    if _is_einsums_tensor(other):
        _require_same_shape("*", self, other)
        out = _zeros_like(self, f"{getattr(self, 'name', 'A')}*{getattr(other, 'name', 'B')}")
        _core.linalg.direct_product(1.0, self, other, 0.0, out)
        return out
    _reject_operand("*", other)


def _tensor_rmul(self, other):
    # c * A. Only the scalar case reaches here; tensor*tensor uses __mul__.
    if isinstance(other, _numbers.Number):
        return _tensor_mul(self, other)
    _reject_operand("*", other)


def _tensor_truediv(self, other):
    # scalar -> scaling by 1/c; tensor -> element-wise (Hadamard) quotient,
    # matching numpy '/'. The tensor case is capture-aware (records a graph
    # DirectDivision node), so `K / D` builds amplitude denominators with no
    # per-element reciprocal callback.
    if isinstance(other, _numbers.Number):
        out = _zeros_like(self, f"{getattr(self, 'name', 'A')}/c")
        _core.linalg.axpy(1.0 / other, self, out)
        return out
    if _is_einsums_tensor(other):
        _require_same_shape("/", self, other)
        out = _zeros_like(self, f"{getattr(self, 'name', 'A')}/{getattr(other, 'name', 'B')}")
        _core.linalg.direct_division(1.0, self, other, 0.0, out)
        return out
    _reject_operand("/", other)


def _tensor_neg(self):
    out = _zeros_like(self, f"-{getattr(self, 'name', 'A')}")
    _core.linalg.axpy(-1.0, self, out)
    return out


def _tensor_pos(self):
    # +A returns a copy (numpy semantics), not self.
    out = _zeros_like(self, f"{getattr(self, 'name', 'A')}")
    _core.linalg.axpy(1.0, self, out)
    return out


def _tensor_iadd(self, other):
    # scalar -> in-place shift (no allocation); tensor -> in-place axpy.
    if isinstance(other, _numbers.Number):
        _core.linalg.shift(other, self)
        return self
    if not _is_einsums_tensor(other):
        _reject_operand("+=", other)
    _require_same_shape("+=", self, other)
    _core.linalg.axpy(1.0, other, self)  # in place: self += other
    return self


def _tensor_isub(self, other):
    if isinstance(other, _numbers.Number):
        _core.linalg.shift(-other, self)
        return self
    if not _is_einsums_tensor(other):
        _reject_operand("-=", other)
    _require_same_shape("-=", self, other)
    _core.linalg.axpy(-1.0, other, self)
    return self


def _tensor_imul(self, other):
    # In-place scalar scaling only; tensor '*=' would need a self-aliased
    # direct_product, which we skip. Use `A = A * B` for element-wise.
    if isinstance(other, _numbers.Number):
        _core.linalg.scale(other, self)
        return self
    if _is_einsums_tensor(other):
        raise TypeError("in-place '*=' supports a scalar only; use `A = A * B` for element-wise")
    _reject_operand("*", other)


def _tensor_itruediv(self, other):
    if isinstance(other, _numbers.Number):
        _core.linalg.scale(1.0 / other, self)
        return self
    raise TypeError("in-place '/=' supports a scalar only")


def _patch_numpy_ergonomics(core):
    """Install the numpy-parity attributes on each RuntimeTensor(View) class.

    Idempotent. ``shape``/``ndim``/``dtype``/``T`` are read-only
    properties; the rest are plain methods (``__len__``, ``__repr__``,
    ``__array__``, ``__matmul__``)."""
    global _numpy_ergonomics_patched
    if _numpy_ergonomics_patched:
        return
    for cls_name in _NUMPY_ERGONOMICS_CLASS_NAMES:
        cls = getattr(core, cls_name, None)
        if cls is None:
            continue
        cls.shape = property(_tensor_shape)
        cls.ndim = property(_tensor_ndim)
        cls.dtype = property(_tensor_dtype)
        cls.T = property(_tensor_T)
        cls.__len__ = _tensor_len
        cls.__repr__ = _tensor_repr
        cls.__array__ = _tensor_array
        cls.transpose = _tensor_transpose
        cls.swapaxes = _tensor_swapaxes
        cls.copy = _tensor_copy
        cls.conj = _tensor_conj
        cls.real = property(_tensor_real)
        cls.imag = property(_tensor_imag)
        cls.H = property(_tensor_H)
        cls.adjoint = _tensor_H
        cls.__abs__ = _tensor_abs
        cls.sum = _tensor_sum
        cls.mean = _tensor_mean
        cls.max = _tensor_max
        cls.min = _tensor_min
        cls.__matmul__ = _tensor_matmul
        # Tier-2 arithmetic operators (dispatch to einsums.linalg).
        cls.__add__ = _tensor_add
        cls.__radd__ = _tensor_radd
        cls.__sub__ = _tensor_sub
        cls.__rsub__ = _tensor_rsub
        cls.__mul__ = _tensor_mul
        cls.__rmul__ = _tensor_rmul
        cls.__truediv__ = _tensor_truediv
        cls.__neg__ = _tensor_neg
        cls.__pos__ = _tensor_pos
        cls.__iadd__ = _tensor_iadd
        cls.__isub__ = _tensor_isub
        cls.__imul__ = _tensor_imul
        cls.__itruediv__ = _tensor_itruediv
    _numpy_ergonomics_patched = True


# ----------------------------------------------------------------------
# MemoryPool ergonomics
# ----------------------------------------------------------------------
# Carving is bound as free functions (``_core.pool_empty``) because the tensor
# factories live one module above the pool itself, so they cannot be members of
# the bound class. Attaching them here gives Python the surface the design
# describes, ``pool.empty(shape)``, with no C++ layering violation.
#
# The epoch gets ``with`` support the same way. ``__exit__`` closes only on the
# success path: ``close()`` raises when a carve made inside the scope is still
# held, and raising that on top of an exception already unwinding would hide the
# original failure. On the exception path the C++ destructor takes over, and it
# demotes rather than throws.


def _pool_empty(self, shape, dtype="float64", name=None):
    """Uninitialized tensor carved from this pool. Mirrors ``einsums.empty``."""
    return _core.pool_empty(self, name or "pool_empty", _normalize_shape(shape), dtype=_einsums_dtype_str(dtype))


def _pool_zeros(self, shape, dtype="float64", name=None):
    """Zero-filled tensor carved from this pool. Mirrors ``einsums.zeros``."""
    return _core.pool_zeros(self, name or "pool_zeros", _normalize_shape(shape), dtype=_einsums_dtype_str(dtype))


def _epoch_enter(self):
    return self


def _epoch_exit(self, exc_type, exc, tb):
    if exc_type is None:
        self.close()
    return False


_memory_pool_patched = False


def _patch_memory_pool(core):
    global _memory_pool_patched
    if _memory_pool_patched:
        return
    pool_cls = getattr(core, "MemoryPool", None)
    if pool_cls is not None:
        pool_cls.empty = _pool_empty
        pool_cls.zeros = _pool_zeros
    epoch_cls = getattr(core, "MemoryPoolEpoch", None)
    if epoch_cls is not None:
        epoch_cls.__enter__ = _epoch_enter
        epoch_cls.__exit__ = _epoch_exit
    _memory_pool_patched = True


_bootstrapped = False


def _bootstrap():
    """Start the runtime and install the Python-side patches.

    Idempotent. Called from ``__getattr__`` on the first compiled-symbol
    touch, and from the Tier-3 constructor aliases below. Those aliases are
    real module attributes, so they bypass ``__getattr__`` and must bootstrap
    themselves to guarantee the runtime is up and the numpy-ergonomics
    layer, such as ``.shape`` and ``@``, is on the returned tensor's class.

    Every call after the first that completes returns at once. The aliases and
    ``einsum`` call this on every use, and the steps below, each idempotent,
    cost 0.8 us together: more than a whole 4x4 contraction in C++.
    """
    global _bootstrapped
    if _bootstrapped:
        return
    _ensure_initialized()
    _patch_runtime_tensor_getitem(_core)
    _patch_runtime_tensor_setitem(_core)
    _patch_runtime_tensor_borrow(_core)
    _patch_tiled_tensor_getitem(_core)
    _patch_numpy_ergonomics(_core)
    _patch_memory_pool(_core)
    # Graph's conveniences live with the rest of the graph shell, and patch the class itself, so a
    # Graph reached through the compiled module has them too.
    _importlib.import_module("einsums.graph")._core()
    _bootstrapped = True


# ----------------------------------------------------------------------
# Tier-3 numpy-style constructor aliases
# ----------------------------------------------------------------------
# Familiar spellings such as einsums.zeros, ones, empty, full, eye, array,
# asarray, and the *_like variants, layered over create_zero_tensor and the
# buffer protocol. numpy conventions: shape first, then a ``dtype=`` keyword
# that takes a numpy dtype or string and defaults to float64. The
# einsums-specific ``name=`` is optional and defaults to the constructor name.
#
# einsums has four element types, and ``dtype`` is normalized to one of them:
# float32 stays float32, every other real type becomes float64, complex64
# stays, and every other complex becomes complex128. Allocation goes through
# _alloc_output so a constructor used inside cg.capture yields a graph-owned
# tensor, consistent with the operators.


def _normalize_shape(shape):
    """Accept an int or an iterable of ints (numpy-style) -> list[int]."""
    if isinstance(shape, _numbers.Integral):
        return [int(shape)]
    return [int(s) for s in shape]


def _einsums_dtype_str(dtype):
    """Map a dtype spec (string / np.dtype / Python type) to one of the
    four einsums dtype strings."""
    np = _np()
    dt = np.dtype(dtype)
    if dt == np.dtype("float32"):
        return "float32"
    if dt == np.dtype("complex64"):
        return "complex64"
    if np.issubdtype(dt, np.complexfloating):
        return "complex128"
    return "float64"


def zeros(shape, dtype="float64", name=None):
    """Zero-filled tensor of the given shape, like ``numpy.zeros``."""
    _bootstrap()
    return _alloc_output(name or "zeros", _normalize_shape(shape), _einsums_dtype_str(dtype))


def empty(shape, dtype="float64", name=None):
    """Uninitialized-tensor stand-in, like ``numpy.empty``.

    einsums has no uninitialized-allocation primitive, so this is
    currently zero-filled, which is safe but not the fastest. Kept for numpy
    parity and forward compatibility."""
    _bootstrap()
    return _alloc_output(name or "empty", _normalize_shape(shape), _einsums_dtype_str(dtype))


def full(shape, fill_value, dtype="float64", name=None):
    """Tensor filled with ``fill_value``, like ``numpy.full``."""
    _bootstrap()
    t = _alloc_output(name or "full", _normalize_shape(shape), _einsums_dtype_str(dtype))
    t.set_all(fill_value)
    return t


def ones(shape, dtype="float64", name=None):
    """One-filled tensor, like ``numpy.ones``."""
    return full(shape, 1, dtype=dtype, name=name or "ones")


def eye(n, m=None, dtype="float64", name=None):
    """2-D tensor with ones on the main diagonal, like ``numpy.eye``."""
    _bootstrap()
    np = _np()
    cols = n if m is None else m
    t = _alloc_output(name or "eye", [int(n), int(cols)], _einsums_dtype_str(dtype))
    k = min(int(n), int(cols))
    diag = np.arange(k)
    np.asarray(t)[diag, diag] = 1
    return t


def asarray(obj, dtype=None, name=None):
    """Convert ``obj`` to an einsums tensor, like ``numpy.asarray``.

    An einsums tensor with a compatible dtype is returned unchanged, with no
    copy. Anything else, such as a numpy array, nested list, or scalar, is
    copied into a fresh einsums tensor via the buffer protocol. ``dtype`` is
    honored and normalized to an einsums element type."""
    _bootstrap()
    np = _np()
    if _is_einsums_tensor(obj) and (dtype is None or np.dtype(dtype) == obj.dtype):
        return obj
    arr = np.asarray(obj)
    dtype_str = _einsums_dtype_str(arr.dtype if dtype is None else dtype)
    t = _alloc_output(name or "asarray", list(arr.shape), dtype_str)
    np.asarray(t)[...] = arr  # buffer-protocol copy (handles dtype cast + layout)
    return t


def array(obj, dtype=None, name=None):
    """Like :func:`asarray` but always copies (matches ``numpy.array``)."""
    _bootstrap()
    np = _np()
    src = np.asarray(obj)  # also copies an einsums tensor's contents out
    dtype_str = _einsums_dtype_str(src.dtype if dtype is None else dtype)
    t = _alloc_output(name or "array", list(src.shape), dtype_str)
    np.asarray(t)[...] = src
    return t


def _dtype_str_of(t, dtype):
    return _einsums_dtype_str(dtype) if dtype is not None else _DTYPE_SUFFIX[type(t).__name__[-1]]


def zeros_like(t, dtype=None, name=None):
    """Zero tensor matching ``t``'s shape (and dtype unless overridden).

    A ``TiledRuntimeTensor`` input yields a STRUCTURE-PRESERVING tiled clone:
    same tile grid, same populated-tile set, every tile zeroed. Densifying it
    would silently discard the sparsity that is the whole point of the type.
    """
    if type(t).__name__ in _TILED_TENSOR_CLASS_NAMES:
        if dtype is not None and _np().dtype(dtype) != _dtype_for_class(type(t)):
            raise TypeError("zeros_like on a tiled tensor does not support a dtype override")
        out = type(t)(name or "zeros_like", t.tile_sizes())
        counts = [len(sizes) for sizes in t.tile_sizes()]
        for coord in _itertools.product(*(range(c) for c in counts)):
            if t.has_tile(list(coord)):
                out.add_tile(list(coord))
        out.materialize()
        return out
    return zeros(_tensor_shape(t), dtype=_dtype_str_of(t, dtype), name=name or "zeros_like")


def ones_like(t, dtype=None, name=None):
    return full(_tensor_shape(t), 1, dtype=_dtype_str_of(t, dtype), name=name or "ones_like")


def empty_like(t, dtype=None, name=None):
    return empty(_tensor_shape(t), dtype=_dtype_str_of(t, dtype), name=name or "empty_like")


def full_like(t, fill_value, dtype=None, name=None):
    return full(_tensor_shape(t), fill_value, dtype=_dtype_str_of(t, dtype), name=name or "full_like")


# The compiled binary einsum's keyword arguments, in the order its binding takes them positionally.
_BINARY_EINSUM_KEYWORDS = frozenset(("c_pf", "ab_pf", "conj_a", "conj_b"))


def einsum(spec, C, *operands, **kwargs):
    """Graph-aware einsum over one or more operands.

    With one operand the spec has no ``;``, a letter may repeat in the
    operand, and a letter absent from the output is summed, so a diagonal, a
    trace or a partial trace is one call::

        einsums.einsum("i,j <- i,j,i,j", D, X)   # numpy "ijij->ij"
        einsums.einsum("p,q <- p,i,q,i", J, G)   # numpy "piqi->pq"

    Its prefactors are ``c_pf`` and ``a_pf``, and ``conj_a`` conjugates the
    operand.

    With two operands this is the compiled ``einsums.einsum``, whose
    prefactors and ``conj_a``/``conj_b`` follow the operands::

        einsums.einsum("ij <- ik ; kj", C, A, B)

    With three or more, the spec names each operand and every letter not in
    the output is summed. The einsum is contracted two operands at a time, in
    the order :func:`einsums.graph.plan_nary_einsum` finds cheapest at these
    extents, so the program is written as the equation reads::

        einsums.einsum("i,j,a,b <- Q,a,e ; Q,b,f ; i,j,e,f", r2, Bvv, Bvv, tau)

    ``c_pf`` and ``ab_pf`` scale C and the product as for two operands, by
    keyword or after the operands; an operand is conjugated by wrapping its
    indices in ``conj(...)`` in the spec. Inside ``cg.capture`` each partial
    product is a graph intermediate the passes may build a block at a time;
    outside, each is a temporary held to ``--einsums:max-memory``.
    """
    _bootstrap()
    # One tensor, then at most its prefactors and conj_a: the one-operand einsum.
    if len(operands) == 1 or (len(operands) > 1 and isinstance(operands[1], _numbers.Number)):
        return _core.unary_einsum(spec, C, *operands, **kwargs)
    # Two tensors and only the binary einsum's keywords: pass them positionally. pybind11 matches
    # keywords against each overload it tries, and a call it reaches late in the overload set (a
    # tiled one comes after every dense one) spent about half its dispatch doing that.
    if len(operands) == 2 and kwargs and kwargs.keys() <= _BINARY_EINSUM_KEYWORDS:
        return _core.einsum(spec, C, operands[0], operands[1], kwargs.get("c_pf", 0.0), kwargs.get("ab_pf", 1.0),
                            kwargs.get("conj_a", False), kwargs.get("conj_b", False))
    # Two tensors, then at most the prefactors: the compiled binary einsum. Decided from the third
    # positional argument alone, because the operands lead and every prefactor is a number; the
    # full count is needed only for three or more tensors.
    if len(operands) <= 2 or isinstance(operands[2], _numbers.Number):
        return _core.einsum(spec, C, *operands, **kwargs)
    count = 0
    while count < len(operands) and not isinstance(operands[count], _numbers.Number):
        count += 1
    if count <= 2:
        return _core.einsum(spec, C, *operands, **kwargs)
    return _nary_einsum(spec, C, operands[:count], *operands[count:], **kwargs)


# The compiled binding the wrapper hands two operands to, whose __doc__ lists every overload.
einsum.__wrapped__ = _core.einsum


def _nary_einsum(spec, C, operands, c_pf=None, ab_pf=None):
    """Run an einsum over three or more operands as the planner's binary steps."""
    graph_module = _importlib.import_module("einsums.graph")
    graph = graph_module.current_graph()
    dtype = _dtype_for_class(type(C))
    dims = [[int(s) for s in op.shape] for op in operands]
    if graph is not None:
        # Captured, the plan ranks orders by the spaces the operands are annotated with, as the
        # graph's own factorization would. A tensor the graph has not seen carries none.
        def spaces_of(tensor):
            try:
                return list(graph.tensor_spaces(tensor))
            except IndexError:
                return []

        spaces = [spaces_of(op) for op in operands] + [spaces_of(C)]
        steps = graph_module.plan_nary_einsum_with_spaces(graph, spec, dims, spaces, 0)
    else:
        steps = graph_module.plan_nary_einsum(spec, dims, graph_module.eager_einsum_intermediate_limit(dtype.itemsize))

    prefactors = {}
    if c_pf is not None:
        prefactors["c_pf"] = c_pf
    if ab_pf is not None:
        prefactors["ab_pf"] = ab_pf

    # Each partial product is named for what it multiplies, as "Bvv*tau", so a report that slices
    # one says which.
    names = [getattr(op, "name", None) or "view" for op in operands]

    def spell(number):
        return names[number] if number < len(operands) else f"({names[number]})"

    formed = list(operands)
    for k, step in enumerate(steps):
        left, right = formed[step.left], formed[step.right]
        if k + 1 == len(steps):
            _core.einsum(step.spec, C, left, right, **prefactors)
            break
        # A captured partial product is an internal intermediate: the passes may build it a block
        # at a time, and a graph run without them allocates it at its first execute. An eager one
        # is a temporary the steps after it read.
        name = f"{spell(step.left)}*{spell(step.right)}"
        names.append(name)
        if graph is not None:
            partial = graph.declare_internal_tensor(name, list(step.dims), dtype=dtype.name)
        else:
            partial = _core.create_zero_tensor(name, list(step.dims), dtype=dtype.name)
        _core.einsum(step.spec, partial, left, right)
        formed.append(partial)


def __getattr__(name):
    """PEP 562 lazy attribute lookup.

    The first time the user touches any compiled symbol (``einsums.gemm``,
    ``einsums.RuntimeTensorD``, ``einsums.__version__``, ...) we load
    ``_core``, which fires ``einsums::initialize()`` inside its
    ``PYBIND11_MODULE`` body using the current ``einsums.rc`` settings.

    Short-circuits on dunder and private names: Python's import machinery
    itself probes them during ``from . import _core``, and we'd loop.
    The two exceptions are ``__version__`` and ``version_info``. Both
    are part of the public Python surface and are populated lazily from
    the ``_core._version`` submodule on first access.
    """
    if name in ("__version__", "version_info"):
        version_str, info_tuple = _load_version()
        globals()["__version__"] = version_str
        globals()["version_info"] = info_tuple
        return globals()[name]

    if name.startswith("_"):
        raise AttributeError(f"module 'einsums' has no attribute {name!r}")

    # Pure-python subpackages with no _core counterpart resolve by import.
    # (graph deliberately falls through to _core.graph below; see _alloc_output.)
    if name == "interop":
        mod = _importlib.import_module("einsums.interop")
        globals()[name] = mod
        return mod

    # _core is already loaded (eager import above); touching a compiled symbol
    # is the first "real use", so bring the runtime up now (honoring einsums.rc).
    _bootstrap()
    try:
        attr = getattr(_core, name)
    except AttributeError as exc:
        raise AttributeError(f"module 'einsums' has no attribute {name!r}") from exc

    globals()[name] = attr  # cache; future lookups skip __getattr__
    return attr


def __dir__():
    return sorted(
        set(globals()) | set(dir(_core)) |
        {"__version__", "version_info", "build_info", "set_log_level", "get_log_level", "LogLevel"} |
        {"zeros", "ones", "empty", "full", "eye", "array", "asarray",
         "zeros_like", "ones_like", "empty_like", "full_like"}
    )
