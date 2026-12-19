# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Process-wide NeoN (Kokkos) runtime initialization.

Kokkos may only be initialized/finalized once per process. Every NeoN-backed
solver calls :func:`ensure_neon_initialized` before touching NeoN so repeated
solver runs in one process (e.g. the test suite) reuse a single initialization;
finalization is registered once at interpreter exit.

The executor the NeoN fields live on comes from :func:`requested_executor`,
which selects where the data is placed, *not* which Kokkos backends come up:
``Kokkos::initialize`` brings up every backend the library was compiled with,
so a CUDA-enabled build takes a CUDA context per rank even for a Serial run.
When that context cannot be created, :func:`ensure_neon_initialized` re-raises
with the state that explains it; the remedies live in ``doc/reference/cli.rst``.
"""

import atexit
import gc
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Optional, Union, cast

import neon._neon as nn  # NeoN Python bindings
import pybFoam as pyf

import neofoam.neofoam_bindings as nfb
from neofoam.framework.initialization import InitStep, lazy, model
from neofoam.io import OF, BaseConfig, IOStrategy

_neon_initialized = False


@IOStrategy(OF("system/controlDict"))
class NeoNControlConfig(BaseConfig):
    """The NeoN runtime keys of ``system/controlDict`` — today the executor alone.

    A top-level (sub-dict-free) slice of the case's ``controlDict``, co-owning the
    file with the solver's ``ControlDictConfig`` the way the ``courant`` /
    ``maxDeltaT`` model configs do. It is deliberately *not* a field on
    ``ControlDictConfig``: it is read by the shared NeoN runtime (the framework
    solver and the legacy ``neoPimpleFoam`` alike), and modelling one key keeps
    that read independent of the time-control entries. ``executor`` stays a plain
    ``str`` rather than a ``Literal``: the names are resolved by NeoFOAM's C++
    ``createExecutor``, and an unknown one must fail there — after it logged
    ``Creating Executor <name>`` — not at config validation.

    Declared on the ``incompressibleFluidNeoN`` spec, so it shows up in the
    solver's config schema; read through :func:`requested_executor`.

    Example::

        executor        GPU;   // in system/controlDict
    """

    executor: str = "Serial"


def requested_executor() -> str:
    """NeoN executor the solver places its fields on.

    Read from the ``executor`` entry of ``system/controlDict`` (``Serial``,
    ``CPU``, ``GPU`` or ``default``) via :class:`NeoNControlConfig` — the same
    entry the C++ solvers read. A case without the entry (a stock pimpleFoam
    case) falls back to the deterministic host executor ``Serial``. The case is
    the working directory, as for every other case file the solvers read. Use
    the ``-executor`` argument instead when driving the C++ solvers directly.

    Example::

        executor        GPU;   // in system/controlDict
    """
    return NeoNControlConfig.load().executor


def _gpu_init_report(error: BaseException) -> str:
    """The failed Kokkos GPU init, restated with the state that explains it."""
    seen_by_kokkos = "\n".join(
        f"{name}={os.environ.get(name, '<unset>')}"
        for name in ("CUDA_VISIBLE_DEVICES", "KOKKOS_VISIBLE_DEVICES")
    )
    return (
        f"NeoN (Kokkos) initialization failed on the GPU backend: {error}\n"
        f"requested executor: {requested_executor()} (system/controlDict)\n"
        f"{seen_by_kokkos}\n"
        "This NeoFOAM links a Kokkos compiled with the CUDA backend, and "
        "Kokkos::initialize brings up every compiled backend — so each rank takes a "
        "CUDA context (a few hundred MiB) even when the executor is Serial or CPU. "
        "The controlDict executor entry cannot switch that off. Ways out: see "
        "doc/reference/cli.rst, 'Executor selection and GPU initialization'.\n"
    )


def _finalize_neon() -> None:
    """Finalize Kokkos, but only after Python-owned NeoN objects are gone.

    ``atexit`` handlers run *before* the interpreter's final garbage collection,
    so calling ``nn.finalize()`` (``Kokkos::finalize()``) directly here races the
    teardown of any NeoN ``Vector`` / ``MeshAdapter`` still reachable at exit.
    The usual culprit is a failed solve: the exception it raised is kept in
    ``sys.last_*`` (and, on 3.11+, ``sys.last_exc``), whose traceback pins the
    frames — and thus the partially-built runtime and fields — alive. Those
    destructors then deallocate *after* ``Kokkos::finalize`` and Kokkos aborts the
    process (``host_abort``), which also clobbers the real init error in the log.

    Dropping the stored exception and forcing a collection destroys those objects
    first, so ``finalize`` (and its ginkgo executor-release hook) runs cleanly.
    """
    for _attr in ("last_traceback", "last_value", "last_type", "last_exc"):
        if hasattr(sys, _attr):
            setattr(sys, _attr, None)
    gc.collect()
    nn.finalize()


def ensure_neon_initialized(argv: list[str]) -> None:
    """Initialize NeoN/Kokkos once per process (idempotent)."""
    global _neon_initialized
    if _neon_initialized:
        return
    try:
        nn.initialize(argv)
    except RuntimeError as error:
        # Kokkos reports a bare CUDA error code from a frame no user can act on;
        # anything else is passed through untouched.
        if "cuda" not in str(error).lower():
            raise
        raise RuntimeError(_gpu_init_report(error)) from error
    _neon_initialized = True
    atexit.register(_finalize_neon)


def neon_runtime_steps(
    argv: list[str], map_dictionaries: Callable[[nfb.RunTime], None]
) -> list[InitStep]:
    """The init steps of ``Foam::Time``, the NeoN ``RunTime`` adapter and its mesh.

    Put them first in a NeoN solver's build; the pybFoam solvers read their own mesh.
    ``_arg_list``, ``_foam_time`` and ``_neon_runtime`` are init-only (kept off the Context);
    operations inject the adapter as ``models.neon_runtime``. ``map_dictionaries`` rewrites its
    fvSchemes/fvSolution to NeoN's names once, before any operator reads them.

    Example::

        builder.extend(neon_runtime_steps(runner.argv, map_dictionaries))
    """

    def create_foam_time(ctx: dict[str, object]) -> pyf.Time:
        # Foam::Time keeps a raw reference to the argList: it must stay alive for the whole run
        # (the RunTimeSync backend pins both), or later dictionary reads are corrupted.
        return pyf.Time(cast(pyf.argList, ctx["_arg_list"]))

    def create_neon_runtime(ctx: dict[str, object]) -> nfb.RunTime:
        runtime = nfb.create_adapter_run_time(ctx["_foam_time"], requested_executor())
        map_dictionaries(runtime)
        return runtime

    def alias_neon_runtime(ctx: dict[str, object]) -> nfb.RunTime:
        return cast(nfb.RunTime, ctx["_neon_runtime"])

    def alias_mesh(ctx: dict[str, object]) -> nfb.MeshAdapter:
        # The MeshAdapter *is* a Foam::fvMesh (see runtime.cpp): the postProcess sources get the
        # cell geometry they get from the pybFoam solvers, without a second registered fvMesh.
        return alias_neon_runtime(ctx).mesh

    return [
        lazy("_arg_list", lambda _ctx: pyf.argList(argv)),
        lazy("_foam_time", create_foam_time, depends_on=["_arg_list"]),
        lazy("_neon_runtime", create_neon_runtime, depends_on=["_foam_time"]),
        model("neon_runtime", alias_neon_runtime, depends_on=["_neon_runtime"]),
        lazy("mesh", alias_mesh, depends_on=["_neon_runtime"]),
    ]


@contextmanager
def stdout_redirected_to(log_file: Optional[Union[str, os.PathLike[str]]]) -> Iterator[None]:
    """Redirect fd 1 to ``log_file``, truncated, for the block; no redirect for ``None``.

    Use it around a NeoN solver's run: OpenFOAM's ``Info`` and NeoN write to fd 1 directly,
    which ``contextlib.redirect_stdout`` would not catch. One redirect per process at a time.

    Example::

        with stdout_redirected_to("log.solver"):
            solver.resolve_operations(ctx).run(ctx)
    """
    if log_file is None:
        yield
        return
    sys.stdout.flush()
    saved_fd = os.dup(1)
    log_fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log_fd, 1)
    os.close(log_fd)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        os.close(saved_fd)
