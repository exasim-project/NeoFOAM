# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Run a function, a solver, an OpenFOAM utility or a worker in a process of its own.

Each run gets a process of its own so an OpenFOAM fatal error, which ends the process,
fails one test instead of the whole run. Each runner fails the test with the tail of the
log when the process exits non-zero or times out; every other check stays in the test
body::

    rotating = run(case, assemble, mrf=True)
    pimpleFoam = run_solver("pimpleFoam", case)
    assert pimpleFoam.U == pytest.approx(expected_U, rel=1e-8, abs=1e-15)

Every run has OpenFOAM's floating-point trap on (:data:`FPE_TRAP_ON`), whatever the
pytest process's ``FOAM_SIGFPE`` holds; a run that needs it off passes
``env=FPE_TRAP_OFF``.

A worker (``python <worker> [args]``, run in the case) writes its result with
:func:`_worker.emit`; :func:`run_worker` returns it as a dict.
"""

from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, Union

import numpy as np
import pytest
from _worker import RESULT

from neofoam.framework.dependency_resolver import DependencyResolver
from neofoam.tooling.casebuild import CaseDir, Pipeline

#: The directory that holds this module; workers import ``_worker`` from it.
_TEST_DIR = Path(__file__).resolve().parent

Case = Union[CaseDir, Path]

T = TypeVar("T")


#: The trap on: an FPE aborts the run. OpenFOAM's default, set explicitly so a run does not
#: inherit a ``FOAM_SIGFPE`` that a module set at import (which depends on collection order).
FPE_TRAP_ON: Mapping[str, str] = {"FOAM_SIGFPE": "true"}

#: The trap off, for a run that raises an FPE on purpose (NumPy, NeoN kernels).
FPE_TRAP_OFF: Mapping[str, str] = {"FOAM_SIGFPE": "false"}


@contextmanager
def prepare_case(pipeline: Pipeline, path: Path, *, keep: bool = False) -> Iterator[CaseDir]:
    """Build *pipeline* at *path* for the ``with`` block, then delete it.

    The case stays on disk, to open and debug, when the block raises (a failed assert) or
    when *keep* is set. A case left by an earlier run is replaced.
    """
    shutil.rmtree(path, ignore_errors=True)
    case = pipeline.build_at(path)
    try:
        yield case
    except BaseException:
        print(f"\nkept case: {path}")
        raise
    if keep:
        print(f"\nkept case: {path}")
    else:
        shutil.rmtree(path)
        if not any(path.parent.iterdir()):
            path.parent.rmdir()  # the empty .cases folder


def _environment(env: Mapping[str, str]) -> dict[str, str]:
    """The pytest environment with *env* on top and ``test/`` on the ``PYTHONPATH``."""
    python_path = os.pathsep.join(p for p in (str(_TEST_DIR), os.environ.get("PYTHONPATH")) if p)
    return {**os.environ, **env, "PYTHONPATH": python_path}


def _path(case: Case) -> Path:
    return case.path if isinstance(case, CaseDir) else Path(case)


def _tail(output: Union[str, bytes, None], length: int) -> str:
    """The last *length* characters of a process's output, decoded."""
    if isinstance(output, bytes):
        output = output.decode(errors="replace")
    return (output or "")[-length:]


def _run(
    argv: list[str], cwd: Path, label: str, env: Mapping[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run *argv* in *cwd*; fail the test with the log tail if it times out."""
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            env=_environment(env),
            capture_output=True,
            text=True,
            # OpenFOAM's abort path can print stack-trace bytes that are not UTF-8.
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as expired:
        pytest.fail(
            f"{label} timed out after {timeout} s in {cwd}:\n"
            f"{_tail(expired.stdout, 2000)}\n{_tail(expired.stderr, 3000)}",
            pytrace=False,
        )


def _check(result: subprocess.CompletedProcess[str], label: str, cwd: Path) -> None:
    """Fail the test with the log tail if *result* exited non-zero."""
    if result.returncode != 0:
        pytest.fail(
            f"{label} failed in {cwd} (exit {result.returncode}):\n"
            f"{_tail(result.stdout, 2000)}\n{_tail(result.stderr, 3000)}",
            pytrace=False,
        )


def run(
    case: CaseDir,
    function: Callable[..., T],
    *,
    env: Mapping[str, str] = FPE_TRAP_ON,
    timeout: float = 600,
    **kwargs: Any,
) -> T:
    """Call ``function(**kwargs)`` in *case*, in a process of its own, and return its result.

    *function* and the dataclass it returns are defined at the top level of the test
    module, which the new process imports. A field's array is a view of memory that is
    freed with the field: *function* returns ``np.asarray(field).copy()`` (``np.array``
    does not copy a pybFoam field); a view fails the test. The output goes to
    ``log.<function>``; *env* is set on top of the pytest environment. Fails the test with
    the log tail when *function* raises or ends the process::

        plain = run(case, assemble, mrf=False)
        rotating = run(case, assemble, mrf=True)
        assert rotating.source - plain.source == pytest.approx(shift, rel=0, abs=1e-9)
    """
    name = function.__name__
    with tempfile.TemporaryDirectory() as tmp:
        call, result = Path(tmp) / "call", Path(tmp) / "result"
        call.write_bytes(pickle.dumps((function, kwargs)))
        argv = [sys.executable, str(_TEST_DIR / "_call.py"), str(call), str(result)]
        completed = _run(argv, case.path, name, env, timeout)
        (case.path / f"log.{name}").write_text(completed.stdout + completed.stderr)
        _check(completed, name, case.path)
        if not result.is_file():
            pytest.fail(
                f"{name} ended the process in {case.path} without returning:\n"
                f"{_tail(completed.stdout, 2000)}\n{_tail(completed.stderr, 3000)}",
                pytrace=False,
            )
        returned: T = pickle.loads(result.read_bytes())
    return returned


def call(step: Callable[..., T], ctx: Any, **given: Any) -> T:
    """Call a solver *step* with the arguments the solver would inject from *ctx*.

    *given* replaces or adds arguments: the result of an earlier step, or a stand-in. Use
    it inside a function that :func:`run` calls::

        UEqn = call(momentum, ctx)["UEqn"]
        call(continuity, ctx, UEqn=UEqn)
    """
    return step(**DependencyResolver().resolve_arguments(step, ctx, **given))


def run_python(
    code: Union[str, Path],
    case: Case,
    *args: str,
    check: bool = True,
    env: Mapping[str, str] = FPE_TRAP_ON,
    timeout: float = 600,
) -> subprocess.CompletedProcess[str]:
    """Run a Python snippet (``str``) or script (``Path``) with *args* in *case*.

    Use it for a Python entry point that is not a solver (``neoPimpleFoam`` has no
    ``run``); :func:`run_solver` runs a solver and reads its fields back. *env* is set
    on top of the pytest environment. Fails the test on a non-zero exit, unless
    ``check=False`` (for a test that expects the failure)::

        run_python("from neofoam.solver.neoPimpleFoam import NeoPimpleFoam; "
                   "NeoPimpleFoam(['neoPimpleFoam']).run()", case, env=FPE_TRAP_OFF)
    """
    if isinstance(code, Path):
        argv, label = [sys.executable, str(code), *args], code.name
    else:
        argv, label = [sys.executable, "-c", code, *args], code
    result = _run(argv, _path(case), label, env, timeout)
    if check:
        _check(result, label, _path(case))
    return result


def run_utility(utility: str, case: Case, *args: str, timeout: float = 600) -> str:
    """Run the OpenFOAM *utility* with *args* in place on *case* and return its log.

    Use it for a utility that has no casebuild step (``setFields``, ``decomposePar``);
    mesh through the ``block_mesh()`` step instead. Fails the test with the log tail on
    a non-zero exit::

        run_utility("setFields", case)
    """
    path = _path(case)
    result = _run([utility, "-case", str(path), *args], path, utility, FPE_TRAP_ON, timeout)
    _check(result, utility, path)
    return result.stdout


def run_worker(
    worker: Path,
    case: Case,
    *args: str,
    env: Mapping[str, str] = FPE_TRAP_ON,
    timeout: float = 600,
) -> dict[str, Any]:
    """Run *worker* with *args* in *case* and return the dict it emitted.

    The worker calls ``_worker.emit(result)``, which writes ``result.json`` in the
    case. A ``result.json`` left by an earlier run is deleted first, so a worker that
    exits 0 without emitting fails the test instead of returning a stale result::

        result = run_worker(_WORKER, case, "fields")
    """
    result_file = _path(case) / RESULT
    result_file.unlink(missing_ok=True)
    completed = run_python(worker, case, *args, env=env, timeout=timeout)
    if not result_file.is_file():
        pytest.fail(
            f"{worker.name} exited 0 without emitting {RESULT} in {_path(case)}:\n"
            f"{_tail(completed.stdout, 2000)}\n{_tail(completed.stderr, 3000)}",
            pytrace=False,
        )
    result: dict[str, Any] = json.loads(result_file.read_text())
    return result


def _time_directories(case: Path) -> dict[float, str]:
    """Each numeric directory of *case* by its time value."""
    times: dict[float, str] = {}
    for entry in case.iterdir():
        try:
            times[float(entry.name)] = entry.name
        except ValueError:
            continue
    return times


def _numbers(column: np.ndarray) -> np.ndarray:
    """*column* as floats, or unchanged if an entry is not a number."""
    try:
        return column.astype(float)
    except ValueError:
        return column


@dataclass(frozen=True)
class Run:
    """A finished solver run: its case, output and exit code, and its fields as attributes.

    ``run.U`` is the internal field of ``U`` at :attr:`time` as a numpy array,
    read once, in the pytest process, on a ``Time`` and mesh of its own.
    ``run.at(0.5).U`` reads an earlier time, ``run["alpha.water"]`` a field whose name is no
    attribute name, and :meth:`table` a table the solver wrote.
    :attr:`time` is the last time the solver wrote; if it wrote none, it is the case's
    latest initial time, so a test asserts ``run.time`` before it compares fields.
    """

    case: CaseDir
    stdout: str
    stderr: str
    returncode: int
    time: float
    _read: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)

    def at(self, time: float) -> Run:
        """The same run, with its fields read at the written time *time* (equal to rounding)."""
        written = [t for t in _time_directories(self.case.path) if math.isclose(t, time)]
        if not written:
            raise ValueError(f"{self.case.path} has no time directory {time}")
        return Run(self.case, self.stdout, self.stderr, self.returncode, written[0])

    def table(self, name: str) -> dict[str, np.ndarray]:
        """The columns of ``postProcessing/<name>.csv`` by their header, in file order.

        A column of numbers is an array of floats, any other an array of strings::

            volume = run.table("water_volume")["water_volume"]
        """
        with (self.case.path / "postProcessing" / f"{name}.csv").open(newline="") as handle:
            header, *rows = csv.reader(handle)
        columns = np.array(rows, dtype=str).reshape(-1, len(header)).T
        return {title: _numbers(column) for title, column in zip(header, columns)}

    def __getitem__(self, name: str) -> np.ndarray:
        values: np.ndarray = getattr(self, name)
        return values

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._read:
            time_dir = _time_directories(self.case.path)[self.time]
            if not (self.case.path / time_dir / name).is_file():
                raise AttributeError(f"{self.case.path / time_dir} has no field {name!r}")
            self._read[name] = self.case.read_field(name, time=time_dir)
        return self._read[name]


def _command(solver: str, case: Path) -> list[str]:
    """A NeoFOAM solver package's ``run`` in a fresh interpreter, else the OpenFOAM executable."""
    module = f"neofoam.solver.{solver}"
    if importlib.util.find_spec(module) and hasattr(importlib.import_module(module), "run"):
        return [sys.executable, "-c", f"from {module} import run; run([{solver!r}])"]
    return [solver, "-case", str(case)]


def run_solver(
    solver: str,
    case: CaseDir,
    *,
    check: bool = True,
    env: Mapping[str, str] = FPE_TRAP_ON,
    timeout: float = 600,
) -> Run:
    """Run *solver* on a copy of *case* in a process of its own and return the run.

    *solver* names a NeoFOAM solver package with a ``run`` (``incompressibleFluid``,
    ``incompressibleFluidNeoN``) or an OpenFOAM executable (``pimpleFoam``); run
    ``neoPimpleFoam`` with :func:`run_python`. The copy is ``<case>-<solver>`` next to
    *case*, so two solvers run on the same case without sharing output; a solver runs
    once per case (read the solved fields from ``run.case``). The output goes to
    ``log.<solver>``. *env* is set on top of the pytest environment. Fails the test with
    the log tail on a non-zero exit, unless ``check=False`` (then read
    :attr:`Run.returncode`)::

        pimpleFoam = run_solver("pimpleFoam", case)
        neon = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)
        assert neon.p == pytest.approx(pimpleFoam.p, rel=1e-8, abs=1e-15)
    """
    run_dir = case.path.with_name(f"{case.path.name}-{solver}")
    if run_dir.exists():
        pytest.fail(f"{solver} already ran on {case.path} in {run_dir}; use that run's .case")
    initial = set(_time_directories(case.path))
    shutil.copytree(case.path, run_dir)
    result = _run(_command(solver, run_dir), run_dir, solver, env, timeout)
    (run_dir / f"log.{solver}").write_text(result.stdout + result.stderr)
    if check:
        _check(result, solver, run_dir)
    written = set(_time_directories(run_dir)) - initial
    return Run(
        CaseDir(run_dir),
        result.stdout,
        result.stderr,
        result.returncode,
        max(written or initial),
    )
