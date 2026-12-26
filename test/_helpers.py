# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Run a function, a solver or an OpenFOAM utility in a process of its own.

Each run gets a process of its own so an OpenFOAM fatal error, which ends the process,
fails one test instead of the whole run. Each runner fails the test with the tail of the
log when the process exits non-zero or times out; every other check stays in the test
body::

    rotating = run(case, assemble, mrf=True)
    pimpleFoam = run(case, solver("pimpleFoam"))
    assert pimpleFoam.U == pytest.approx(expected_U, rel=1e-8, abs=1e-15)

Case runs enable OpenFOAM's floating-point trap in the child process.
"""

from __future__ import annotations

import csv
import math
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, overload

import numpy as np
import pytest

from neofoam.framework.dependency_resolver import DependencyResolver
from neofoam.tooling.casebuild import CaseDir, Pipeline

#: The directory that holds this module; workers import ``_worker`` from it.
_TEST_DIR = Path(__file__).resolve().parent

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


def _tail(output: str | bytes | None, length: int) -> str:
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


@dataclass(frozen=True)
class _Tool:
    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class _Solver:
    name: str


def tool(name: str, *args: str) -> _Tool:
    """Describe an external utility to launch in a subprocess."""
    return _Tool(name, args)


def solver(name: str) -> _Solver:
    """Describe an external solver executable."""
    return _Solver(name)


@overload
def run(
    case: CaseDir,
    function: _Solver,
    *,
    np: int = 1,
    timeout: float = 600,
) -> Run: ...


@overload
def run(
    case: CaseDir,
    function: _Tool,
    *,
    np: int = 1,
    timeout: float = 600,
) -> str: ...


@overload
def run(
    case: CaseDir,
    function: Callable[..., T],
    *,
    np: int,
    timeout: float = 600,
    **kwargs: Any,
) -> list[T]: ...


@overload
def run(
    case: CaseDir,
    function: Callable[..., T],
    *,
    np: None = None,
    timeout: float = 600,
    **kwargs: Any,
) -> T: ...


def run(
    case: CaseDir,
    function: Callable[..., T] | _Solver | _Tool,
    *,
    np: int | None = None,
    timeout: float = 600,
    **kwargs: Any,
) -> T | list[T] | Run | str:
    """Call ``function(**kwargs)`` in *case*, in a process of its own, and return its result.

    *function* and the dataclass it returns are defined at the top level of the test
    module, which the new process imports. A field's array is a view of memory that is
    freed with the field: *function* returns ``np.asarray(field).copy()`` (``np.array``
    does not copy a pybFoam field); a view fails the test. The output goes to
    ``log.<function>``. With *np*, MPI launches the callable once per rank and
    returns its results in rank order. The test fails with the log tail when
    *function* raises or ends the process::

        plain = run(case, assemble, mrf=False)
        rotating = run(case, assemble, mrf=True)
        assert rotating.source - plain.source == pytest.approx(shift, rel=0, abs=1e-9)
    """
    if isinstance(function, (_Solver, _Tool)):
        return _run_executable(case, function, timeout, np=1 if np is None else np, **kwargs)
    if np is not None and np < 1:
        raise ValueError("np must be at least one")

    name = function.__name__
    with tempfile.TemporaryDirectory() as tmp:
        argv, paths = _call_argv(function, kwargs, np, Path(tmp))
        completed = _run(argv, case.path, name, FPE_TRAP_ON, timeout)
        (case.path / f"log.{name}").write_text(completed.stdout + completed.stderr)
        _check(completed, name, case.path)
        if any(not path.is_file() for path in paths):
            pytest.fail(
                f"{name} ended the process in {case.path} without returning:\n"
                f"{_tail(completed.stdout, 2000)}\n{_tail(completed.stderr, 3000)}",
                pytrace=False,
            )
        returned: list[T] = [pickle.loads(path.read_bytes()) for path in paths]
    return returned[0] if np is None else returned


def _call_argv(
    function: Callable[..., Any], kwargs: Mapping[str, Any], np: int | None, folder: Path
) -> tuple[list[str], list[Path]]:
    """The command that calls ``function(**kwargs)`` (under MPI with *np*), and its result files."""
    call, result = folder / "call", folder / "result"
    call.write_bytes(pickle.dumps((function, dict(kwargs))))
    argv = [sys.executable, str(_TEST_DIR / "_call.py"), str(call), str(result)]
    if np is None:
        return argv, [result]
    mpi = ["mpirun", "-np", str(np), *argv, "--mpi"]
    return mpi, [result.with_suffix(f".{rank}") for rank in range(np)]


@dataclass(frozen=True)
class Call:
    """One process of :func:`run_together`: ``function(**kwargs)`` in *case*, on *np* ranks."""

    case: CaseDir
    function: Callable[..., Any]
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    np: int | None = None


def _wait(processes: Mapping[str, subprocess.Popen[bytes]], timeout: float) -> None:
    """Wait for every process; on a timeout, or a failed wait, kill each one left with its ranks."""
    deadline = time.monotonic() + timeout
    try:
        for name, process in processes.items():
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pytest.fail(f"{name} timed out after {timeout} s", pytrace=False)
    finally:
        for process in processes.values():
            if process.poll() is None:
                # its own session: mpirun and the ranks it started go together
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def run_together(calls: Mapping[str, Call], *, timeout: float = 600) -> dict[str, Any]:
    """Start every call at once, each in a process of its own; their results by name.

    For partners that wait for each other, such as preCICE participants, which
    :func:`run` would block on one by one. Each result is :func:`run`'s for the call.
    The output goes to ``log.<function>`` in the call's case while it runs: a file, not
    a pipe, which a process could block on and stall its partner. The test fails with
    each failed call's exit code and log tail; on a timeout every process left is
    killed with its ranks::

        results = run_together({"a": Call(case_a, region), "b": Call(case_b, region)})
    """
    logs = {name: c.case.path / f"log.{c.function.__name__}" for name, c in calls.items()}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as files:
        processes, paths = {}, {}
        for name, c in calls.items():
            (folder := Path(tmp) / name).mkdir()
            argv, paths[name] = _call_argv(c.function, c.kwargs, c.np, folder)
            processes[name] = subprocess.Popen(
                argv,
                cwd=c.case.path,
                env=_environment(FPE_TRAP_ON),
                stdout=files.enter_context(logs[name].open("w")),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _wait(processes, timeout)
        failed = [
            f"{name} failed in {calls[name].case.path} (exit {process.returncode}):\n"
            f"{_tail(logs[name].read_text(errors='replace'), 3000)}"
            for name, process in processes.items()
            if process.returncode != 0 or not all(path.is_file() for path in paths[name])
        ]
        if failed:
            pytest.fail("\n".join(failed), pytrace=False)
        returned = {
            name: [pickle.loads(path.read_bytes()) for path in paths[name]] for name in calls
        }
    return {
        name: values[0] if calls[name].np is None else values for name, values in returned.items()
    }


def call(step: Callable[..., T], ctx: Any, **given: Any) -> T:
    """Call a solver *step* with the arguments the solver would inject from *ctx*.

    *given* replaces or adds arguments: the result of an earlier step, or a stand-in. Use
    it inside a function that :func:`run` calls::

        UEqn = call(momentum, ctx)["UEqn"]
        call(continuity, ctx, UEqn=UEqn)
    """
    return step(**DependencyResolver().resolve_arguments(step, ctx, **given))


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

    def log(self) -> str:
        """Return the captured standard output and standard error."""
        return self.stdout + self.stderr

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


def _run_executable(
    case: CaseDir,
    action: _Solver | _Tool,
    timeout: float,
    *,
    np: int = 1,
) -> Run | str:
    if np < 1:
        raise ValueError("np must be at least one")
    path = case.path
    argv = [action.name, "-case", str(path.resolve())]
    if isinstance(action, _Tool):
        argv.extend(action.args)
    if np > 1:
        argv.append("-parallel")
        argv = ["mpirun", "-np", str(np), *argv]

    times_path = path / "processor0" if np > 1 else path
    initial = set(_time_directories(times_path)) if isinstance(action, _Solver) else set()
    result = _run(argv, path, action.name, FPE_TRAP_ON, timeout)
    (path / f"log.{action.name}").write_text(result.stdout + result.stderr)
    _check(result, action.name, path)
    if isinstance(action, _Tool):
        return result.stdout
    written = set(_time_directories(times_path)) - initial
    return Run(case, result.stdout, result.stderr, result.returncode, max(written or initial))
