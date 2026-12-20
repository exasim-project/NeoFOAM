# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Persistent workers for the tests that compare pybFoam with the NeoN bindings.

Each backend holds per-process global state (one ``Foam::Time``, one Kokkos runtime), so
each gets a subprocess per staged case and executor. The wire protocol is JSON lines on
stdin/stdout: a request names the op and may carry the path of a ``data`` .npy; the result
lands as an ``<out>.npy`` file, and the ``#RESULT`` reply prefix separates the answer from
OpenFOAM/NeoN log noise. ``_worker.serve`` is the worker's side.

A mesh named ``<mesh>_np2`` is *mesh* decomposed in two: its workers run on two ranks, and a
result is that of rank 0, then that of rank 1. Both backends see the same decomposition, so
a test compares them on it as on any other mesh.
"""

from __future__ import annotations

import functools
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import FPE_TRAP_OFF, _environment, run_python, run_utility
from _templates.meshes import TWO_RANKS

_RESULT_PREFIX = "#RESULT "


@functools.cache
def _gpu_available() -> bool:
    probe = run_python(
        "import neon._neon as nn; nn.initialize(['probe']); nn.GPUExecutor(); nn.finalize()",
        Path.cwd(),
        check=False,
        env=FPE_TRAP_OFF,
        timeout=120.0,
    )
    return probe.returncode == 0


def require_executor(executor: str) -> None:
    """Skip the test when *executor* is the GPU and this host has none."""
    if executor == "GPU" and not _gpu_available():
        pytest.skip("no GPU executor available on this host")


def _ranks(mesh: str) -> int:
    return 2 if mesh.endswith(TWO_RANKS) else 1


class Worker:
    """One persistent evaluation subprocess bound to a staged case."""

    def __init__(
        self, script: Path, case_dir: Path, label: str, argv: list[str], ranks: int = 1
    ) -> None:
        self._ranks = ranks
        self._out_dir = case_dir / "_results" / label
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self._out_dir / "worker.log"
        self._log = self._log_path.open("w")
        mpirun = []
        if ranks > 1:
            mpirun, argv = ["mpirun", "-np", str(ranks)], [*argv, "-parallel"]
        self._proc = subprocess.Popen(
            [*mpirun, sys.executable, str(script), *argv],
            cwd=case_dir,
            env=_environment(FPE_TRAP_OFF),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
        )
        self._count = 0

    def wait_ready(self) -> None:
        """Block until the worker prints ``#READY`` (case staged, ops built)."""
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if line.startswith("#READY"):
                return
        raise RuntimeError(
            f"worker exited before becoming ready "
            f"(exit code {self._proc.poll()}, log: {self._log_path})"
        )

    def _request(
        self,
        func: str,
        args: tuple[str, ...],
        scheme: str | None = None,
        data: np.ndarray | None = None,
        params: dict[str, Any] | None = None,
    ) -> Path:
        call = f"{func}{args}{params or ''}"
        self._count += 1
        out = self._out_dir / f"{self._count:04d}.npy"
        data_path = None
        if data is not None:
            data_path = str(self._out_dir / f"{self._count:04d}_in.npy")
            np.save(data_path, data)
        request = {"func": func, "args": args, "scheme": scheme, "params": params}
        request |= {"data": data_path, "out": str(out)}
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(request) + "\n")
        self._proc.stdin.flush()
        # the worker's stdout carries OpenFOAM/NeoN log noise; the reply line is prefixed
        for line in self._proc.stdout:
            if not line.startswith(_RESULT_PREFIX):
                continue
            reply = json.loads(line[len(_RESULT_PREFIX) :])
            if reply["status"] != "ok":
                raise RuntimeError(f"{call} failed in worker: {reply['message']}")
            return out
        raise RuntimeError(
            f"worker exited while evaluating {call} "
            f"(exit code {self._proc.poll()}, log: {self._log_path})"
        )

    def evaluate(
        self, func: str, args: tuple[str, ...] = (), scheme: str | None = None, **params: Any
    ) -> np.ndarray:
        """Run an op that produces an array result."""
        out = self._request(func, args, scheme, params=params)
        if self._ranks == 1:
            return np.load(out)
        return np.concatenate(
            [np.atleast_1d(np.load(f"{out}.{rank}.npy")) for rank in range(self._ranks)]
        )

    def command(self, func: str, args: tuple[str, ...], data: np.ndarray | None = None) -> None:
        """Run an op for its side effect, optionally shipping ``data`` along."""
        self._request(func, args, data=data)

    def close(self) -> None:
        if self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write('{"exit": true}\n')
                self._proc.stdin.flush()
                self._proc.wait(timeout=60)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self._proc.kill()
        self._log.close()


class WorkerPool:
    """Stages each mesh once and keeps one worker per backend/mesh/executor.

    ``stage(mesh, dest)`` builds the case. The pybFoam worker is always started (and awaited)
    first: it may write fields that the neon workers read from disk.
    """

    def __init__(
        self,
        tmp_path_factory: pytest.TempPathFactory,
        stage: Callable[[str, Path], Path],
        of_script: Path,
        neon_script: Path,
    ) -> None:
        self._tmp = tmp_path_factory
        self._stage = stage
        self._of_script = of_script
        self._neon_script = neon_script
        self._cases: dict[str, Path] = {}
        self._workers: dict[tuple[str, ...], Worker] = {}

    def case_dir(self, mesh: str) -> Path:
        self.of_worker(mesh)  # ensures the case is staged
        return self._cases[mesh]

    def of_worker(self, mesh: str) -> Worker:
        key = ("of", mesh)
        if key not in self._workers:
            case = self._stage(mesh, self._tmp.mktemp(mesh) / "case")
            if mesh.endswith(TWO_RANKS):
                run_utility("decomposePar", case)
            worker = Worker(self._of_script, case, "of", argv=[], ranks=_ranks(mesh))
            worker.wait_ready()
            self._cases[mesh] = case
            self._workers[key] = worker
        return self._workers[key]

    def neon_worker(self, mesh: str, executor: str) -> Worker:
        key = ("neon", mesh, executor)
        if key not in self._workers:
            self._workers[key] = Worker(
                self._neon_script,
                self.case_dir(mesh),
                f"neon_{executor}",
                argv=[executor],
                ranks=_ranks(mesh),
            )
        return self._workers[key]

    def close(self) -> None:
        for worker in self._workers.values():
            worker.close()
