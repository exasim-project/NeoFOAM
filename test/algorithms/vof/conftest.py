# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Session plumbing of the VoF parity tests: parametrization and the worker pool.

Per mesh the ``sharpSphere`` case is staged once per session into a temp dir,
with that mesh's ``blockMeshDict`` and ``sphereCentre``. The pybFoam worker
generates the mesh in process and runs setFields and setExprFields on it, so it
always starts first; the neon workers read what it wrote. Each backend/executor
gets one persistent worker (one ``Foam::Time`` / Kokkos runtime per process).

The pool is a plain fixture, not autouse: other tests in this directory start
no workers and never see it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterator

import pytest

from neofoam.io import DictFile

from ._parity_backends import _Mesh, _Simulation, _Worker
from ._two_phase_backends import _NEON_SCRIPT as _NEON_TWO_PHASE_WORKER

_TEST_DIR = Path(__file__).parent
_CASE = _TEST_DIR / "cases" / "sharpSphere"
_OF_WORKER = _TEST_DIR / "_of_parity_worker.py"
_NEON_WORKER = _TEST_DIR / "_neon_parity_worker.py"
_TWO_PHASE_CASE = _TEST_DIR / "cases" / "twoPhase"

# nHat for interfaceProperties' normal; the corrected snGrads of the buoyancy and surface
# tension forces with their Gauss gradients; and schemes the kernels refuse
# (test_unsupported_scheme_raises)
_TWO_PHASE_SCHEMES = {
    ("gradSchemes", "nHat"): "Gauss linear",
    ("gradSchemes", "grad(rho)"): "Gauss linear",
    ("gradSchemes", "grad(p_rgh)"): "Gauss linear",
    ("gradSchemes", "grad(alpha.water)"): "Gauss linear",
    ("gradSchemes", "grad(gradLeastSquares)"): "leastSquares",
    ("interpolationSchemes", "interpolate(interpolateUpwind)"): "upwind phi",
    ("snGradSchemes", "snGrad(rho)"): "corrected",
    ("snGradSchemes", "snGrad(p_rgh)"): "corrected",
    ("snGradSchemes", "snGrad(alpha.water)"): "corrected",
    ("snGradSchemes", "snGrad(snGradLimited)"): "limited corrected 0.5",
    ("snGradSchemes", "snGrad(gradLeastSquares)"): "corrected",
}

MESH_NAMES = ["cartesian_nx5", "cartesian_nx20", "sheared"]
EXECUTORS = ["Serial", "CPU", "GPU"]


def _stage_case(mesh: str, dest: Path) -> Path:
    """Copy the case inputs and this mesh's dictionaries; the pybFoam worker meshes on top."""
    shutil.copytree(_CASE, dest, ignore=shutil.ignore_patterns("meshes"))
    shutil.copytree(dest / "0.orig", dest / "0")
    for name in ("blockMeshDict", "sphereCentre"):
        shutil.copy(_CASE / "meshes" / mesh / name, dest / "system")
    return dest


def _add_fixed_gradient_field(case: Path) -> None:
    """``TfixedGradient``: T with a nonzero fixedGradient wall (setExprFields sets T's values)."""
    shutil.copy(case / "0" / "T", case / "0" / "TfixedGradient")
    field = DictFile(case / "0" / "TfixedGradient")
    field.set(("FoamFile", "object"), "TfixedGradient")
    field.remove(("boundaryField", '"(walls|atmosphere)"'))
    field.set(("boundaryField", "walls"), {"type": "fixedGradient", "gradient": "uniform 50"})
    field.set(("boundaryField", "atmosphere"), {"type": "fixedValue", "value": "uniform 300"})
    field.write()


def _stage_two_phase_case(mesh: str, dest: Path) -> Path:
    """Copy the two-phase inputs, ``sharpSphere``'s controls and the mesh, its own or theirs."""
    shutil.copytree(_TWO_PHASE_CASE, dest, ignore=shutil.ignore_patterns("meshes"))
    shutil.copytree(dest / "0.orig", dest / "0")
    _add_fixed_gradient_field(dest)
    for name in ("controlDict", "fvSchemes", "fvSolution"):
        shutil.copy(_CASE / "system" / name, dest / "system")
    # interfaceProperties of the pybFoam mixture reads cAlpha and the nHat gradient
    solution = DictFile(dest / "system" / "fvSolution")
    solution.set(("solvers", "alpha.water", "cAlpha"), 1)
    solution.write()
    schemes = DictFile(dest / "system" / "fvSchemes")
    for entry, scheme in _TWO_PHASE_SCHEMES.items():
        schemes.set(entry, scheme)
    schemes.write()
    own_mesh = _TWO_PHASE_CASE / "meshes" / mesh
    mesh_dir = own_mesh if own_mesh.is_dir() else _CASE / "meshes" / mesh
    shutil.copy(mesh_dir / "blockMeshDict", dest / "system")
    return dest


class _WorkerPool:
    """Stages each mesh once and keeps one worker per backend/case/executor."""

    _stage = staticmethod(_stage_case)
    _of_script = _OF_WORKER
    _neon_script = _NEON_WORKER

    def __init__(self, tmp_path_factory: pytest.TempPathFactory) -> None:
        self._tmp = tmp_path_factory
        self._cases: dict[str, Path] = {}
        self._workers: dict[tuple[str, ...], _Worker] = {}
        self._gpu_available: bool | None = None

    def case_dir(self, mesh: str) -> Path:
        self.of_worker(mesh)  # ensures the case is staged
        return self._cases[mesh]

    def of_worker(self, mesh: str) -> _Worker:
        key = ("of", mesh)
        if key not in self._workers:
            case = self._stage(mesh, self._tmp.mktemp(mesh) / "case")
            worker = _Worker(self._of_script, case, "of", argv=[])
            worker.wait_ready()
            self._cases[mesh] = case
            self._workers[key] = worker
        return self._workers[key]

    def neon_worker(self, mesh: str, executor: str) -> _Worker:
        key = ("neon", mesh, executor)
        if key not in self._workers:
            self.of_worker(mesh)  # ensures the case is staged on disk
            self._workers[key] = _Worker(
                self._neon_script, self._cases[mesh], f"neon_{executor}", argv=[executor]
            )
        return self._workers[key]

    def gpu_available(self) -> bool:
        """Whether the neon GPU executor can be constructed on this host."""
        if self._gpu_available is None:
            env = {**os.environ, "FOAM_SIGFPE": "false"}
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import neon._neon as nn; nn.initialize(['probe']); "
                    "nn.GPUExecutor(); nn.finalize()",
                ],
                env=env,
                capture_output=True,
                timeout=120.0,
            )
            self._gpu_available = proc.returncode == 0
        return self._gpu_available

    def simulation(self, mesh: str, executor: str) -> _Simulation:
        """The session-cached case for ``mesh`` x ``executor``; skips an unavailable GPU."""
        if executor == "GPU" and not self.gpu_available():
            pytest.skip("no GPU executor available on this host")
        worker = self.of_worker(mesh)
        geometry = _Mesh(
            worker.evaluate("mesh.C", ()),
            worker.evaluate("mesh.V", ()),
            int(worker.evaluate("mesh.nInternalFaces", ())[0]),
        )
        return _Simulation(self, mesh, executor, geometry)

    def close(self) -> None:
        for worker in self._workers.values():
            worker.close()


class _TwoPhaseWorkerPool(_WorkerPool):
    """The worker pool of the ``twoPhase`` case."""

    _stage = staticmethod(_stage_two_phase_case)
    _of_script = _TEST_DIR / "_of_two_phase_worker.py"
    _neon_script = _NEON_TWO_PHASE_WORKER


@pytest.fixture(scope="session")
def parity_simulation(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Callable[[str, str], _Simulation]]:
    """Factory of ``(mesh, executor)`` case handles on the session's worker pool."""
    pool = _WorkerPool(tmp_path_factory)
    yield pool.simulation
    pool.close()


@pytest.fixture(scope="module")
def two_phase_simulation(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Callable[[str, str], _Simulation]]:
    """Factory of two-phase case handles; module scope frees its workers after the tests."""
    pool = _TwoPhaseWorkerPool(tmp_path_factory)
    yield pool.simulation
    pool.close()
