# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``nfb.residual(system, T)`` on two ranks equals the serial residual, cell by cell.

On a decomposed mesh the assembled system keeps the coefficients of the processor faces
in its off-diagonal block; the residual has to multiply them with the neighbour values
the processor patches of T hold, or the cells next to the rank boundary are wrong.

The system is div(phi, T) + laplacian(Gamma, T), both implicit, on a 6x6x6 cube split
in two along x by ``cases/split_x/decomposeParDict``; T and U are smooth, non-uniform
fields written before decomposePar, so both runs read the same values.
``_residual_parallel_worker.py`` runs once serially and once under ``mpirun -np 2``,
and the cells are matched by their centres. The tolerance is round-off: the sums run
in another order on the ranks. Under MPI the GPU executor stages through host
buffers, OpenMPI here is not CUDA-aware.
"""

from __future__ import annotations

import sys
from pathlib import Path

import backends
import numpy as np
import pybFoam as pyf
import pytest
from _templates.control import CONTROL
from _templates.meshes import ONE_WALL

from neofoam.fields.bc import ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Pipeline,
    block_mesh,
    box,
    copy,
    field,
    from_template,
    run,
    write,
)

_CASES = Path(__file__).parent / "cases"
_WORKER = Path(__file__).parent / "_residual_parallel_worker.py"
_NPROCS = 2


def _centres(mesh: pyf.fvMesh) -> np.ndarray:
    return np.asarray(mesh.C().internalField())


def _temperature(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, z = _centres(mesh).T
    return 2.0 + np.sin(np.pi * x) * np.cos(np.pi * y) + 0.3 * z


def _velocity(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, z = _centres(mesh).T
    return np.column_stack(
        [1.0 + np.sin(np.pi * y), 0.5 + np.cos(np.pi * x), 0.1 + 0.2 * np.sin(np.pi * z)]
    )


def _case() -> Pipeline:
    """The common dictionaries on a meshed cube with T and U, ready to decompose."""
    return (
        from_template(_CASES / "common")
        | write(
            "system/controlDict",
            CONTROL
            | {
                "application": "none",
                "endTime": 1,
                "deltaT": 1,
                "writeControl": "runTime",
                "writeInterval": 1,
                "writePrecision": 17,
                "timePrecision": 16,
            },
        )
        | copy(_CASES / "split_x" / "decomposeParDict", "system/decomposeParDict")
        | block_mesh(box(n=(6, 6, 6), dims=(1.0, 1.0, 1.0), patches=ONE_WALL))
        | field(
            "T",
            dimensions=Dim.TEMPERATURE,
            internal=_temperature,
            bc={ALL_PATCHES: ZeroGradientBC()},
        )
        | field(
            "U", dimensions=Dim.VELOCITY, internal=_velocity, bc={ALL_PATCHES: ZeroGradientBC()}
        )
    )


def _by_centre(dumps: list[Path]) -> np.ndarray:
    """The residuals of all dumps, sorted by cell centre."""
    loaded = [np.load(dump) for dump in dumps]
    centres = np.concatenate([dump["C"] for dump in loaded])
    residual = np.concatenate([dump["residual"] for dump in loaded])
    order = np.lexsort(np.round(centres, 12).T)
    return residual[order]


@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_residual_on_two_ranks_equals_serial(
    executor: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if executor == "GPU" and not backends.POOL.gpu_available():
        pytest.skip("no GPU executor available on this host")
    monkeypatch.setenv("NEON_FORCE_HOST_BUFFER", "1")
    serial = (_case() | run(sys.executable, str(_WORKER), executor)).build_at(tmp_path / "serial")
    parallel = (
        _case()
        | run("decomposePar")
        | run(sys.executable, str(_WORKER), executor, "-parallel", np=_NPROCS)
    ).build_at(tmp_path / "parallel")

    expected = _by_centre([serial.path / "residual_0.npz"])
    actual = _by_centre([parallel.path / f"residual_{rank}.npz" for rank in range(_NPROCS)])

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=1e-12 * np.abs(expected).max(),
        err_msg=f"div(phi, T) + laplacian(Gamma, T) residual, 6x6x6 cube, {executor}",
    )
