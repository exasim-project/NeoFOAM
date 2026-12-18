# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""bound() and courant_numbers() on two ranks give the serial result.

Both reduce over the cells, and the volume fields store the ghost cells behind the owned
cells: a reduction that ran over the internal vector would count the neighbour rank's cells
twice. bound() also exchanges its floored field's ghost cells to average it over the
processor faces, so the decision to bound has to be the same on every rank: T is negative
only in a block left of the x = 0.5 split, i.e. on rank 0 alone, and a rank that skipped the
bounding on its local minimum would leave rank 0 without its ghost cells.

The case is a 6x6x6 cube split in two along x by ``cases/split_x/decomposeParDict``, with T,
alpha and U written before decomposePar; ``_bound_courant_parallel_worker.py`` runs serially
and under ``mpirun -np 2``. The bounded cells take a face-area weighted average, summed in
another order on the ranks, so T is compared to round-off; the Courant numbers are maxima of
the same per-cell sums.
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
_WORKER = Path(__file__).parent / "_bound_courant_parallel_worker.py"
_NPROCS = 2

#: Round-off of the face sums, relative to the peak.
_TOLERANCE = 1e-12


def _centres(mesh: pyf.fvMesh) -> np.ndarray:
    return np.asarray(mesh.C().internalField())


def _temperature(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, z = _centres(mesh).T
    values = 1.0 + x + 2.0 * y + 3.0 * z
    values[(x > 0.3) & (x < 0.5) & (y < 0.5)] = -1.0
    return values


def _alpha(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, _ = _centres(mesh).T
    return 0.5 + 0.45 * np.sin(2.0 * np.pi * x) * np.cos(np.pi * y)


def _velocity(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, z = _centres(mesh).T
    return np.column_stack(
        [1.0 + np.sin(np.pi * y), 0.5 + np.cos(np.pi * x), 0.1 + 0.2 * np.sin(np.pi * z)]
    )


def _case() -> Pipeline:
    """The common dictionaries on a meshed cube with T, alpha and U, ready to decompose."""
    zero_gradient = {ALL_PATCHES: ZeroGradientBC()}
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
        | field("T", dimensions=Dim.TEMPERATURE, internal=_temperature, bc=zero_gradient)
        | field("alpha", dimensions=Dim.NONE, internal=_alpha, bc=zero_gradient)
        | field("U", dimensions=Dim.VELOCITY, internal=_velocity, bc=zero_gradient)
    )


def _run(executor: str, role: str, tmp_path: Path) -> tuple[list[Path], list[Path]]:
    """The serial and the per-rank dumps of *role*."""
    if executor == "GPU" and not backends.POOL.gpu_available():
        pytest.skip("no GPU executor available on this host")
    worker = [sys.executable, str(_WORKER), executor, role]
    serial = (_case() | run(*worker)).build_at(tmp_path / "serial")
    parallel = (_case() | run("decomposePar") | run(*worker, "-parallel", np=_NPROCS)).build_at(
        tmp_path / "parallel"
    )
    ranks = [parallel.path / f"{role}_{rank}.npz" for rank in range(_NPROCS)]
    return [serial.path / f"{role}_0.npz"], ranks


def _by_centre(dumps: list[Path], name: str) -> np.ndarray:
    """*name* of all dumps, sorted by cell centre."""
    loaded = [np.load(dump) for dump in dumps]
    centres = np.concatenate([dump["C"] for dump in loaded])
    values = np.concatenate([dump[name] for dump in loaded])
    return values[np.lexsort(np.round(centres, 12).T)]


@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_bound_on_two_ranks_equals_serial(executor: str, tmp_path: Path) -> None:
    serial, ranks = _run(executor, "bound", tmp_path)

    expected = _by_centre(serial, "T")
    actual = _by_centre(ranks, "T")

    assert expected.min() >= 1e-3, "the serial bound() left cells below the floor"
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=_TOLERANCE * np.abs(expected).max(),
        err_msg=f"bound(T, 1e-3), 6x6x6 cube, negative block on rank 0 only, {executor}",
    )


@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_courant_numbers_on_two_ranks_equal_serial(executor: str, tmp_path: Path) -> None:
    serial, ranks = _run(executor, "courant", tmp_path)

    expected = np.load(serial[0])["courant"]

    for dump in ranks:
        np.testing.assert_allclose(
            np.load(dump)["courant"],
            expected,
            rtol=_TOLERANCE,
            atol=0,
            err_msg=f"(CoNum, alphaCoNum) on {dump.name}, 6x6x6 cube, {executor}",
        )
