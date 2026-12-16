# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""grad(U) of both gradient bindings carries the neighbour gradient on processor faces.

The explicit viscous stress div(nu*dev2(T(grad(U)))) interpolates grad(U) to every face;
on a processor face OpenFOAM's processor patch gives it the neighbour cell's gradient. A
binding that left the own cell's gradient there gives other stresses in the cells next to
the rank boundary. ``GaussGreenGrad.grad_tensor`` (neoPimpleFoam) and
``GradScheme.grad_tensor`` (the NeoN solvers) are each checked: the stress on two ranks
equals the serial one, cell by cell.

The case is a 6x6x6 cube split in two along x by ``cases/split_x/decomposeParDict``, with
a smooth, non-uniform U written before decomposePar; ``_grad_tensor_parallel_worker.py``
runs once serially and once under ``mpirun -np 2``, and the cells are matched by their
centres. The tolerance is round-off: the sums run in another order on the ranks.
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
_WORKER = Path(__file__).parent / "_grad_tensor_parallel_worker.py"
_NPROCS = 2


def _velocity(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, z = np.asarray(mesh.C().internalField()).T
    return np.column_stack(
        [np.sin(np.pi * x) * np.cos(np.pi * y), x**2 * z, 0.3 * np.sin(2 * np.pi * x) + y * z]
    )


def _case() -> Pipeline:
    """The common dictionaries on a meshed cube with U, ready to decompose."""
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
            "U", dimensions=Dim.VELOCITY, internal=_velocity, bc={ALL_PATCHES: ZeroGradientBC()}
        )
    )


def _by_centre(dumps: list[Path]) -> np.ndarray:
    """The stresses of all dumps, sorted by cell centre."""
    loaded = [np.load(dump) for dump in dumps]
    centres = np.concatenate([dump["C"] for dump in loaded])
    stress = np.concatenate([dump["stress"] for dump in loaded])
    return stress[np.lexsort(np.round(centres, 12).T)]


@pytest.mark.parametrize("binding", ["GaussGreenGrad", "GradScheme"])
@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_viscous_stress_on_two_ranks_equals_serial(
    executor: str, binding: str, tmp_path: Path
) -> None:
    if executor == "GPU" and not backends.POOL.gpu_available():
        pytest.skip("no GPU executor available on this host")
    worker = [sys.executable, str(_WORKER), executor, binding]
    serial = (_case() | run(*worker)).build_at(tmp_path / "serial")
    parallel = (_case() | run("decomposePar") | run(*worker, "-parallel", np=_NPROCS)).build_at(
        tmp_path / "parallel"
    )

    expected = _by_centre([serial.path / "stress_0.npz"])
    actual = _by_centre([parallel.path / f"stress_{rank}.npz" for rank in range(_NPROCS)])

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=1e-12 * np.abs(expected).max(),
        err_msg=f"div(nu*dev2(T(grad(U)))) with {binding}, 6x6x6 cube, {executor}",
    )
