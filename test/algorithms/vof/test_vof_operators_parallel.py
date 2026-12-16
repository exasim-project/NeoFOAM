# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF bindings give OpenFOAM's values on every rank of a decomposed mesh.

On a processor face OpenFOAM interpolates like a coupled patch, lerp(N, P, w) with the
neighbour rank's value, takes the neighbour's cell gradient in the vanLeer limiter and
nHatf, keeps the compression velocity it zeroes on walls, and gives volume fields the
neighbour's cell value; a binding that treated the face as a wall face would differ
there. Each binding is compared with the OpenFOAM expression it stands for, evaluated
by pybFoam on the same rank (``-parallel``), over the internal faces (or cells) and
every patch, the processor patch included. The MULES bindings still refuse processor
patches: their extrema and limiter need the neighbour rank's values too.

The case is ``sharpSphere`` with a smooth phase fraction (so the limiter sees every
slope ratio) and a non-uniform U, written before decomposePar and split in two along x
by its ``system/decomposeParDict`` (the cut runs through the interface): on the 5x5x5
mesh with uncorrected snGrad, and on the sheared mesh with corrected snGrad, whose
non-orthogonal correction on processor faces takes the neighbour rank's gradient.
``_neon_parallel_worker.py`` runs once per rank under one ``mpirun``.

Tolerance: Serial sums every face in OpenFOAM's order, so it is exact; only nHatf
gets 1e-15 of its peak, as the reference averages the cell volumes of deltaN over its
own rank (pybFoam has no global sum) where OpenFOAM averages over all ranks: an ulp
apart, which shows on faces where |grad alpha| is far below deltaN. CPU (threads)
and GPU sum the Gauss gradient atomically, in an order that changes from run to run,
and the GPU fuses multiply-adds; the vanLeer slope ratio divides two such gradients,
so those runs agree to round-off of the field peak.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pybFoam as pyf
import pytest

from neofoam.fields.bc import ZeroGradientBC
from neofoam.tooling.casebuild import ALL_PATCHES, Dim, field, patch, run

from .conftest import EXECUTORS, _sharp_sphere, _WorkerPool

_WORKER = Path(__file__).parent / "_neon_parallel_worker.py"
_NPROCS = 2

BINDINGS = [
    "upwind_flux",
    "vanleer_flux",
    "interface_nhatf",
    "interface_compression_velocity",
    "alpha_phase_flux",
    "linear_interpolate",
    "interface_curvature",
    "gravity_face_force",
    "surface_tension_face_force",
    "buoyant_momentum_flux",
    "reconstruct",
    "update_velocity_buoyant_split",
]

_MULES = (
    "RuntimeError: MULES: coupled (processor) patches are not supported: "
    "the local extrema would need the patch-neighbour values"
)


def _alpha(mesh: pyf.fvMesh) -> np.ndarray:
    radius = np.linalg.norm(np.asarray(mesh.C().internalField()) - 0.5, axis=1)
    return 0.5 * (1.0 + np.tanh((0.3 - radius) / 0.15))


def _velocity(mesh: pyf.fvMesh) -> np.ndarray:
    x, y, z = np.asarray(mesh.C().internalField()).T
    return np.column_stack([0.5 - y + 0.2 * x, x - 0.5, 0.2 + 0.3 * np.sin(np.pi * z)])


# mesh -> snGrad scheme: the sheared mesh has non-orthogonal processor faces
MESHES = {"cartesian_nx5": "uncorrected", "sheared": "corrected"}


@pytest.fixture(
    scope="module",
    params=[(mesh, executor) for mesh in MESHES for executor in EXECUTORS],
    ids=lambda param: "-".join(param),
)
def ranks(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, list[Path]]:
    """Mesh, fill and decompose the case, run the worker on two ranks, return the dumps."""
    mesh, executor = request.param
    if executor == "GPU" and not _WorkerPool(tmp_path_factory).gpu_available():
        pytest.skip("no GPU executor available on this host")
    case = (
        (
            _sharp_sphere(mesh)
            | patch("system/fvSchemes", {"snGradSchemes.default": MESHES[mesh]})
            | run("blockMesh")
            | field("alpha", internal=_alpha, bc={ALL_PATCHES: ZeroGradientBC()})
            | field("U", internal=_velocity, bc={ALL_PATCHES: ZeroGradientBC()})
            | field(
                "UScratch",
                dimensions=Dim.VELOCITY,
                internal=(0.0, 0.0, 0.0),
                bc={ALL_PATCHES: ZeroGradientBC()},
            )
            | run("decomposePar")
            | run(sys.executable, str(_WORKER), executor, np=_NPROCS)
        )
        .build_at(tmp_path_factory.mktemp(f"parallel_{mesh}_{executor}") / "case")
        .path
    )
    return executor, [case / f"parallel_{rank}" for rank in range(_NPROCS)]


def _tolerance(executor: str, binding: str) -> float:
    """Relative to the field peak; see the module docstring."""
    if executor != "Serial":
        return 1e-12
    return 1e-15 if binding == "interface_nhatf" else 0.0


@pytest.mark.parametrize("binding", BINDINGS)
def test_vof_binding_matches_openfoam_on_every_rank(
    ranks: tuple[str, list[Path]], binding: str
) -> None:
    executor, dumps = ranks
    for rank, dump in enumerate(dumps):
        values = np.load(dump.with_suffix(".npz"))
        expected = values[f"{binding}_ref"]
        np.testing.assert_allclose(
            values[binding],
            expected,
            rtol=0,
            atol=_tolerance(executor, binding) * np.abs(expected).max(),
            err_msg=f"{binding}, sharpSphere on {_NPROCS} ranks, rank {rank}, {executor}",
        )


@pytest.mark.parametrize("binding", ["mules_explicit_solve", "mules_correct"])
def test_mules_binding_refuses_processor_patches(
    ranks: tuple[str, list[Path]], binding: str
) -> None:
    _, dumps = ranks
    errors = [
        json.loads((dump.parent / f"parallel_errors_{rank}.json").read_text())
        for rank, dump in enumerate(dumps)
    ]
    assert [rank[binding] for rank in errors] == [_MULES] * _NPROCS
