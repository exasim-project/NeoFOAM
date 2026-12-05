# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF face operators refuse a decomposed mesh instead of misreading its processor faces.

Their boundary loops treat every boundary face as a face of a non-coupled patch:
on a processor face that would take the patch value where OpenFOAM takes the
neighbour rank's cell (the gradient, nHatf, upwind and vanLeer fluxes, snGrad, the
curvature's surface integral, reconstruct) or zero a compression velocity OpenFOAM
keeps. Until the halo values are wired in, each
binding must raise on a mesh with processor patches, on every rank.

The case is ``sharpSphere`` on the 5x5x5 mesh, split in two along x by its
``system/decomposeParDict``; ``_neon_parallel_worker.py`` runs once per rank
under one ``mpirun`` and dumps what every binding raised. ``mpirun`` and
``decomposePar`` are hard dependencies, as in the solver's parallel tests.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import _stage_case

_WORKER = Path(__file__).parent / "_neon_parallel_worker.py"
_NPROCS = 2

_UNSUPPORTED = "coupled (processor) patches are not supported"
_MULES = (
    f"RuntimeError: MULES: {_UNSUPPORTED}: the local extrema would need the patch-neighbour values"
)

# binding -> what it raises on every rank
EXPECTED_ERRORS = {
    "upwind_flux": f"RuntimeError: upwindAlphaFlux: {_UNSUPPORTED}",
    "vanleer_flux": f"RuntimeError: vanLeerAlphaFlux: {_UNSUPPORTED}",
    "interface_nhatf": f"RuntimeError: computeNHatf: {_UNSUPPORTED}",
    "interface_compression_velocity": f"RuntimeError: interfaceCompressionVelocity: {_UNSUPPORTED}",
    "add_interface_compression_flux": f"RuntimeError: addInterfaceCompressionFlux: {_UNSUPPORTED}",
    "mules_explicit_solve": _MULES,
    "mules_correct": _MULES,
    "linear_interpolate": f"RuntimeError: linearInterpolate: {_UNSUPPORTED}",
    "interface_curvature": f"RuntimeError: interfaceCurvature: {_UNSUPPORTED}",
    "gravity_face_force": f"RuntimeError: snGrad(alpha): {_UNSUPPORTED}",
    "surface_tension_face_force": f"RuntimeError: snGrad(alpha): {_UNSUPPORTED}",
    "buoyant_momentum_flux": f"RuntimeError: snGrad(alpha): {_UNSUPPORTED}",
    "reconstruct": f"RuntimeError: reconstruct: {_UNSUPPORTED}",
    "update_velocity_buoyant_split": f"RuntimeError: reconstruct: {_UNSUPPORTED}",
}


def _run(command: list[str], case: Path) -> None:
    result = subprocess.run(command, cwd=case, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (
        f"{command} failed in {case}:\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    )


@pytest.fixture(scope="module")
def errors(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str | None]]:
    """Mesh and decompose the case, probe the bindings on two ranks, return both dumps."""
    case = _stage_case("cartesian_nx5", tmp_path_factory.mktemp("parallel") / "case")
    _run(["blockMesh"], case)
    _run(["decomposePar"], case)
    _run(["mpirun", "-np", str(_NPROCS), sys.executable, str(_WORKER), str(case)], case)
    return [
        json.loads((case / f"parallel_errors_{rank}.json").read_text()) for rank in range(_NPROCS)
    ]


@pytest.mark.parametrize("binding", EXPECTED_ERRORS)
def test_vof_binding_refuses_processor_patches(
    errors: list[dict[str, str | None]], binding: str
) -> None:
    assert [rank[binding] for rank in errors] == [EXPECTED_ERRORS[binding]] * _NPROCS
