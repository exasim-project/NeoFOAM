# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Buoyant and two-phase flow with Python boundary conditions must reproduce OpenFOAM.

Patches without a Python counterpart yet (``fixedFluxPressure``, ``prghPressure``,
``pressureInletOutletVelocity``) keep OpenFOAM's condition in both runs, so the two kinds are
mixed in one field.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import run, solver

from neofoam.solver.incompressibleFluid import run as run_pybfoam
from neofoam.solver.incompressibleFluidNeoN import run as run_neon
from neofoam.solver.incompressibleVoF import run as run_vof
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, empty
from solver._python_bcs import Boundaries, boundary_conditions
from solver.incompressibleFluidNeoN.hotroom_cases import hotroom
from solver.incompressibleVoF.dam_break import DAM_BREAK, ISO_ADVECTOR

NO_SLIP = {"type": "noSlip"}
ZERO_GRADIENT = {"type": "zeroGradient"}
#: Hotter towards one side. 20 x 20 faces.
FLOOR_TEMPERATURES = " ".join(str(300 + 15 * (i % 20)) for i in range(400))
HOT_FLOOR = {
    "type": "fixedValue",
    "value": f"nonuniform List<scalar> 400({FLOOR_TEMPERATURES})",
}
COLD = {"type": "fixedValue", "value": "uniform 300"}
FROM_OUTSIDE = {
    "type": "inletOutlet",
    "inletValue": "uniform 300",
    **{name: "uniform 300" for name in ("refValue", "value")},
}
OPEN = {"type": "fixedValue", "value": "uniform 0"}

#: Closed: ``p_rgh`` needs a reference value.
CLOSED_ROOM: Boundaries = {
    "U": {"floor": NO_SLIP, "ceiling": NO_SLIP, "fixedWalls": NO_SLIP},
    "T": {"floor": HOT_FLOOR, "ceiling": COLD, "fixedWalls": ZERO_GRADIENT},
}
#: Air leaves and enters through the ceiling.
OPEN_ROOM: Boundaries = {
    "U": {"floor": NO_SLIP, "ceiling": ZERO_GRADIENT, "fixedWalls": NO_SLIP},
    "T": {"floor": HOT_FLOOR, "ceiling": FROM_OUTSIDE, "fixedWalls": ZERO_GRADIENT},
    "p_rgh": {"ceiling": OPEN},
}
#: All walls and the open top, whose velocity keeps ``pressureInletOutletVelocity``.
WALLS = ("leftWall", "rightWall", "lowerWall")
DAM: Boundaries = {
    "alpha.water": {
        **{wall: ZERO_GRADIENT for wall in WALLS},
        "atmosphere": {"type": "inletOutlet", "inletValue": "uniform 0"},
    },
    "U": {wall: NO_SLIP for wall in WALLS},
    "p_rgh": {"atmosphere": {"type": "totalPressure", "p0": "uniform 0"}},
}


def pybfoam() -> None:
    run_pybfoam(["incompressibleFluid"])


def neon() -> None:
    run_neon(["incompressibleFluidNeoN"])


def vof() -> None:
    run_vof(["incompressibleVoF"])


def assert_equal_fields(
    actual: CaseDir, expected: CaseDir, fields: tuple[str, ...], rtol: float = 1e-8
) -> None:
    """The last written cell values agree to ``rtol`` of the largest one."""
    for field in fields:
        reference = expected.read_field(field)
        atol = rtol * float(np.abs(reference).max())
        assert atol > 0
        np.testing.assert_allclose(
            actual.read_field(field), reference, rtol=0, atol=atol, err_msg=field
        )


@pytest.mark.parametrize("solve", [pybfoam, neon])
@pytest.mark.parametrize(
    "boundaries", [pytest.param(CLOSED_ROOM, id="closed"), pytest.param(OPEN_ROOM, id="open")]
)
def test_buoyant_flow_with_python_bcs_matches_openfoam(
    tmp_path: Path, boundaries: Boundaries, solve: Any
) -> None:
    room = hotroom("hotRoomLaminar") | block_mesh()
    openfoam = (room | boundary_conditions(boundaries, python=False)).build_at(tmp_path / "native")
    python = (room | boundary_conditions(boundaries, python=True)).build_at(tmp_path / "python")

    run(openfoam, solver("buoyantBoussinesqPimpleFoam"))
    run(python, solve)

    if boundaries is OPEN_ROOM:
        assert_equal_fields(python, openfoam, ("U", "T", "p_rgh"))
    else:
        # Only 5e-4 m/s, of which the linear solves leave 1e-10. The pybFoam solver sets
        # the free level of p_rgh differently, with OpenFOAM's conditions too.
        assert_equal_fields(python, openfoam, ("U", "T"), rtol=1e-6)


@pytest.mark.parametrize(
    ("scheme", "native"),
    [
        pytest.param(empty(), "interFoam", id="MULES"),
        pytest.param(empty() | ISO_ADVECTOR, "interIsoFoam", id="isoAdvector"),
    ],
)
def test_two_phase_flow_with_python_bcs_matches_openfoam(
    tmp_path: Path, scheme: Pipeline, native: str
) -> None:
    dam = DAM_BREAK | scheme
    openfoam = (dam | boundary_conditions(DAM, python=False)).build_at(tmp_path / "native")
    python = (dam | boundary_conditions(DAM, python=True)).build_at(tmp_path / "python")

    run(openfoam, solver(native))
    run(python, vof)

    assert_equal_fields(python, openfoam, ("alpha.water", "U", "p_rgh"))
