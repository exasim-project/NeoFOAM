# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Each Python boundary condition must act like the OpenFOAM one.

It must give the same face values, and a scalar field must need a reference level in the same cases.

Both are configured with the same entries on ``xMin`` (four faces) of a cube with 2 x 2 x 2 cells.
OpenFOAM provides the expected values, so they are independent of our code.
The tolerance only allows for floating-point rounding. Each worker process owns one Foam::Time.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from neofoam.tooling.casebuild import CaseDir, block_mesh, from_template, patch

HERE = Path(__file__).parent


class BC(NamedTuple):
    field: str
    type: str
    entries: dict[str, object]


def bc(field: str, type_: str, **entries: object) -> BC:
    return BC(field, type_, entries)


LOOKUP_KAPPA = {"kappaMethod": "lookup", "kappa": "kappa"}
WALL_HEAT = "externalWallHeatFluxTemperature"

BCS = {
    # Fixed value and fixed gradient
    "fixedValue": bc("T", "fixedValue", value="nonuniform List<scalar> 4(310 320 330 340)"),
    "fixedValue-table": bc("T", "uniformFixedValue", uniformValue="table ((-1 310) (1 350))"),
    "fixedValue-vector": bc("U", "fixedValue", value="uniform (1 2 3)"),
    "noSlip": bc("U", "noSlip"),
    "fixedMean": bc("p", "fixedMean", meanValue=20.0),
    "fixedMean-vector": bc("U", "fixedMean", meanValue="(1 2 3)"),
    "zeroGradient": bc("T", "zeroGradient"),
    "fixedGradient": bc("T", "fixedGradient", gradient="uniform 100"),
    # Switch on the flux direction
    "inletOutlet": bc("T", "inletOutlet", inletValue="uniform 350"),
    "inletOutlet-rhoPhi": bc("T", "inletOutlet", phi="rhoPhi", inletValue="uniform 350"),
    "inletOutlet-vector": bc("U", "inletOutlet", inletValue="uniform (9 8 7)"),
    "outletInlet": bc("T", "outletInlet", outletValue="uniform 350"),
    # Pressure and velocity
    "totalPressure": bc("p", "totalPressure", p0="uniform 100"),
    "pressureInlet": bc("U", "pressureInletVelocity"),
    "pressureInlet-rhoPhi": bc("U", "pressureInletVelocity", phi="rhoPhi"),
    "flowRate-volume": bc("U", "flowRateInletVelocity", volumetricFlowRate=2.0),
    "flowRate-mass": bc("U", "flowRateInletVelocity", massFlowRate=2.0),
    # Normal and tangential parts differ
    "slip": bc("U", "slip"),
    "pressureInletOutlet": bc("U", "pressureInletOutletVelocity"),
    # Wall heat flux
    "heatFlux-flux": bc("T", WALL_HEAT, mode="flux", q="uniform 1000", **LOOKUP_KAPPA),
    "heatFlux-power": bc("T", WALL_HEAT, mode="power", Q=1000.0, **LOOKUP_KAPPA),
    "heatFlux-coefficient": bc(
        "T",
        WALL_HEAT,
        mode="coefficient",
        h="uniform 25",
        Ta=280.0,
        thicknessLayers="(0.1)",
        kappaLayers="(0.5)",
        **LOOKUP_KAPPA,
    ),
}


@pytest.fixture(scope="module")
def cube(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    template = from_template(HERE / "cases/bcComparison")
    return (template | block_mesh()).build_at(tmp_path_factory.mktemp("bcs") / "cube")


def run(case: CaseDir, backend: str, field: str) -> Any:
    """Correct the field once in its own process and return what the worker saved."""
    worker = HERE / "_openfoam_bcs_worker.py"
    result = subprocess.run(
        [sys.executable, worker, backend, field], cwd=case.path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return np.load(case.path / "xMin.npz")


@pytest.mark.parametrize("backend", ["pybFoam", "NeoN"])
@pytest.mark.parametrize("bc", BCS.values(), ids=BCS.keys())
def test_python_bc_matches_openfoam(cube: CaseDir, tmp_path: Path, bc: BC, backend: str) -> None:
    entries = {f"boundaryField.xMin.{key}": value for key, value in bc.entries.items()}
    native = {"boundaryField.xMin.type": bc.type}
    python = {"boundaryField.xMin.type": "mixed", "boundaryField.xMin.bc_type": bc.type}

    openfoam_case = (cube | patch(f"0/{bc.field}", entries | native)).build_at(tmp_path / "foam")
    python_case = (cube | patch(f"0/{bc.field}", entries | python)).build_at(tmp_path / "python")

    expected = run(openfoam_case, "OpenFOAM", bc.field)
    actual = run(python_case, backend, bc.field)

    for name in expected.files:
        np.testing.assert_allclose(
            actual[name], expected[name], rtol=1e-12, atol=1e-12, err_msg=f"{bc.type}: {name}"
        )
