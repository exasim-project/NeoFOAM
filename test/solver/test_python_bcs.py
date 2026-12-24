# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The solvers with Python boundary conditions must reproduce pimpleFoam and simpleFoam.

OpenFOAM runs a laminar duct with its own boundary conditions, a solver runs the same case with
every patch of ``U`` and ``p`` switched to the Python ones. All linear solves converge to 1e-12;
the tolerance leaves room for the errors this adds up to in ten steps.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import run, solver
from _templates import LAMINAR_BOX
from _templates.control import run_for

from neofoam.solver.incompressibleFluid import run as run_pybfoam
from neofoam.solver.incompressibleFluidNeoN import run as run_neon
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, empty, patch, write
from solver._python_bcs import Boundaries, boundary_conditions
from solver.incompressibleFluid.comparison_helpers import (
    NEON_PRESSURE_AMG,
    converge_linear_solves,
    use_linear_solver,
)

WALL = {"type": "noSlip"}
ZERO_GRADIENT = {"type": "zeroGradient"}
P_OUTLET = {"type": "fixedValue", "value": "uniform 0"}
P = {"inlet": ZERO_GRADIENT, "outlet": P_OUTLET, "walls": ZERO_GRADIENT}
U_INLET = {"type": "fixedValue", "value": "uniform (1 0 0)"}

CASES: dict[str, Boundaries] = {
    "fixed-inlet": {"U": {"inlet": U_INLET, "outlet": ZERO_GRADIENT, "walls": WALL}, "p": P},
    # The flow turns round, so the outlet switches between its two states.
    "inletOutlet": {
        "U": {
            "inlet": {
                "type": "uniformFixedValue",
                "uniformValue": "table ((0 (1 0 0)) (0.1 (-0.5 0 0)))",
            },
            "outlet": {"type": "inletOutlet", "inletValue": "uniform (-0.5 0 0)"},
            "walls": WALL,
        },
        "p": P,
    },
    "flowRate": {
        "U": {
            "inlet": {"type": "flowRateInletVelocity", "volumetricFlowRate": 0.25},
            "outlet": ZERO_GRADIENT,
            "walls": WALL,
        },
        "p": P,
    },
    "totalPressure": {
        "U": {
            "inlet": {"type": "pressureInletVelocity"},
            "outlet": ZERO_GRADIENT,
            "walls": WALL,
        },
        "p": P | {"inlet": {"type": "totalPressure", "p0": "uniform 1"}},
    },
    # No patch fixes the pressure, so the solver needs a reference value.
    "closed": {
        "U": {"inlet": WALL, "outlet": WALL, "walls": U_INLET | {"value": "uniform (0 1 0)"}},
        "p": {name: ZERO_GRADIENT for name in P},
    },
    # As above, and the outflow is scaled to balance the inflow. There must be one at the start.
    "closed-outlet": {
        "U": {"inlet": U_INLET, "outlet": ZERO_GRADIENT, "walls": WALL},
        "p": {name: ZERO_GRADIENT for name in P},
    },
}


@pytest.fixture(scope="module")
def duct(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    pipeline = (
        LAMINAR_BOX
        | patch("system/fvSolution", {"PIMPLE.pRefCell": 0, "PIMPLE.pRefValue": 0})
        | run_for(0.2, deltaT=0.02)
        | block_mesh()
        | (lambda case: converge_linear_solves(case.path))
    )
    return pipeline.build_at(tmp_path_factory.mktemp("duct") / "duct")


def build(duct: CaseDir, path: Path, boundaries: Boundaries, python: bool) -> CaseDir:
    """The duct with ``boundaries``, as OpenFOAM's conditions or as the Python ones."""
    moving = boundaries is CASES["closed-outlet"]
    start = patch("0/U", {"internalField": f"uniform ({int(moving)} 0 0)"})
    return (duct | start | boundary_conditions(boundaries, python)).build_at(path)


def pybfoam() -> None:
    run_pybfoam(["incompressibleFluid"])


def neon() -> None:
    run_neon(["incompressibleFluidNeoN"])


#: The same duct solved for the steady state by SIMPLE.
STEADY = (
    empty()
    | patch("system/fvSchemes", {"ddtSchemes.default": "steadyState"})
    | patch(
        "system/fvSolution",
        {
            "SIMPLE": {"nNonOrthogonalCorrectors": 0, "pRefCell": 0, "pRefValue": 0},
            "relaxationFactors": {"fields": {"p": 0.3}, "equations": {"U": 0.7}},
        },
        remove=["PIMPLE"],
    )
)
#: SIMPLEC, the ``consistent`` branch of SIMPLE.
STEADY_CONSISTENT = STEADY | patch("system/fvSolution", {"SIMPLE.consistent": True})

#: The whole duct slides along x, so every step projects the flux with ``correctPhi``.
SLIDING = empty() | write(
    "constant/dynamicMeshDict",
    {
        "dynamicFvMesh": "dynamicMotionSolverFvMesh",
        "motionSolver": "solidBody",
        "solidBodyMotionFunction": "linearMotion",
        "linearMotionCoeffs": {"velocity": "(0.25 0 0)"},
    },
)
PCORR = patch(
    "system/fvSolution",
    {
        f"solvers.{name}": {
            "solver": "PCG",
            "preconditioner": "DIC",
            "tolerance": 1e-12,
            "relTol": 0,
        }
        for name in ("pcorr", "pcorrFinal")
    },
)


@pytest.mark.parametrize("solve", [pybfoam, neon])
@pytest.mark.parametrize("boundaries", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize(
    ("variant", "native"),
    [
        pytest.param(empty(), "pimpleFoam", id="PIMPLE"),
        pytest.param(STEADY, "simpleFoam", id="SIMPLE"),
        pytest.param(STEADY_CONSISTENT, "simpleFoam", id="SIMPLEC"),
        pytest.param(SLIDING | PCORR, "pimpleFoam", id="moving-mesh"),
    ],
)
def test_solver_with_python_bcs_matches_openfoam(
    duct: CaseDir,
    tmp_path: Path,
    boundaries: Boundaries,
    solve: Any,
    variant: Pipeline,
    native: str,
) -> None:
    case = (duct | variant).build_at(tmp_path / "case")
    openfoam_case = build(case, tmp_path / "openfoam", boundaries, python=False)
    python_case = build(case, tmp_path / "python", boundaries, python=True)
    if solve is neon:
        if boundaries is CASES["closed-outlet"]:
            pytest.skip("the NeoN solver has no adjustPhi, with native patches neither")
        if (case.path / "constant/dynamicMeshDict").exists():
            pytest.skip("the NeoN solver has no moving mesh")
        use_linear_solver("incompressibleFluidNeoN", python_case.path, NEON_PRESSURE_AMG)

    expected = run(openfoam_case, solver(native))
    run(python_case, solve)

    for field in ("U", "p"):
        actual = python_case.read_field(field, time="0.2")
        np.testing.assert_allclose(actual, expected[field], rtol=0, atol=1e-7, err_msg=field)
