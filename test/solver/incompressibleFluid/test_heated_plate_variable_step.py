# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The heated plate on a time step that changes every step: the plate's heat balances.

``VARIABLE_STEP`` lays over the heated plate case (see
``test_heated_plate``) adaptive stepping for the fluid (``maxCo 0.1`` binds from the
first step) from a 0.004 s start; the coupled regions step the smallest step either
asks for, so the plate is solved transiently on a ``deltaT`` that shrinks with the
flow (measured 2.48e-3 to 2.27e-3 s), each step re-solved by the coupling loop.

Per step, the plate's implicit Euler balance must close: the change of its heat
``rho cp sum(V T)`` is ``deltaT`` times the heat flowing in through the coupled top (the
flux it received) and the fixed-temperature bottom (``k deltaCoeffs (T_wall - T_cell)``,
exact on the orthogonal mesh); the other patches are adiabatic. It holds only if the
plate's solve took the agreed step, the step's old time once and the received flux
whole. The 1e-12 linear solves leave a residual imbalance (measured below 4e-12 of the heat
through both patches, 6.3 to 17.6 J/m a step). ``BALANCE_TOL`` is 3e-10 of the largest net heat
of a step (17.1 J/m): 5.1e-9 J/m, under 1e-9 of the heat through both patches of any step.
"""

from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run

from neofoam.tooling.casebuild import empty, patch
from solver.incompressibleFluid._heated_plate import CASE, meshed, run_cht

START_DELTA_T = 0.004

#: a growing time step: the Courant number caps the fluid's step, the plate takes the step
#: the two agree on; written at the end only
VARIABLE_STEP = (
    empty()
    | patch(
        "system/controlDict",
        {
            "deltaT": START_DELTA_T,
            "writeInterval": 100,
            "adjustTimeStep": True,
            "maxCo": 0.1,
            "maxDeltaT": 0.01,
        },
    )
    | patch("system/controlDict.yaml", deltaT=START_DELTA_T, writeInterval=100)
)
#: A fraction of the largest net heat of a step (see the module docstring).
BALANCE_TOL = 3e-10


@pytest.fixture(scope="module")
def steps(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    """The plate's record of every step of one run."""
    case = meshed(CASE | VARIABLE_STEP, tmp_path_factory.mktemp("variableStep") / "case")
    return list(run(case, run_cht)["solid_steps"])


def test_heated_plate_variable_step_changes_the_plate_s_step(steps: list[dict[str, Any]]) -> None:
    deltas = [step["deltaT"] for step in steps]

    assert max(deltas) < START_DELTA_T
    assert len(set(deltas)) == len(deltas)


def test_heated_plate_variable_step_balances_the_plate_s_heat_every_step(
    steps: list[dict[str, Any]],
) -> None:
    change = np.array([step["energy"] - step["start_energy"] for step in steps])
    heat_in = np.array(
        [step["deltaT"] * (step["heat_in_top"] + step["heat_in_bottom"]) for step in steps]
    )

    assert_close(
        change, heat_in, BALANCE_TOL, "heatedPlateVariableStep: the plate's heat balance per step"
    )
