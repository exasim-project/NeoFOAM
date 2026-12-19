# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN with interFoam's adaptive time step against native interFoam, per executor.

``test_damBreak_comparison``'s ``commonBCs`` with the tutorial's ``adjustTimeStep yes``,
``maxCo 1``, ``maxAlphaCo 1``, ``maxDeltaT 1`` runs to ``t = 0.1`` (26 steps) with a write every
0.025: growth cap and write-time snapping set the step up to ``t = 0.06``, the Courant limit
after that. A write every 0.01 would hold deltaT at 1/300 and the Courant limit would never act.
``writePrecision 17`` makes interFoam log to the last bit.

The deltaT sequences are equal bit for bit although the Courant numbers differ by the solver
tolerance from the third step on: ``adjustableRunTime`` snaps each step to the time left to the
next write divided by a whole number of steps, so nearly equal Courant numbers pick the same
double. The fields are compared as in ``test_damBreak_comparison``, ceilings 3x the measured.
"""

import re

import numpy as np
import pytest
from _helpers import Run, run_solver
from _templates.control import run_for

from neofoam.tooling.casebuild import patch

from .dam_break import (
    COMMON_ATMOSPHERE,
    DAM_BREAK,
    DIAGONAL_P_RGH,
    above_ceilings,
    rel_l2_per_write_time,
    sigma,
)

_END_TIME = 0.1
_WRITE_INTERVAL = 0.025

# Measured max relL2 over t = 0.025..0.1: alpha.water 2.2e-6, p_rgh 6.5e-6, U 1.1e-3 (x3).
_CEILINGS = {"alpha.water": 6.5e-6, "p_rgh": 2e-5, "U": 3.3e-3}

# Measured: CoNum 1.3e-3, alphaCoNum 1.2e-4 at most (relative, over the 26 steps).
_COURANT_RTOL = 5e-3
# The first CoNum values agree to 1e-14, the round-off of the step-1 fields (x10).
_ROUND_OFF_RTOL = 1e-13
# The initial CoNum (0), the first step's (0) and the second's: round-off apart.
_ROUND_OFF_STEPS = 3

_DELTA_T = re.compile(r"^deltaT = (\S+)$", re.M)
_COURANT = re.compile(r"^Courant Number (?:mean: \S+ )?max: (\S+)$", re.M)
_INTERFACE_COURANT = re.compile(r"^Interface Courant Number (?:mean: \S+ )?max: (\S+)$", re.M)


def _logged(pattern: re.Pattern[str], run: Run) -> np.ndarray:
    return np.array([float(value) for value in pattern.findall(run.stdout)])


_CASE = (
    DAM_BREAK
    | run_for(_END_TIME, _WRITE_INTERVAL, writePrecision=17)
    | COMMON_ATMOSPHERE
    | sigma(0)
    | DIAGONAL_P_RGH
)


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> Run:
    case = _CASE.build_at(tmp_path_factory.mktemp("adaptive") / "native")
    return run_solver("interFoam", case, timeout=1200)


@pytest.fixture(scope="module", params=["Serial", "CPU", "GPU"])
def neon(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Run]:
    """The executor and its run."""
    case = (_CASE | patch("system/controlDict", executor=request.param)).build_at(
        tmp_path_factory.mktemp("adaptive") / request.param
    )
    return request.param, run_solver("incompressibleVoFNeoN", case, timeout=1200)


def test_adaptive_damBreak_time_steps_match_interFoam(neon: tuple[str, Run], native: Run) -> None:
    executor, run = neon
    label = f"damBreak adaptive/{executor}"
    delta_t = _logged(_DELTA_T, run)

    np.testing.assert_array_equal(
        delta_t, _logged(_DELTA_T, native), err_msg=f"deltaT sequence, {label}"
    )
    assert delta_t.size >= 20, f"only {delta_t.size} time steps logged by {label}"
    np.testing.assert_allclose(
        _logged(_COURANT, run)[:_ROUND_OFF_STEPS],
        _logged(_COURANT, native)[:_ROUND_OFF_STEPS],
        rtol=_ROUND_OFF_RTOL,
        atol=0,
        err_msg=f"CoNum before the solver tolerance enters, {label}",
    )
    for pattern in (_COURANT, _INTERFACE_COURANT):
        np.testing.assert_allclose(
            _logged(pattern, run),
            _logged(pattern, native),
            rtol=_COURANT_RTOL,
            atol=0,
            err_msg=f"{pattern.pattern}, {label}",
        )


def test_adaptive_damBreak_fields_match_interFoam_within_the_solver_tolerance(
    neon: tuple[str, Run], native: Run
) -> None:
    executor, run = neon

    rel_l2 = rel_l2_per_write_time(run, native, list(_CEILINGS), _END_TIME)
    exceeded = above_ceilings(rel_l2, _CEILINGS)
    assert not exceeded, f"damBreak adaptive/{executor}: " + "; ".join(exceeded)
