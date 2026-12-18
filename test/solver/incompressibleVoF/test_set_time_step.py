# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for ``set_time_step``: interFoam's ``setInitialDeltaT.H`` + ``setDeltaT.H``.

All scenarios run in one ``_set_time_step_worker.py`` process on the ``row4`` mesh of
``test_alpha_courant.py`` (four cells of volume 0.25, x-face area 1), each with its own
``system/controlDict``.

A uniform ``U = (u_x, 0, 0)`` and a uniform ``alpha.water = 0.5``, which puts every cell in
the interface band, make the flow and the interface Courant number the same exact number:

    Co = 0.5 * (2*|u_x| / 0.25) * dt0 = 4*|u_x|*dt0

so ``maxCo``, ``maxAlphaCo`` and ``maxDeltaT`` can each be made the limit. The expected
``deltaT`` follows by hand from ``setDeltaT.H`` (its 1e-15 in the divisions is negligible):

    limit  = min(maxCo, maxAlphaCo) / Co
    deltaT = min(min(limit, 1 + 0.1*limit, 1.2) * dt0, maxDeltaT)
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pytest
from _helpers import run_worker
from numpy.testing import assert_allclose

from neofoam.tooling.casebuild import block_mesh

from .conftest import ALPHA_COURANT_COMMON, ROW4

_WORKER = Path(__file__).parent / "_set_time_step_worker.py"


@dataclass(frozen=True)
class _Scenario:
    """One ``set_time_step`` call: the worker's inputs and the expected ``deltaT``."""

    #: Only the keys that are present; an omitted key exercises its default.
    control_dict: dict[str, Any]
    expected_dt: float
    u_x: float = 1.0
    dt0: float = 0.25
    alpha: float = 0.5
    #: Increment the ``Foam::Time`` first, so ``timeIndex() != 0``.
    advance: bool = False
    rtol: float = 1e-9


def _adjust(**keys: float) -> dict[str, Any]:
    """The ``controlDict`` keys of an adaptive run."""
    return {"adjustTimeStep": True, **keys}


#: In execution order: ``flow_courant_reread`` must follow ``flow_courant``, and
#: ``flow_courant_mid_run`` must stay last, because its time increment is not undone.
SCENARIOS = {
    "adjust_no": _Scenario(
        {"adjustTimeStep": False, "maxCo": 0.1, "maxAlphaCo": 0.1, "maxDeltaT": 0.1},
        expected_dt=0.25,
        rtol=1e-12,
    ),
    "adjust_absent": _Scenario({}, expected_dt=0.25, rtol=1e-12),
    # Co = 1, limit = 0.1
    "flow_courant": _Scenario(
        _adjust(maxCo=0.1, maxAlphaCo=10.0, maxDeltaT=1.0), expected_dt=0.025
    ),
    # Co = 1, limit = 0.2
    "alpha_courant": _Scenario(
        _adjust(maxCo=10.0, maxAlphaCo=0.2, maxDeltaT=1.0), expected_dt=0.05
    ),
    # Co = 4e-6, limit = 250000: growth is capped at 1.2
    "ramp_cap": _Scenario(
        _adjust(maxCo=1.0, maxAlphaCo=1.0, maxDeltaT=1.0),
        expected_dt=1.2e-6,
        dt0=1e-6,
        rtol=1e-6,
    ),
    # Co = 0.04, limit = 500: maxDeltaT cuts the capped 1.2
    "max_delta_t_clamp": _Scenario(
        _adjust(maxCo=20.0, maxAlphaCo=20.0, maxDeltaT=0.05), expected_dt=0.05, u_x=0.01, dt0=1.0
    ),
    # Co = 2, limit = 0.5 from the default maxCo of 1
    "default_max_co": _Scenario(
        _adjust(maxAlphaCo=10.0, maxDeltaT=1.0), expected_dt=0.125, u_x=2.0
    ),
    # Co = 0.04, limit = 25: the default maxDeltaT of 1 cuts the capped 1.2
    "default_max_delta_t": _Scenario(_adjust(maxAlphaCo=10.0), expected_dt=1.0, u_x=0.01, dt0=1.0),
    # flow_courant with a rewritten maxCo, in the same process: a controlDict read once at
    # init would give 0.025 again. The initial pass reaches 0.05, where Co = 0.2, limit = 1.
    "flow_courant_reread": _Scenario(
        _adjust(maxCo=0.2, maxAlphaCo=10.0, maxDeltaT=1.0), expected_dt=0.05
    ),
    "flow_courant_mid_run": _Scenario(
        _adjust(maxCo=0.1, maxAlphaCo=10.0, maxDeltaT=1.0), expected_dt=0.025, advance=True
    ),
}


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run every scenario on the row4 mesh, in one worker process."""
    case = tmp_path_factory.mktemp("row4") / "case"
    (ALPHA_COURANT_COMMON | block_mesh(ROW4)).build_at(case)
    # The worker rewrites system/controlDict from this copy for every scenario, so no
    # scenario's keys leak into the next one.
    shutil.copy(case / "system" / "controlDict", case / "controlDict.template")
    request = case / "request.json"
    scenarios = {name: asdict(scenario) for name, scenario in SCENARIOS.items()}
    request.write_text(json.dumps({"scenarios": scenarios}))
    return run_worker(_WORKER, case, str(request))


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_step_reaches_the_hand_derived_delta_t(results: dict[str, Any], name: str) -> None:
    scenario = SCENARIOS[name]
    assert_allclose(
        results[name]["final_dt"], scenario.expected_dt, rtol=scenario.rtol, atol=0, err_msg=name
    )


@pytest.mark.parametrize("name", ["adjust_no", "adjust_absent"])
def test_adjust_time_step_off_never_sets_delta_t(results: dict[str, Any], name: str) -> None:
    assert results[name]["set_delta_t_calls"] == []


def test_first_step_runs_the_initial_pass_before_the_damped_one(results: dict[str, Any]) -> None:
    # Both passes give 0.025 here. The extra call matters for an adjustableRunTime case,
    # which grows from the write-time-adjusted step it leaves.
    calls = results["flow_courant"]["set_delta_t_calls"]
    assert len(calls) == 2, "setInitialDeltaT.H must precede setDeltaT.H on step 1"
    assert_allclose(
        calls[0],
        0.025,  # min(maxCo*dt0/Co, min(dt0, maxDeltaT))
        rtol=1e-9,
        atol=0,
        err_msg="the initial pass must apply the CFL limit undamped",
    )


def test_mid_run_step_skips_the_initial_pass(results: dict[str, Any]) -> None:
    assert results["flow_courant_mid_run"]["set_delta_t_calls"] == pytest.approx([0.025]), (
        "setInitialDeltaT.H is gated on timeIndex() == 0 and must not run again"
    )
