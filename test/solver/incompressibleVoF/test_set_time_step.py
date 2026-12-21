# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for ``set_time_step`` — interFoam's ``setInitialDeltaT.H`` +``setDeltaT.H``
dual Courant/alpha-Courant adaptive time step, transcribed in ``incompressibleVoF.py``.

All scenarios share the one
``row4`` mesh already used by ``test_alpha_courant.py`` (four cells, each volume
exactly 0.25, x-face area exactly 1) and are evaluated in a single pass.

Each scenario seeds a **uniform** ``U = (u_x, 0, 0)`` and a **uniform**
``alpha.water = 0.5`` (squarely inside the ``0.01 <= alpha <= 0.99`` interface
band for every cell). With a uniform field every cell has the same
``sumPhi = 2*|u_x|`` (two x-faces, boundary duplicated by the ``zeroGradient``
U condition), so the flow Courant number and the interface Courant number
collapse to the *same* exact number:

    CoNum = alphaCoNum = 0.5 * (2*|u_x| / 0.25) * dt0 = 4*|u_x|*dt0

(confirmed against the real ``computeCFLNumber``/``compute_alpha_courant_number``
on this mesh: e.g. ``u_x=1, dt0=0.25`` gives exactly ``1.0`` for both). That
collapses ``setDeltaT.H``'s dual limiter to one hand-computable number per
scenario, so ``maxCo``/``maxAlphaCo``/``maxDeltaT`` can be driven independently
through real ``system/controlDict`` variants (via pybFoam's own
``dictionary.read``/``set``/``write``) while every expected ``deltaT`` below is
a pre-written literal derived by hand from ``setDeltaT.H``:

    maxDeltaTFact = min(maxCo/(CoNum+1e-15), maxAlphaCo/(alphaCoNum+1e-15))
    deltaTFact    = min(min(maxDeltaTFact, 1 + 0.1*maxDeltaTFact), 1.2)
    newDeltaT     = min(deltaTFact * dt0, maxDeltaT)
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run
from numpy.testing import assert_allclose
from pybFoam import fvc, volScalarField, volVectorField

from neofoam.framework.context import Context
from neofoam.solver.incompressibleVoF.incompressibleVoF import set_time_step
from neofoam.tooling.casebuild import CaseDir, block_mesh

from .conftest import ALPHA_COURANT_COMMON, ROW4

# Every scenario shares the row4 mesh, a uniform U=(u_x,0,0) and a uniform
# alpha=0.5 (all four cells inside the interface band) -> CoNum = alphaCoNum
# = 4*|u_x|*dt0 exactly. "control_dict" carries only the keys that must be
# *present*; an omitted key exercises the "absent from controlDict" default.
_ROW4: dict[str, Any] = {"u_x": 1.0, "alpha": 0.5, "dt0": 0.25}

SCENARIOS: dict[str, dict[str, Any]] = {
    # 1. adjustTimeStep no / absent -> early return, dt unchanged, setDeltaT
    # never called. maxCo/maxAlphaCo/maxDeltaT are irrelevant (short-circuit).
    "adjust_no": {
        **_ROW4,
        "control_dict": {
            "adjustTimeStep": False,
            "maxCo": 0.1,
            "maxAlphaCo": 0.1,
            "maxDeltaT": 0.1,
        },
    },
    "adjust_absent": {
        **_ROW4,
        "control_dict": {},  # no adjustTimeStep key at all
    },
    # 2a. Flow Courant is the limiter: maxCo tight, maxAlphaCo loose.
    # CoNum = alphaCoNum = 4*1.0*0.25 = 1.0.
    # maxDeltaTFact = min(0.1/1.0, 10.0/1.0) = 0.1 (flow branch binds).
    # deltaTFact = min(min(0.1, 1+0.1*0.1=1.01), 1.2) = 0.1.
    # newDeltaT = min(0.1*0.25, 1.0) = 0.025.
    "flow_limits": {
        **_ROW4,
        "control_dict": {
            "adjustTimeStep": True,
            "maxCo": 0.1,
            "maxAlphaCo": 10.0,
            "maxDeltaT": 1.0,
        },
    },
    # 2b. Interface (alpha) Courant is the limiter: maxAlphaCo tight, maxCo loose.
    # CoNum = alphaCoNum = 1.0.
    # maxDeltaTFact = min(10.0/1.0, 0.2/1.0) = 0.2 (alpha branch binds).
    # deltaTFact = min(min(0.2, 1+0.1*0.2=1.02), 1.2) = 0.2.
    # newDeltaT = min(0.2*0.25, 1.0) = 0.05.
    "alpha_limits": {
        **_ROW4,
        "control_dict": {
            "adjustTimeStep": True,
            "maxCo": 10.0,
            "maxAlphaCo": 0.2,
            "maxDeltaT": 1.0,
        },
    },
    # 3. Ramp cap: a tiny Courant number makes maxDeltaTFact huge, but the
    # ramp caps the per-step growth at 1.2x regardless.
    # CoNum = alphaCoNum = 4*1.0*1e-6 = 4e-6.
    # maxDeltaTFact = min(1.0/4e-6, 1.0/4e-6) ~ 250000 (the 1e-15 epsilon is
    # negligible: 1e-15/4e-6 ~ 2.5e-10).
    # deltaTFact = min(min(250000, 1+0.1*250000=25001), 1.2) = 1.2.
    # newDeltaT = min(1.2*1e-6, 1.0) = 1.2e-6.
    "ramp_cap": {
        **_ROW4,
        "dt0": 1e-6,
        "control_dict": {
            "adjustTimeStep": True,
            "maxCo": 1.0,
            "maxAlphaCo": 1.0,
            "maxDeltaT": 1.0,
        },
    },
    # 4. maxDeltaT clamp: the Courant limit alone would allow dt0*1.2, but
    # maxDeltaT caps it lower.
    # CoNum = alphaCoNum = 4*0.01*1.0 = 0.04.
    # maxDeltaTFact = min(20.0/0.04, 20.0/0.04) = 500.
    # deltaTFact = min(min(500, 1+0.1*500=51), 1.2) = 1.2 (ramp-capped, not
    # Courant-limited -> without the clamp this would give 1.2*1.0 = 1.2).
    # newDeltaT = min(1.2*1.0, 0.05) = 0.05 (the maxDeltaT clamp binds).
    "max_delta_t_clamp": {
        **_ROW4,
        "u_x": 0.01,
        "dt0": 1.0,
        "control_dict": {
            "adjustTimeStep": True,
            "maxCo": 20.0,
            "maxAlphaCo": 20.0,
            "maxDeltaT": 0.05,
        },
    },
    # 5a. maxCo/maxAlphaCo absent -> interFoam default 1.0 for both. Chosen so
    # neither the ramp cap nor maxDeltaT clamp engages, isolating the default:
    # CoNum = alphaCoNum = 4*2.0*0.25 = 2.0.
    # maxDeltaTFact = min(1.0/2.0, 1.0/2.0) = 0.5 (uses the 1.0 default).
    # deltaTFact = min(min(0.5, 1+0.1*0.5=1.05), 1.2) = 0.5.
    # newDeltaT = min(0.5*0.25, 1.0) = 0.125.
    "defaults_co": {
        **_ROW4,
        "u_x": 2.0,
        "control_dict": {"adjustTimeStep": True, "maxDeltaT": 1.0},
    },
    # 5b. maxCo/maxAlphaCo/maxDeltaT all absent -> defaults 1.0/1.0/1.0. Chosen
    # so the ramp cap engages (Courant not limiting) and the maxDeltaT default
    # is what actually clamps the result (distinguishing 1.0 from "no clamp"):
    # CoNum = alphaCoNum = 4*0.01*1.0 = 0.04.
    # maxDeltaTFact = min(1.0/0.04, 1.0/0.04) = 25 (uses the 1.0 default).
    # deltaTFact = min(min(25, 1+0.1*25=3.5), 1.2) = 1.2.
    # newDeltaT = min(1.2*1.0, 1.0) = 1.0 (the 1.0 maxDeltaT default clamps it;
    # without the clamp this would be 1.2).
    "default_max_delta_t": {
        **_ROW4,
        "u_x": 0.01,
        "dt0": 1.0,
        "control_dict": {"adjustTimeStep": True},
    },
    # 5c. Same inputs as 2a with only ``maxCo`` loosened, evaluated *after* it in
    # the same worker process (the worker rewrites system/controlDict between
    # scenarios and never re-initialises): pins that the dictionary is re-read on
    # every call rather than frozen at init — OpenFOAM's runTimeModifiable
    # handling of the adaptive-stepping keys.
    # CoNum = alphaCoNum = 4*1.0*0.25 = 1.0.
    # setInitialDeltaT: min(0.2*0.25/1.0, min(0.25, 1.0)) = 0.05, so the damped
    # pass then sees CoNum = 0.2 and grows nothing: newDeltaT = 0.05
    # (2a's 0.025 is what a cached maxCo=0.1 would still produce).
    "flow_limits_reread": {
        **_ROW4,
        "control_dict": {
            "adjustTimeStep": True,
            "maxCo": 0.2,
            "maxAlphaCo": 10.0,
            "maxDeltaT": 1.0,
        },
    },
    # 6. Mid-run step ("advance": the worker increments the Foam::Time first, so
    # timeIndex() != 0). Same controlDict as 2a, so the deltaT is the same 0.025 —
    # what differs is that setInitialDeltaT.H is gated off and setDeltaT is called
    # once instead of twice. MUST stay last: the increment is not undone.
    "flow_limits_mid_run": {
        **_ROW4,
        "advance": True,
        "control_dict": {
            "adjustTimeStep": True,
            "maxCo": 0.1,
            "maxAlphaCo": 10.0,
            "maxDeltaT": 1.0,
        },
    },
}


@dataclass(frozen=True)
class TimeStepResult:
    final_dt: float
    set_delta_t_calls: list[float]


class _SpyRuntime:
    """Stands in for the ``runtime`` argument: counts ``setDeltaT`` calls while
    forwarding everything to the real ``Foam::Time``."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self.set_delta_t_calls: list[float] = []

    def deltaTValue(self) -> float:
        return float(self._real.deltaTValue())

    def timeIndex(self) -> int:
        return int(self._real.timeIndex())

    def setDeltaT(self, value: float) -> None:
        self.set_delta_t_calls.append(float(value))
        self._real.setDeltaT(value)


def evaluate_time_steps(*, scenarios: dict[str, dict[str, Any]]) -> dict[str, TimeStepResult]:
    """Evaluate every scenario on the row4 mesh; keep the frame alive."""
    case_dir = Path.cwd()
    arg_list = pyf.argList(["setTimeStep"])
    runtime = pyf.Time(arg_list)
    mesh = pyf.fvMesh(runtime)

    u = volVectorField.read_field(mesh, "U")
    phi = pyf.createPhi(u)
    alpha1 = volScalarField.read_field(mesh, "alpha.water")

    template = pyf.dictionary.read(str(case_dir / "controlDict.template"))
    control_dict_path = case_dir / "system" / "controlDict"
    ctx = Context(fields={}, models={})

    results: dict[str, TimeStepResult] = {}
    for name, spec in scenarios.items():
        u_view = np.asarray(u.internalField())
        u_view[:] = [spec["u_x"], 0.0, 0.0]
        u.correctBoundaryConditions()
        phi.assign(fvc.flux(u))

        alpha_view = np.asarray(alpha1.internalField())
        alpha_view[:] = spec["alpha"]
        alpha1.correctBoundaryConditions()

        # Fresh copy of the pristine template every scenario: only the keys
        # named in spec["control_dict"] are set, so an omitted key reproduces
        # the "absent from controlDict" case exactly.
        control_dict = pyf.dictionary(template)
        for key, value in spec["control_dict"].items():
            control_dict.set(key, value)
        control_dict.write(str(control_dict_path))

        # "advance": one increment first, so timeIndex() != 0 and the scenario
        # exercises a mid-run step (setInitialDeltaT.H gated off) rather than the
        # first one. Such scenarios must come last in the request.
        if spec.get("advance"):
            runtime.increment()

        runtime.setDeltaT(spec["dt0"])
        spy = _SpyRuntime(runtime)
        set_time_step(ctx, phi, alpha1, spy)

        results[name] = TimeStepResult(float(runtime.deltaTValue()), spy.set_delta_t_calls)
    return results


def _stage(dest: Path) -> Path:
    """Compose the row4 case and mesh it."""
    (ALPHA_COURANT_COMMON | block_mesh(ROW4)).build_at(dest)
    # Pristine copy of the base controlDict: the worker rewrites
    # system/controlDict from this template every scenario, so no scenario's
    # keys leak into the next one.
    shutil.copy(dest / "system" / "controlDict", dest / "controlDict.template")
    return dest


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TimeStepResult]:
    """Run every scenario in SCENARIOS on the row4 mesh, in one process."""
    case = _stage(tmp_path_factory.mktemp("row4") / "case")
    return run(CaseDir(case), evaluate_time_steps, scenarios=SCENARIOS)


# --- 1. adjustTimeStep no / absent: early return -----------------------------


@pytest.mark.parametrize(
    "scenario_name, err_msg",
    [
        pytest.param("adjust_no", "adjustTimeStep=no must leave deltaT untouched", id="no"),
        pytest.param(
            "adjust_absent",
            "adjustTimeStep absent (default False) must leave deltaT untouched",
            id="absent",
        ),
    ],
)
def test_adjust_time_step_off_leaves_delta_t_unchanged(
    results: dict[str, TimeStepResult], scenario_name: str, err_msg: str
) -> None:
    scenario = results[scenario_name]
    assert_allclose(scenario.final_dt, 0.25, rtol=1e-12, err_msg=err_msg)
    assert scenario.set_delta_t_calls == [], "setDeltaT must never be called"


# --- 2-5. the limiter: each branch binds in turn -----------------------------


@pytest.mark.parametrize(
    "scenario_name, expected_dt, rtol, err_msg",
    [
        # maxCo=0.1 (tight) vs maxAlphaCo=10.0 (loose): the flow-CFL ratio is the
        # smaller of the two, so it alone sets deltaTFact.
        pytest.param(
            "flow_limits",
            0.025,
            1e-9,
            "flow Courant number must be the binding constraint",
            id="flow_courant",
        ),
        # maxAlphaCo=0.2 (tight) vs maxCo=10.0 (loose): the interface-CFL ratio
        # is the smaller of the two, so it alone sets deltaTFact.
        pytest.param(
            "alpha_limits",
            0.05,
            1e-9,
            "interface (alpha) Courant number must be the binding constraint",
            id="alpha_courant",
        ),
        # dt0 = 1e-6; a vanishingly small Courant number would otherwise let
        # maxDeltaTFact run into the tens of thousands, but the ramp still caps
        # growth at exactly 1.2x the previous dt: 1.2 * 1e-6 = 1.2e-6.
        pytest.param(
            "ramp_cap",
            1.2e-6,
            1e-6,
            "a vanishingly small Courant number must still cap growth at 1.2x",
            id="ramp_cap",
        ),
        # Without the maxDeltaT=0.05 clamp, the ramp-capped factor (1.2) would
        # give 1.2*1.0 = 1.2 -> the clamp is what pins it at 0.05.
        pytest.param(
            "max_delta_t_clamp",
            0.05,
            1e-9,
            "maxDeltaT must clamp deltaT even though the Courant limit allows more",
            id="max_delta_t_clamp",
        ),
        pytest.param(
            "defaults_co",
            0.125,
            1e-9,
            "maxCo/maxAlphaCo must default to 1.0 when absent from controlDict",
            id="default_max_co",
        ),
        pytest.param(
            "default_max_delta_t",
            1.0,
            1e-9,
            "maxDeltaT must default to 1.0 when absent from controlDict",
            id="default_max_delta_t",
        ),
    ],
)
def test_the_adaptive_step_reaches_the_hand_derived_delta_t(
    results: dict[str, TimeStepResult],
    scenario_name: str,
    expected_dt: float,
    rtol: float,
    err_msg: str,
) -> None:
    assert_allclose(results[scenario_name].final_dt, expected_dt, rtol=rtol, err_msg=err_msg)


# --- 5d. the controlDict is re-read per call (runTimeModifiable) --------------


def test_the_control_dict_is_re_read_on_every_step(results: dict[str, TimeStepResult]) -> None:
    # Both scenarios run in ONE process, on the same fields and the same dt0;
    # only system/fvSolution's sibling file changed on disk in between. Reading
    # the four adaptive keys once (at init, into the runtime config) would answer
    # 0.025 twice — the second value is what proves the per-call read.
    assert_allclose(
        results["flow_limits"].final_dt,
        0.025,
        rtol=1e-9,
        err_msg="maxCo 0.1 must bind on the first evaluation",
    )
    assert_allclose(
        results["flow_limits_reread"].final_dt,
        0.05,
        rtol=1e-9,
        err_msg="the rewritten maxCo 0.2 must bind on the next evaluation",
    )


# --- 6. setInitialDeltaT.H runs once, on the first step only ------------------


def test_first_step_runs_the_initial_pass_before_the_damped_one(
    results: dict[str, TimeStepResult],
) -> None:
    # interFoam runs setInitialDeltaT.H (with its own CourantNo.H) before the loop,
    # so the first pass calls setDeltaT twice. The two values coincide on this case
    # because setDeltaT.H's reduction is immediate too; what the extra call buys is
    # the Time::adjustDeltaT it triggers, which an adjustableRunTime case then grows
    # from (this mesh's controlDict is writeControl runTime, so nothing snaps here).
    calls = results["flow_limits"].set_delta_t_calls
    assert len(calls) == 2, "setInitialDeltaT.H must precede setDeltaT.H on step 1"
    assert_allclose(
        calls[0],
        0.025,  # min(maxCo*dt0/CoNum, min(dt0, maxDeltaT)) = min(0.025, 0.25)
        rtol=1e-9,
        err_msg="the initial pass must apply the CFL limit undamped",
    )


def test_mid_run_step_skips_the_initial_pass(results: dict[str, TimeStepResult]) -> None:
    scenario = results["flow_limits_mid_run"]
    assert scenario.set_delta_t_calls == pytest.approx([0.025]), (
        "setInitialDeltaT.H is gated on timeIndex() == 0 and must not run again"
    )
    assert_allclose(
        scenario.final_dt,
        0.025,
        rtol=1e-9,
        err_msg="the mid-run step must reach the same deltaT as the first one",
    )
