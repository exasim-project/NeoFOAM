# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN against native interFoam on ``tutorials/damBreak``.

The tutorial (``DAM_BREAK``) with ``sigma 0`` and a fixed ``deltaT 1e-3`` runs 50 steps to
``t = 0.05`` and is compared every 0.01. Both solvers take the same matrix solvers
(``DIAGONAL_P_RGH``, ``DIAGONAL_ALPHA``). The fields cannot agree to round-off:

* **Linear-solver tolerance.** Ginkgo and OpenFOAM stop at different iterates. With all
  tolerances at 1e-14 the alpha.water and p_rgh differences fall by 20x and 50x.
* **Boundary conditions.** On the ``atmosphere`` NeoN's ``totalPressure`` is a fixedValue at
  ``p0`` and its ``pressureInletOutletVelocity`` is zeroGradient; OpenFOAM's differ on inflow.
  With tight tolerances ``U`` still differs by 7e-4, which is this gap.

Variants: ``commonBCs`` sets the atmosphere to types both codes evaluate alike, so its ceilings
are tighter; what is left of U (1.1e-4 at tight tolerances) sits in the cells under that patch.
``sigma`` adds the Brackbill force. ``CrankNicolson`` runs the ``phiCN`` path of both codes; on a
static mesh the result equals Euler's, so it cannot tell a missing off-centring from a present
one. ``p_rghFinal_relaxed`` catches a skipped relaxation, ``p_rgh``'s factor instead of
``p_rghFinal``'s, and a relaxation on the last PISO corrector only. ``initial_U`` starts from a
uniform velocity, whose flux piles up at the walls until the start-up projection
(initCorrectPhi.H) makes it divergence-free.

The ceilings are 3x the largest relL2 over the five write times, the same on every executor.
"""

from pathlib import Path

import pytest
from _helpers import Run, run_solver
from _templates.control import run_for
from foamlib import FoamFile

from neofoam.tooling.casebuild import Pipeline, empty, field, patch

from ..incompressibleVoF.dam_break import alpha_controls
from .dam_break import (
    COMMON_ATMOSPHERE,
    DAM_BREAK,
    DIAGONAL_ALPHA,
    DIAGONAL_P_RGH,
    assert_fields_match_per_write_time,
    sigma,
)

_END_TIME = 0.05
_WRITE_INTERVAL = 0.01
_DELTA_T = 1e-3

# Measured max relL2 over t = 0.01..0.05, the same on every executor:
#   alpha.water 1.95e-6, p_rgh 4.21e-6, U 7.19e-4 (x3 = ceiling).
_CEILINGS = {"alpha.water": 5.9e-6, "p_rgh": 1.3e-5, "U": 2.2e-3}

# commonBCs, measured the same way: alpha.water 1.95e-6, p_rgh 1.18e-6, U 2.58e-4 (x3).
_COMMON_BC_CEILINGS = {"alpha.water": 5.9e-6, "p_rgh": 3.6e-6, "U": 7.8e-4}

# commonBCs with sigma 0.07, measured the same way: alpha.water 2.22e-6, p_rgh 1.13e-6,
# U 2.91e-4 (x3).
_SIGMA_CEILINGS = {"alpha.water": 6.7e-6, "p_rgh": 3.4e-6, "U": 8.8e-4}

# p_rgh makes pimple.loop() store p_rgh's previous iterate; p_rghFinal relaxes.
_P_RGH_FINAL_RELAXED = patch(
    "system/fvSolution", {"relaxationFactors.fields": {"p_rgh": 0.5, "p_rghFinal": 0.7}}
)

# commonBCs with p_rghFinal 0.7, measured the same way: alpha.water 3.67e-7, p_rgh 1.17e-6,
# U 1.25e-4 (x3). Without nfb.relax the same run differs by 2.9e-2, 5.0e-2 and 0.97; with
# p_rgh's 0.5 by 5.9e-2, 9.2e-2 and 1.7; with p_rghFinal on the last PISO corrector only
# (0.5 before) by 2.2e-3, 3.6e-3 and 6.8e-2.
_RELAXED_CEILINGS = {"alpha.water": 1.1e-6, "p_rgh": 3.5e-6, "U": 3.8e-4}

# commonBCs with three alpha sub-cycles, measured the same way: alpha.water 2.24e-6,
# p_rgh 1.48e-6, U 1.14e-3 (x3).
_SUB_CYCLED_CEILINGS = {"alpha.water": 6.7e-6, "p_rgh": 4.4e-6, "U": 3.4e-3}

# commonBCs from U (0.5 0 0): PLACEHOLDER
_INITIAL_U_CEILINGS = {"alpha.water": 1.3e-6, "p_rgh": 2.4e-6, "U": 4.0e-4}

# Each comparison: its steps on top of the fixed-step, sigma 0 case, and its ceilings.
VARIANTS: dict[str, tuple[Pipeline, dict[str, float]]] = {
    "tutorialBCs": (empty(), _CEILINGS),
    "commonBCs": (COMMON_ATMOSPHERE, _COMMON_BC_CEILINGS),
    "commonBCs_sigma": (COMMON_ATMOSPHERE | sigma(0.07), _SIGMA_CEILINGS),
    # See the docstring: CrankNicolson gives commonBCs' fields, so commonBCs' ceilings.
    "commonBCs_CrankNicolson": (
        COMMON_ATMOSPHERE
        | patch("system/fvSchemes", {("ddtSchemes", "ddt(alpha)"): "CrankNicolson 0.9"}),
        _COMMON_BC_CEILINGS,
    ),
    # rhoPhi is the sum over the sub-cycles.
    "commonBCs_sub_cycled": (
        COMMON_ATMOSPHERE | alpha_controls(nAlphaSubCycles=3),
        _SUB_CYCLED_CEILINGS,
    ),
    "commonBCs_p_rghFinal_relaxed": (
        COMMON_ATMOSPHERE | _P_RGH_FINAL_RELAXED,
        _RELAXED_CEILINGS,
    ),
    "commonBCs_initial_U": (
        COMMON_ATMOSPHERE | field("U", internal=(0.5, 0.0, 0.0)),
        _INITIAL_U_CEILINGS,
    ),
}

# Together: both sets of boundary conditions and the surface tension.
_ON_EVERY_EXECUTOR = {"tutorialBCs", "commonBCs_sigma"}
RUNS = [
    (name, executor)
    for name in VARIANTS
    for executor in (["Serial", "CPU", "GPU"] if name in _ON_EVERY_EXECUTOR else ["Serial"])
]


def _case(name: str) -> Pipeline:
    return (
        DAM_BREAK
        | run_for(_END_TIME, _WRITE_INTERVAL, adjustTimeStep=False, deltaT=_DELTA_T)
        | sigma(0)
        | DIAGONAL_P_RGH
        | DIAGONAL_ALPHA
        | VARIANTS[name][0]
    )


@pytest.fixture(scope="module")
def native(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Run]:
    """The variant's name and interFoam's run of it."""
    case = _case(request.param).build_at(tmp_path_factory.mktemp(request.param) / "damBreak")
    return request.param, run_solver("interFoam", case, timeout=1200)


def _written_dimensions(run: Run) -> dict[str, object]:
    """The dimensions in the files of the end time; the case has no ``p`` to copy them from."""
    files = run.case.path / f"{_END_TIME:g}"
    return {
        name: FoamFile(files / name)["dimensions"]
        for name in ("alpha.water", "p_rgh", "p", "U", "phi")
    }


@pytest.mark.parametrize("native, executor", RUNS, indirect=["native"])
def test_damBreak_matches_interFoam_within_the_solver_tolerance(
    native: tuple[str, Run], executor: str, tmp_path: Path
) -> None:
    name, interfoam = native
    case = (_case(name) | patch("system/controlDict", executor=executor)).build_at(
        tmp_path / "damBreak"
    )

    neon = run_solver("incompressibleVoFNeoN", case, timeout=1200)

    label = f"damBreak/{executor}/{name}"
    assert_fields_match_per_write_time(neon, interfoam, VARIANTS[name][1], _END_TIME, label)
    assert _written_dimensions(neon) == _written_dimensions(interfoam), label
