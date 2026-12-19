# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN in a closed, braking tank against native interFoam.

No patch of ``CLOSED_TANK`` fixes p_rgh, so both solvers take the reference of
``pRefPoint``/``pRefValue``. interFoam runs the braking as ``g = (3 0 -9.81)``, g - a, in
``constant/g``. incompressibleVoFNeoN runs it both ways: ``frame`` reads
``constant/frameAcceleration`` (a frame that is not moved on in time keeps the start's a = 0, and
U is off by 100 %); ``tiltedG`` takes interFoam's inputs and only proves that the two agree, so
it runs Serial. 200 steps of 1 ms reach ``t = 0.2``.

``skewed`` is the tank as a parallelogram (top shifted 0.2 m, 18.4 deg non-orthogonal, one
non-orthogonal corrector): there div(phi) = 0 needs the stored non-orthogonal flux correction of
the pressure equation added back to phi.

The ceilings are 3x the measured relL2, the same on every executor and for both gravity inputs;
the linear solvers stop at different iterates (Ginkgo vs OpenFOAM).
"""

from pathlib import Path

import numpy as np
import pytest
from _helpers import Run, run_solver

from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, empty, patch

from ..incompressibleFluid.comparison_helpers import relative_l2_error
from .vof_neon_cases import CLOSED_TANK, TANK_AT_REST

_P_REF_VALUE = 1e5
# The cell pRefPoint lies in, in both tanks: column 20, row 22 of the 40 x 24 block.
_REF_CELL = 22 * 40 + 20
# One unit in the 12th significant digit p = 1e5 is written with.
_P_REF_ATOL = 1e-7

_SKEWED = (
    empty()
    | patch(
        "system/blockMeshDict",
        vertices="((0 0 0) (1 0 0) (1 0.025 0) (0 0.025 0)"
        " (0.2 0 0.6) (1.2 0 0.6) (1.2 0.025 0.6) (0.2 0.025 0.6))",
    )
    | patch(
        "system/fvSolution",
        {"PIMPLE.nNonOrthogonalCorrectors": 1, "PIMPLE.pRefPoint": "(0.7 0.0125 0.5625)"},
    )
)

# Each tank: its steps on top of CLOSED_TANK and the relL2 ceilings at the end time.
# Measured: alpha.water 2.7e-6, p_rgh 2.9e-8, p 1.8e-8, U 1.2e-3 (box) and
# 1.4e-5, 1.2e-7, 9.8e-8, 7.5e-4 (skewed).
TANKS: dict[str, tuple[Pipeline, dict[str, float]]] = {
    "box": (empty(), {"alpha.water": 8.1e-6, "p_rgh": 8.7e-8, "p": 5.4e-8, "U": 3.5e-3}),
    "skewed": (_SKEWED, {"alpha.water": 4.1e-5, "p_rgh": 3.5e-7, "p": 3.0e-7, "U": 2.2e-3}),
}


def _without_frame_acceleration(case: CaseDir) -> None:
    (case.path / "constant" / "frameAcceleration").unlink()


_GRAVITY: dict[str, Pipeline] = {
    "frame": empty(),
    "tiltedG": empty() | patch("constant/g", value="(3 0 -9.81)") | _without_frame_acceleration,
}


def _case(tank: str, gravity: str) -> Pipeline:
    return CLOSED_TANK | TANKS[tank][0] | _GRAVITY[gravity] | block_mesh() | TANK_AT_REST


@pytest.fixture(scope="module", params=list(TANKS))
def native(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Run]:
    """The tank's name and interFoam's run of it."""
    case = _case(request.param, "tiltedG").build_at(tmp_path_factory.mktemp("tank") / "native")
    return request.param, run_solver("interFoam", case, timeout=1200)


@pytest.mark.parametrize(
    ("gravity", "executor"),
    [("frame", "Serial"), ("frame", "CPU"), ("frame", "GPU"), ("tiltedG", "Serial")],
)
def test_closed_braking_tank_matches_interFoam(
    gravity: str, executor: str, native: tuple[str, Run], tmp_path: Path
) -> None:
    tank, interfoam = native
    case = (_case(tank, gravity) | patch("system/controlDict", executor=executor)).build_at(
        tmp_path / "tank"
    )

    neon = run_solver("incompressibleVoFNeoN", case, timeout=1200)

    assert neon.time == interfoam.time == 0.2
    label, ceilings = f"{tank}/{gravity}/{executor}", TANKS[tank][1]
    np.testing.assert_allclose(
        neon.p[_REF_CELL], _P_REF_VALUE, rtol=0, atol=_P_REF_ATOL, err_msg=f"{label}: p level"
    )
    rel_l2 = {
        name: relative_l2_error(getattr(neon, name), getattr(interfoam, name)) for name in ceilings
    }
    print(label, rel_l2)
    # Written as "not <=" so that a NaN relL2 is reported, not passed.
    exceeded = {name: value for name, value in rel_l2.items() if not value <= ceilings[name]}
    assert not exceeded, f"{label}: relL2 above ceiling {exceeded}"
