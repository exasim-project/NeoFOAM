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

from neofoam.tooling.casebuild import Pipeline, empty, patch

from ..incompressibleFluid.comparison_helpers import relative_l2_error
from .vof_neon_cases import TANK_CEILINGS, TANKS, TILTED_G

_P_REF_VALUE = 1e5
# The cell pRefPoint lies in, in both tanks: column 20, row 22 of the 40 x 24 block.
_REF_CELL = 22 * 40 + 20
# One unit in the 12th significant digit p = 1e5 is written with.
_P_REF_ATOL = 1e-7
_GRAVITY: dict[str, Pipeline] = {"frame": empty(), "tiltedG": TILTED_G}


@pytest.fixture(scope="module", params=list(TANKS))
def native(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Run]:
    """The tank's name and interFoam's run of it."""
    case = (TANKS[request.param] | TILTED_G).build_at(tmp_path_factory.mktemp("tank") / "native")
    return request.param, run_solver("interFoam", case, timeout=1200)


@pytest.mark.parametrize(
    ("gravity", "executor"),
    [("frame", "Serial"), ("frame", "CPU"), ("frame", "GPU"), ("tiltedG", "Serial")],
)
def test_closed_braking_tank_matches_interFoam(
    gravity: str, executor: str, native: tuple[str, Run], tmp_path: Path
) -> None:
    tank, interfoam = native
    case = (
        TANKS[tank] | _GRAVITY[gravity] | patch("system/controlDict", executor=executor)
    ).build_at(tmp_path / "tank")

    neon = run_solver("incompressibleVoFNeoN", case, timeout=1200)

    assert neon.time == interfoam.time == 0.2
    label, ceilings = f"{tank}/{gravity}/{executor}", TANK_CEILINGS[tank]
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
