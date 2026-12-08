# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field-by-field comparison: incompressibleFluid (PIMPLE) vs native pimpleFoam.

Both solvers run on the bundled ``tutorials/pitzDaily`` case for a short
time interval. The volScalar/volVectorField outputs are loaded from disk
and compared numerically; the solvers should match to round-off.

Tolerance: ``pytest.approx`` takes ``max(rel * |expected|, abs)`` per cell, which is
never looser than the ``rtol + atol`` sum of the ``allclose`` it replaced.
"""

from pathlib import Path

import pytest
from _helpers import run_solver

from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, from_template, patch

PITZDAILY = Path(__file__).parents[3] / "tutorials" / "pitzDaily"

SAME_TO_ROUND_OFF = 1e-10  # relative to each cell's value
ROUND_OFF_NEAR_ZERO = 1e-15  # absolute, where a field passes through zero

END_TIME = 0.01
_CONTROL_DICT = {"endTime": END_TIME, "writeControl": "adjustable", "writeInterval": END_TIME}


@pytest.fixture
def pipeline() -> Pipeline:
    return from_template(PITZDAILY) | block_mesh() | patch("system/controlDict", _CONTROL_DICT)


def test_pitzDaily_solver_comparison(case: CaseDir) -> None:
    """Compare incompressibleFluid against native pimpleFoam on pitzDaily."""
    pimpleFoam = run_solver("pimpleFoam", case)
    incompressibleFluid = run_solver("incompressibleFluid", case)

    assert incompressibleFluid.time == pimpleFoam.time == END_TIME
    assert incompressibleFluid.U == pytest.approx(
        pimpleFoam.U, rel=SAME_TO_ROUND_OFF, abs=ROUND_OFF_NEAR_ZERO
    )
    assert incompressibleFluid.p == pytest.approx(
        pimpleFoam.p, rel=SAME_TO_ROUND_OFF, abs=ROUND_OFF_NEAR_ZERO
    )
    assert incompressibleFluid.k == pytest.approx(
        pimpleFoam.k, rel=SAME_TO_ROUND_OFF, abs=ROUND_OFF_NEAR_ZERO
    )
    assert incompressibleFluid.epsilon == pytest.approx(
        pimpleFoam.epsilon, rel=SAME_TO_ROUND_OFF, abs=ROUND_OFF_NEAR_ZERO
    )
