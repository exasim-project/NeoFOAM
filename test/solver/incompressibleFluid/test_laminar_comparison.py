# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field-by-field comparison for the native ``laminar`` turbulence model.

Exercises the native turbulence path end-to-end: the ``laminar`` spec is built
generically (``spec.create``) and its adapter assembles the momentum stress term
``divDevReff(U)`` from ``nuEff = nu + nut`` (``nut == 0``), drawing ``nu`` from
the native ``Newtonian`` viscosity model. The momentum operation is unchanged —
it still calls ``turbulence.divDevReff(U)``.

The bundled ``tutorials/pitzDaily`` case is switched to ``simulationType
laminar`` for both solvers; incompressibleFluid (PIMPLE, native laminar) must
match native ``pimpleFoam`` (laminar) to round-off on U and p.

Tolerance: ``pytest.approx`` takes ``max(rel * |expected|, abs)`` per cell, which is
never looser than the ``rtol + atol`` sum of the ``allclose`` it replaced.
"""

from pathlib import Path

import pytest
from _helpers import run_solver

from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, copy, from_template, patch

PITZDAILY = Path(__file__).parents[3] / "tutorials" / "pitzDaily"

# The canonical laminar ``turbulenceProperties`` lives once, as a real case file
# under the turbulence test cases — read it instead of re-encoding the dict here.
_LAMINAR_TURBULENCE_PROPERTIES = (
    Path(__file__).resolve().parents[2]
    / "turbulence"
    / "cases"
    / "laminar"
    / "constant"
    / "turbulenceProperties"
)

SAME_TO_ROUND_OFF = 1e-10  # relative to each cell's value
ROUND_OFF_NEAR_ZERO = 1e-15  # absolute, where a field passes through zero

END_TIME = 0.01
_CONTROL_DICT = {"endTime": END_TIME, "writeControl": "adjustable", "writeInterval": END_TIME}


@pytest.fixture
def pipeline() -> Pipeline:
    return (
        from_template(PITZDAILY)
        | block_mesh()
        | patch("system/controlDict", _CONTROL_DICT)
        | copy(_LAMINAR_TURBULENCE_PROPERTIES, "constant/turbulenceProperties")
    )


def test_laminar_solver_comparison(case: CaseDir) -> None:
    """Native laminar incompressibleFluid vs native pimpleFoam (laminar)."""
    pimpleFoam = run_solver("pimpleFoam", case)
    incompressibleFluid = run_solver("incompressibleFluid", case)

    assert incompressibleFluid.time == pimpleFoam.time == END_TIME
    assert incompressibleFluid.U == pytest.approx(
        pimpleFoam.U, rel=SAME_TO_ROUND_OFF, abs=ROUND_OFF_NEAR_ZERO
    )
    assert incompressibleFluid.p == pytest.approx(
        pimpleFoam.p, rel=SAME_TO_ROUND_OFF, abs=ROUND_OFF_NEAR_ZERO
    )
