# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

"""incompressibleVoF against the native OpenFOAM solver on damBreak, once per scheme.

Both advection schemes are run end to end here, one ``parametrize`` entry each
(TEST_STYLE rule 10) — the two runs share the case ``dam_break.DAM_BREAK`` and
differ only in the advection scheme:

* ``damBreak`` vs ``interFoam`` — the MULES scheme at the tutorial's own
  controls (``nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes``). The
  rest of that configuration space is ``test_mules_regimes.py``.
* ``damBreak`` with ``dam_break.ISO_ADVECTOR`` vs ``interIsoFoam`` — the
  ``tutorials/damBreak_isoAdvector`` fvSolution, which selects the geometric
  scheme with ``advectionScheme isoAdvector;`` (isoAdvector's controls sitting
  in the ``"alpha.water.*"`` solver sub-dict). isoAdvector is a pure function of
  ``(alpha1, phi, U, deltaT)``.

Both solvers use adaptive time stepping (``adjustTimeStep yes, maxCo 1,
maxAlphaCo 1``) and share the CFL routines (``pybFoam.computeCFLNumber`` and the
Python-composed ``compute_alpha_courant_number``), so they follow the same
time-step sequence deterministically and the fields must match to round-off
(``LIMITS``), not to a modelling tolerance.
"""

from pathlib import Path

import pytest
from _helpers import run, solver

from neofoam.solver.incompressibleVoF import run as vof
from neofoam.tooling.casebuild import Pipeline, empty

from ..incompressibleFluid.comparison_helpers import assert_fields_match
from .dam_break import DAM_BREAK, ISO_ADVECTOR, LIMITS, assert_water_volume_conserved


def solve_vof() -> Path:
    vof(["incompressibleVoF"])
    return Path.cwd()


@pytest.mark.parametrize(
    "scheme, native_solver",
    [
        pytest.param(empty(), "interFoam", id="MULES"),
        pytest.param(empty() | ISO_ADVECTOR, "interIsoFoam", id="isoAdvector"),
    ],
)
def test_damBreak_matches_the_native_solver(
    scheme: Pipeline, native_solver: str, tmp_path: Path
) -> None:
    case = (DAM_BREAK | scheme).build_at(tmp_path / "damBreak")

    native_case = (DAM_BREAK | scheme).build_at(tmp_path / native_solver)
    incompressibleVoF = run(case, solve_vof)
    native = run(native_case, solver(native_solver)).case.path

    assert_fields_match(incompressibleVoF, native, LIMITS)
    assert_water_volume_conserved(incompressibleVoF)
