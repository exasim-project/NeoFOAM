# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The alpha equation under a Crank-Nicolson ``ddt``, against native interFoam.

``alphaEqn.H`` reads ``ddtSchemes/ddt(alpha)`` and, for ``CrankNicolson``,
changes three things at once: it transports with an off-centred flux
``phiCN = cnCoeff*phi + (1 - cnCoeff)*phi.oldTime()``, it converts the resulting
``alphaPhi10`` back to an end-of-time-step flux against ``alphaPhi10.oldTime()``,
and it forms ``rhoPhi`` from that converted flux and the *raw* ``phi``. Which of
those fire depends on the case, so each ``parametrize`` entry below turns on a
different subset (TEST_STYLE rule 10):

* ``Euler_3_outer_correctors`` — the tutorial's own ``ddtSchemes``, so ocCoeff
  is 0 and none of it fires. The guard for the claim that the Crank-Nicolson
  code path leaves the Euler one alone, including the part easiest to break:
  ``phi``'s old-time slot must not be read at all, because reading it rolls the
  slot at a point native does not.
* ``CrankNicolson`` — ``default CrankNicolson 0.5`` at the tutorial's single
  outer corrector. ``phiCN`` is still ``phi`` here (nothing has written ``phi``
  yet when the alpha equation runs, so its old time equals it), which isolates
  the ``alphaPhi10`` conversion and the ``rhoPhi`` branch.
* ``CrankNicolson_3_outer_correctors`` — the same with ``nOuterCorrectors 3``.
  From the second outer corrector ``phi`` is the end-of-step estimate while its
  old time is the start-of-step value, so ``phiCN`` genuinely differs from
  ``phi`` and the transport itself is off-centred. ``_explicit`` is the same with
  ``MULESCorr no``, whose ``MULES::explicitSolve`` advects with ``phiCN`` instead of the
  implicit predictor.
* ``alpha_Euler_momentum_CrankNicolson`` — ``ddt(alpha) Euler`` under a
  ``CrankNicolson`` default. ocCoeff is 0 but ``ddt(rho,U)`` is not Euler, so
  native takes its *second* ``rhoPhi`` expression with the conversion switched
  off; the two expressions must agree exactly there.

The ``ddtSchemes`` entries are patched into the case's own ``fvSchemes``, one
``parametrize`` entry per configuration.

**Oracle and horizon** are ``test_mules_regimes``': the same damBreak case
(``dam_break.DAM_BREAK``) run to 0.05 s (~7 adaptive steps) by both solvers
reading the same dictionaries, compared to round-off (``LIMITS``). Both run in
processes of their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

import pytest
from _helpers import Run, run, solver
from _solver_cases import solve_vof_case

from neofoam.tooling.casebuild import patch

from ..incompressibleFluid.comparison_helpers import assert_fields_match
from .dam_break import DAM_BREAK, LIMITS

SolutionEntries = Mapping[str, Union[bool, float]]
DdtSchemes = Mapping[str, str]

_CRANK_NICOLSON: DdtSchemes = {"default": "CrankNicolson 0.5"}
_THREE_OUTER: SolutionEntries = {"PIMPLE.nOuterCorrectors": 3.0}
_EXPLICIT: SolutionEntries = {'solvers."alpha.water.*".MULESCorr': False}

SCHEMES = [
    pytest.param(({}, _THREE_OUTER), id="Euler_3_outer_correctors"),
    pytest.param((_CRANK_NICOLSON, {}), id="CrankNicolson"),
    pytest.param(
        (_CRANK_NICOLSON, _THREE_OUTER),
        id="CrankNicolson_3_outer_correctors",
    ),
    pytest.param(
        (_CRANK_NICOLSON, {**_THREE_OUTER, **_EXPLICIT}),
        id="CrankNicolson_3_outer_correctors_explicit",
    ),
    pytest.param(
        ({**_CRANK_NICOLSON, "ddt(alpha)": "Euler"}, {}),
        id="alpha_Euler_momentum_CrankNicolson",
    ),
]


@dataclass
class SchemeRun:
    """One ddt configuration, run to ``endTime`` by both solvers."""

    ddt_schemes: DdtSchemes
    solution_entries: SolutionEntries
    python: Run
    native: Run


@pytest.fixture(scope="module", params=SCHEMES)
def scheme_run(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> SchemeRun:
    """Run one ddt configuration with both solvers, once."""
    ddt_schemes, solution_entries = request.param
    pipeline = (
        DAM_BREAK
        | patch(
            "system/fvSchemes", {f"ddtSchemes.{key}": value for key, value in ddt_schemes.items()}
        )
        | patch("system/fvSolution", solution_entries)
    )
    root = tmp_path_factory.mktemp("crankNicolsonDdt")
    case = pipeline.build_at(root / "python")
    native = pipeline.build_at(root / "openfoam")
    return SchemeRun(
        ddt_schemes,
        solution_entries,
        run(case, solve_vof_case),
        run(native, solver("interFoam")),
    )


def test_alpha_ddt_scheme_matches_native_interFoam(scheme_run: SchemeRun) -> None:
    """The Python alpha equation reproduces interFoam under this ddt scheme."""
    assert_fields_match(
        scheme_run.python.case.path,
        scheme_run.native.case.path,
        LIMITS,
        context=f"ddtSchemes {dict(scheme_run.ddt_schemes)}, "
        f"fvSolution {dict(scheme_run.solution_entries)}",
    )
