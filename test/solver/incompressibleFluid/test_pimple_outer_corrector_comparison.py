# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field comparison for a PIMPLE dict that exercises the whole inner-loop control.

``tutorials/pitzDaily`` already matches native ``pimpleFoam`` to round-off with
its shipped ``PIMPLE { nCorrectors 2; nNonOrthogonalCorrectors 0; }`` — the
combination that hides every inner-loop control deviation. This test re-points
the same case at the settings that expose them, all three at once:

* ``nNonOrthogonalCorrectors 1`` — a non-final non-orthogonal pass must solve on
  the loose ``p`` settings even inside the last pressure corrector
  (``pimpleControl::finalInnerIter()`` is
  ``corrPISO_ == nCorrPISO_ && corrNonOrtho_ == nNonOrthCorr_ + 1``);
* ``nOuterCorrectors 2`` + a ``p`` field relaxation factor — ``pEqn.H`` relaxes
  ``p`` explicitly between pressure correctors;
* ``turbOnFinalIterOnly no`` — ``k``/``epsilon`` are corrected inside *every*
  outer iteration (``pimpleFoam.C``'s ``if (pimple.turbCorr())``), not once
  after the loop.

The tutorial's ``fvSolution`` derives ``pFinal`` and ``"(U|k|epsilon)Final"`` with
``$p``/``$U``, which ``patch`` refuses to rewrite. The test copies its own
``_pimple_outer_corrector_fvSolution`` instead: the tutorial's file with those entries
written out to the same values, and the tutorial stays as users see it.

Tolerance: the same round-off band as the sibling pitzDaily comparison
(``rel 1e-10``, ``abs 1e-15``) — with identical solver settings and identical iteration
sequence the two runs execute the same arithmetic, so anything above round-off
is a control deviation. ``pytest.approx`` takes ``max(rel * |expected|, abs)`` per cell,
which is never looser than the ``rtol + atol`` sum of the ``allclose`` it replaces.
"""

from pathlib import Path

import pytest
from _helpers import run_solver

from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, copy, from_template, patch

PITZDAILY = Path(__file__).parents[3] / "tutorials" / "pitzDaily"
_EXPLICIT_FV_SOLUTION = Path(__file__).parent / "_pimple_outer_corrector_fvSolution"

SAME_TO_ROUND_OFF = 1e-10  # relative to each cell's value
ROUND_OFF_NEAR_ZERO = 1e-15  # absolute, where a field passes through zero

# 10 steps at the tutorial's deltaT: all three deviations show up in the very
# first time step, and a short run keeps the *failing* direction cheap too (a
# wrongly relaxed / wrongly converged pressure loop turns into a slow crawl).
END_TIME = 0.001
_CONTROL_DICT = {
    "endTime": END_TIME,
    "writeControl": "adjustable",
    "writeInterval": END_TIME,
}

_FV_SOLUTION = {
    "PIMPLE.nOuterCorrectors": 2,
    "PIMPLE.nCorrectors": 2,
    "PIMPLE.nNonOrthogonalCorrectors": 1,
    "PIMPLE.turbOnFinalIterOnly": False,
    # flat relaxationFactors: OpenFOAM's backwards-compatible reading puts the
    # p entry in the *field* table (explicit p.relax()) and both in the equation
    # table (UEqn.relax()).
    "relaxationFactors.U": 0.8,
    "relaxationFactors.p": 0.8,
}


@pytest.fixture
def pipeline() -> Pipeline:
    return (
        from_template(PITZDAILY)
        | block_mesh()
        | copy(_EXPLICIT_FV_SOLUTION, "system/fvSolution")
        | patch("system/controlDict", _CONTROL_DICT)
        | patch("system/fvSolution", _FV_SOLUTION)
    )


def test_outer_corrector_loop_matches_native_pimpleFoam(case: CaseDir) -> None:
    """incompressibleFluid vs pimpleFoam with non-orthogonal + relaxed outer correctors."""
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
