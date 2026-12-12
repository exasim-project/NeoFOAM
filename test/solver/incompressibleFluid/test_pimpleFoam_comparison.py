# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field-by-field comparison: incompressibleFluid (PIMPLE) vs native pimpleFoam.

Both solvers run on the bundled ``tutorials/pitzDaily`` case, or a variant of it,
for a short time interval and must match to round-off on the compared fields.
Each case is a ``CASES`` entry:

* ``pitzDaily`` — the tutorial as shipped (k-epsilon).
* ``laminar`` — switched to ``simulationType laminar``. Exercises the native
  turbulence path: the ``laminar`` spec is built generically (``spec.create``) and
  its adapter assembles ``divDevReff(U)`` from ``nuEff = nu + nut`` (``nut == 0``),
  drawing ``nu`` from the native ``Newtonian`` viscosity model. The canonical laminar
  ``turbulenceProperties`` is read from the turbulence test cases.
* ``outer_correctors`` — a PIMPLE dict that exercises the whole inner-loop control.
  The shipped ``PIMPLE { nCorrectors 2; nNonOrthogonalCorrectors 0; }`` hides every
  inner-loop control deviation; this case sets the ones that expose them, all at once:

  - ``nNonOrthogonalCorrectors 1`` — a non-final non-orthogonal pass must solve on
    the loose ``p`` settings even inside the last pressure corrector
    (``pimpleControl::finalInnerIter()`` is
    ``corrPISO_ == nCorrPISO_ && corrNonOrtho_ == nNonOrthCorr_ + 1``);
  - ``nOuterCorrectors 2`` + a ``p`` field relaxation factor — ``pEqn.H`` relaxes
    ``p`` explicitly between pressure correctors;
  - ``turbOnFinalIterOnly no`` — ``k``/``epsilon`` are corrected inside *every*
    outer iteration (``pimpleFoam.C``'s ``if (pimple.turbCorr())``), not once
    after the loop.

  The tutorial's ``fvSolution`` derives ``pFinal`` and ``"(U|k|epsilon)Final"`` with
  ``$p``/``$U``, which ``patch`` refuses to rewrite, so the case copies
  ``_pimple_outer_corrector_fvSolution``: the tutorial's file with those entries
  written out to the same values. It runs 10 steps at the tutorial's deltaT: all
  three deviations show up in the very first time step, and a short run keeps the
  *failing* direction cheap too (a wrongly relaxed / wrongly converged pressure loop
  turns into a slow crawl).

Tolerance: with identical solver settings and iteration sequence the two runs execute
the same arithmetic, so anything above round-off is a deviation. ``pytest.approx``
takes ``max(rel * |expected|, abs)`` per cell, which is never looser than the
``rtol + atol`` sum of the ``allclose`` it replaced.
"""

from pathlib import Path

import pytest
from _helpers import assert_fields_match, run_solver
from _templates.control import run_for

from neofoam.tooling.casebuild import Pipeline, block_mesh, copy, from_template, patch

PITZDAILY = Path(__file__).parents[3] / "tutorials" / "pitzDaily"
_LAMINAR_TURBULENCE_PROPERTIES = (
    Path(__file__).resolve().parents[2]
    / "turbulence"
    / "cases"
    / "laminar"
    / "constant"
    / "turbulenceProperties"
)
_EXPLICIT_FV_SOLUTION = Path(__file__).parent / "_pimple_outer_corrector_fvSolution"

SAME_TO_ROUND_OFF = 1e-10  # relative to each cell's value
ROUND_OFF_NEAR_ZERO = 1e-15  # absolute, where a field passes through zero

_OUTER_CORRECTORS = {
    "PIMPLE.nOuterCorrectors": 2,
    "PIMPLE.nCorrectors": 2,
    "PIMPLE.nNonOrthogonalCorrectors": 1,
    "PIMPLE.turbOnFinalIterOnly": False,
    # flat relaxationFactors: OpenFOAM's backwards-compatible reading puts the
    # p entry in the *field* table (explicit p.relax()) and both in the equation
    # table (UEqn.relax()).
    "relaxationFactors": {"U": 0.8, "p": 0.8},
}

#: Each case: its pipeline, its end time and the fields compared.
CASES: dict[str, tuple[Pipeline, float, tuple[str, ...]]] = {
    "pitzDaily": (
        from_template(PITZDAILY) | block_mesh() | run_for(0.01),
        0.01,
        ("U", "p", "k", "epsilon"),
    ),
    "laminar": (
        from_template(PITZDAILY)
        | block_mesh()
        | run_for(0.01)
        | copy(_LAMINAR_TURBULENCE_PROPERTIES, "constant/turbulenceProperties"),
        0.01,
        ("U", "p"),
    ),
    "outer_correctors": (
        from_template(PITZDAILY)
        | block_mesh()
        | copy(_EXPLICIT_FV_SOLUTION, "system/fvSolution")
        | run_for(0.001)
        | patch("system/fvSolution", _OUTER_CORRECTORS),
        0.001,
        ("U", "p", "k", "epsilon"),
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_incompressibleFluid_matches_native_pimpleFoam(name: str, tmp_path: Path) -> None:
    pipeline, end_time, fields = CASES[name]
    case = pipeline.build_at(tmp_path / "case")

    pimpleFoam = run_solver("pimpleFoam", case)
    incompressibleFluid = run_solver("incompressibleFluid", case)

    assert pimpleFoam.time == end_time
    assert_fields_match(
        incompressibleFluid,
        pimpleFoam,
        fields,
        rel=SAME_TO_ROUND_OFF,
        abs=ROUND_OFF_NEAR_ZERO,
        label=name,
    )
