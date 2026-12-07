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

The two runs differ only by round-off, so anything above ``LIMITS`` is a control
deviation.
"""

import subprocess
from pathlib import Path

from neofoam.solver.incompressibleFluid import run
from neofoam.tooling.casebuild import block_mesh, copy, from_template, patch

from .._run_case import cwd
from .comparison_helpers import FieldLimits, assert_fields_match

_EXPLICIT_FV_SOLUTION = Path(__file__).parent / "_pimple_outer_corrector_fvSolution"

LIMITS: FieldLimits = {
    "U": {"range": 1e-8},
    "p": {"range": 1e-8},
    "k": {"rtol": 1e-8},
    "epsilon": {"rtol": 1e-8},
}

# 10 steps at the tutorial's deltaT: all three deviations show up in the very
# first time step, and a short run keeps the *failing* direction cheap too (a
# wrongly relaxed / wrongly converged pressure loop turns into a slow crawl).
_CONTROL_DICT = {
    "endTime": 0.001,
    "writeControl": "adjustable",
    "writeInterval": 0.001,
    "writePrecision": 16,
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


def test_outer_corrector_loop_matches_native_pimpleFoam(tmp_path: Path) -> None:
    """incompressibleFluid vs pimpleFoam with non-orthogonal + relaxed outer correctors."""
    source_case = Path(__file__).parents[3] / "tutorials" / "pitzDaily"

    def build(name: str) -> Path:
        case = (
            from_template(source_case)
            | block_mesh()
            | copy(_EXPLICIT_FV_SOLUTION, "system/fvSolution")
            | patch("system/controlDict", _CONTROL_DICT)
            | patch("system/fvSolution", _FV_SOLUTION)
        ).build_at(tmp_path / name)
        return case.path

    custom_case = build("pimple_correctors_custom")
    native_case = build("pimple_correctors_native")

    with cwd(custom_case):
        run(["incompressibleFluid"])

    result = subprocess.run(
        ["pimpleFoam", "-case", str(native_case)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"pimpleFoam failed: {result.stderr}"

    assert_fields_match(custom_case, native_case, LIMITS)
