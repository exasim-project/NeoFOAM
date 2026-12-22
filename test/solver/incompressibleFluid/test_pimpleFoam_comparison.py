# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field-by-field comparison: incompressibleFluid[NeoN] (PIMPLE) vs native pimpleFoam.

The solvers run on the bundled ``tutorials/pitzDaily`` case, or a variant of it,
for a short time interval and must match to round-off on the compared fields.
Each case is a ``CASES`` entry:

* ``pitzDaily`` — the tutorial (k-epsilon), also run with incompressibleFluidNeoN. Every
  linear solve of every run, pimpleFoam's included, is converged (``relTol 0``,
  ``tolerance 1e-12``), so solvers with different linear solvers end at the same iterate:
  the tutorial's ``relTol 0.01``/``0.1`` would let NeoN's multigrid CG and Jacobi
  Richardson stop at other iterates than GAMG and smoothSolver. NeoN solves ``p`` with
  :data:`NEON_PRESSURE_AMG` (the GAMG mapping stalls). Written at ``writePrecision 17``.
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

Tolerance: the runs differ only by round-off, so anything above the case's limits is a
deviation. pitzDaily's are above the round-off of the converged solves (measured: 3e-9 per
cell, 5e-10 in L2) and far below the 1e-2 a missing non-orthogonal flux correction or a
stale epsilon wall value gives.

Each case is meshed once and every solver runs once per case on its own copy; the
NeoN-vs-incompressibleFluid comparison reuses those two runs.
"""

import functools
from pathlib import Path
from typing import Callable

import pytest
from _helpers import Run
from _helpers import run as run_case
from _helpers import solver as external_solver
from _solver_cases import FLUID_SOLVERS
from _templates.control import run_for

from neofoam.tooling.casebuild import (
    CaseDir,
    Pipeline,
    block_mesh,
    copy,
    empty,
    from_template,
    patch,
)

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
    FieldLimits,
    assert_fields_match,
    converge_linear_solves,
    use_linear_solver,
)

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


def _converge(case: CaseDir) -> None:
    converge_linear_solves(case.path)


#: Each case: its pipeline, its end time and the limits per field. ``k`` and ``epsilon`` span
#: decades but stay above zero, so they are held per cell.
CASES: dict[str, tuple[Pipeline, float, FieldLimits]] = {
    "pitzDaily": (
        from_template(PITZDAILY) | block_mesh() | run_for(0.01, writePrecision=17) | _converge,
        0.01,
        {
            "U": {"range": 1e-8, "l2": 2e-9},
            "p": {"range": 1e-8, "l2": 2e-9},
            "k": {"rtol": 1e-8, "l2": 2e-9},
            "epsilon": {"rtol": 1e-8, "l2": 2e-9},
        },
    ),
    "laminar": (
        from_template(PITZDAILY)
        | block_mesh()
        | run_for(0.01)
        | copy(_LAMINAR_TURBULENCE_PROPERTIES, "constant/turbulenceProperties"),
        0.01,
        {"U": {"range": 1e-8}, "p": {"range": 1e-8}},
    ),
    "outer_correctors": (
        from_template(PITZDAILY)
        | block_mesh()
        | copy(_EXPLICIT_FV_SOLUTION, "system/fvSolution")
        | run_for(0.001)
        | patch("system/fvSolution", _OUTER_CORRECTORS),
        0.001,
        {
            "U": {"range": 1e-8},
            "p": {"range": 1e-8},
            "k": {"rtol": 1e-8},
            "epsilon": {"rtol": 1e-8},
        },
    ),
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str, str], Run]:
    """``runs(name, solver)``: ``solver``'s run of the case ``name``, once per module."""

    @functools.cache
    def built(name: str) -> CaseDir:
        return CASES[name][0].build_at(tmp_path_factory.mktemp(name) / "case")

    @functools.cache
    def run(name: str, solver: str) -> Run:
        template = built(name)
        case = (template | empty()).build_at(template.path.with_name(solver))
        if solver == "incompressibleFluidNeoN":
            use_linear_solver(solver, case.path, NEON_PRESSURE_AMG)
        action = FLUID_SOLVERS.get(solver)
        return run_case(case, action if action is not None else external_solver(solver))

    return run


def _assert_runs_match(name: str, run: Run, reference: Run) -> None:
    _, end_time, limits = CASES[name]
    assert run.time == reference.time == end_time
    assert_fields_match(run.case.path, reference.case.path, limits, name)


@pytest.mark.parametrize("name", CASES)
def test_incompressibleFluid_matches_native_pimpleFoam(
    runs: Callable[[str, str], Run], name: str
) -> None:
    _assert_runs_match(name, runs(name, "incompressibleFluid"), runs(name, "pimpleFoam"))


@pytest.mark.parametrize("reference", ["pimpleFoam", "incompressibleFluid"])
def test_incompressibleFluidNeoN_matches_on_pitzDaily(
    runs: Callable[[str, str], Run], reference: str
) -> None:
    _assert_runs_match(
        "pitzDaily", runs("pitzDaily", "incompressibleFluidNeoN"), runs("pitzDaily", reference)
    )
