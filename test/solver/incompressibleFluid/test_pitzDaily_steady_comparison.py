# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Steady-state (simpleFoam) parity for incompressibleFluid on pitzDaily.

This is the steady counterpart to ``test_pimpleFoam_comparison.py`` (which covers
the transient ``pimpleFoam`` path). It runs ``incompressibleFluid`` (and, parametrized,
``incompressibleFluidNeoN``) and native
``simpleFoam`` on ``tutorials/pitzDaily_steady`` (``ddtSchemes steadyState``, a
``SIMPLE`` dict with ``residualControl`` + ``relaxationFactors``) and diffs the
final-time fields.

The framework solver runs in a **separate interpreter**: a FOAM ``FatalIOError``
(e.g. a genuine case-setup problem) calls ``::exit()`` and would otherwise tear
down the whole pytest process; in a subprocess it surfaces as a non-zero return
code that the ``returncode == 0`` assertion turns into a normal test failure.

The history behind this test — the SIMPLE gap it originally captured as an
``xfail`` — is described in
``report/incompressibleFluid-steady-state-limitations.md``.

Tolerance: per-field relative L2 difference ``||framework - native|| / ||native||``
at most ``1e-9`` after five SIMPLE iterations, written at ``writePrecision 17``.
The runs agree only to round-off on an ``x86-64-v3`` toolchain: pybFoam is built
with FMA there, the prebuilt simpleFoam is not. With the tutorial's ``relTol 0.1``
that round-off grows ~2x per iteration, so after fifty iterations it is as large
as a real 1e-6 change to the algorithm. At five it is at most 1.5e-11, while a
1e-6 relative change to the U relaxation factor or ``nu`` gives 6.9e-7 or more.

incompressibleFluidNeoN solves ``p`` with :data:`NEON_PRESSURE_AMG` (the GAMG mapping
stalls at its iteration cap), so every linear solve of both runs is converged (``relTol 0``)
to end at the same iterate. It then meets the same bound, at 2e-11 or less. Every run
convects ``k``/``epsilon`` with ``linearUpwind`` instead of the tutorial's ``limitedLinear``:
the case starts from uniform fields, where that limiter depends on the gradient's round-off.

The case is set up once and every solver, simpleFoam included, runs once per module on
its own copy; the NeoN-vs-incompressibleFluid comparison reuses those two runs. It keeps
the ``1e-9`` bound, tighter than the ``2e-9`` the two vs-simpleFoam comparisons imply by
the triangle inequality: incompressibleFluid matches simpleFoam to round-off, so NeoN differs
from it about as from simpleFoam, by 2e-11 or less.
"""

import functools
from pathlib import Path
from typing import Callable

import pytest
from _helpers import Run
from _helpers import run as run_case
from _helpers import solver as external_solver
from _solver_cases import FLUID_SOLVERS

from neofoam.io import DictFile
from neofoam.tooling.casebuild import CaseDir, empty

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
    SOLVERS,
    FieldLimits,
    assert_fields_match,
    converge_linear_solves,
    setup_case,
    use_linear_solver,
)

#: Relative L2 difference per field: see the module docstring.
LIMITS: FieldLimits = {name: {"l2": 1e-9} for name in ("U", "p", "k", "epsilon")}

# Five SIMPLE iterations (deltaT 1), far below residualControl, so both solvers do
# the same number of outer steps; five, not more: see the module docstring.
_END_TIME = 5.0
_WRITE_INTERVAL = 5.0
_WRITE_PRECISION = 17

_SOURCE_CASE = Path(__file__).parent.parent.parent.parent / "tutorials" / "pitzDaily_steady"
_NATIVE = "simpleFoam"


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Run]:
    """``runs(solver)``: ``solver``'s run of the case, each run once per module."""
    prepared = tmp_path_factory.mktemp("pitzDaily_steady") / "prepared"
    setup_case(_SOURCE_CASE, prepared, _END_TIME, _WRITE_INTERVAL, write_precision=_WRITE_PRECISION)
    converge_linear_solves(prepared)
    fv_schemes = DictFile(prepared / "system" / "fvSchemes")
    for name in ("k", "epsilon"):
        scheme = f"bounded Gauss linearUpwind grad({name})"
        fv_schemes.set(("divSchemes", f"div(phi,{name})"), scheme)
    fv_schemes.write()

    @functools.cache
    def run(solver: str) -> Run:
        case = (CaseDir(prepared) | empty()).build_at(prepared.with_name(solver))
        if solver == "incompressibleFluidNeoN":
            use_linear_solver(solver, case.path, NEON_PRESSURE_AMG)
        action = FLUID_SOLVERS.get(solver)
        return run_case(case, action if action is not None else external_solver(solver))

    return run


def _assert_runs_match(run: Run, reference: Run, context: str) -> None:
    assert run.time == reference.time == _END_TIME
    assert_fields_match(run.case.path, reference.case.path, LIMITS, context)


@pytest.mark.parametrize("solver", SOLVERS)
def test_framework_matches_native_simpleFoam(runs: Callable[[str], Run], solver: str) -> None:
    """A framework solver (SIMPLE) matches native simpleFoam after five iterations."""
    _assert_runs_match(runs(solver), runs(_NATIVE), f"{solver} vs simpleFoam")


def test_neon_matches_incompressibleFluid_simple(runs: Callable[[str], Run]) -> None:
    """incompressibleFluidNeoN (SIMPLE) matches incompressibleFluid after five iterations."""
    _assert_runs_match(
        runs("incompressibleFluidNeoN"),
        runs("incompressibleFluid"),
        "incompressibleFluidNeoN vs incompressibleFluid",
    )
