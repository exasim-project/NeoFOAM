# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field-by-field comparison: incompressibleFluid[NeoN] (PIMPLE) vs native pimpleFoam.

Each framework solver and pimpleFoam run on the bundled ``tutorials/pitzDaily`` case
for a short time interval. The volScalar/volVectorField outputs, written at
``writePrecision 17``, are loaded from disk and compared numerically; the solvers should
match to round-off. Every linear solve of every run, pimpleFoam's included, is converged
(``relTol 0``, ``tolerance 1e-12``), so solvers with different linear solvers end at the
same iterate: the tutorial's ``relTol 0.01``/``0.1`` would let NeoN's multigrid CG and
Jacobi Richardson stop at other iterates than GAMG and smoothSolver.

incompressibleFluidNeoN solves ``p`` with :data:`NEON_PRESSURE_AMG` (the GAMG mapping
stalls). ``LIMITS`` is above the round-off of the converged solves (measured: 3e-9 per
cell, 5e-10 in L2) and far below the 1e-2 a missing non-orthogonal flux correction or a
stale epsilon wall value gives.

The case is meshed once and every solver, pimpleFoam included, runs once per module on
its own copy; the NeoN-vs-incompressibleFluid comparison reuses those two runs.
"""

import functools
import shutil
from pathlib import Path
from typing import Callable

import pytest
from _helpers import Run, run_solver

from neofoam.tooling.casebuild import CaseDir, block_mesh, from_template, patch

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
    FieldLimits,
    assert_fields_match,
    converge_linear_solves,
    use_linear_solver,
)

PITZDAILY = Path(__file__).parents[3] / "tutorials" / "pitzDaily"

#: ``k`` and ``epsilon`` span decades but stay above zero, so they are held per cell.
LIMITS: FieldLimits = {
    "U": {"range": 1e-8, "l2": 2e-9},
    "p": {"range": 1e-8, "l2": 2e-9},
    "k": {"rtol": 1e-8, "l2": 2e-9},
    "epsilon": {"rtol": 1e-8, "l2": 2e-9},
}

END_TIME = 0.01
_CONTROL_DICT = {
    "endTime": END_TIME,
    "writeControl": "adjustable",
    "writeInterval": END_TIME,
    "writePrecision": 17,
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Run]:
    """``runs(solver)``: ``solver``'s run of the case, each run once per module."""
    meshed = (
        from_template(PITZDAILY) | block_mesh() | patch("system/controlDict", _CONTROL_DICT)
    ).build_at(tmp_path_factory.mktemp("pitzDaily") / "meshed")
    converge_linear_solves(meshed.path)

    @functools.cache
    def run(solver: str) -> Run:
        if solver != "incompressibleFluidNeoN":
            return run_solver(solver, meshed)
        neon = CaseDir(Path(shutil.copytree(meshed.path, meshed.path.with_name("neon"))))
        use_linear_solver(solver, neon.path, NEON_PRESSURE_AMG)
        return run_solver(solver, neon)

    return run


def _assert_runs_match(run: Run, reference: Run) -> None:
    assert run.time == reference.time == END_TIME
    assert_fields_match(run.case.path, reference.case.path, LIMITS)


@pytest.mark.parametrize("solver", ["incompressibleFluid", "incompressibleFluidNeoN"])
def test_pitzDaily_solver_comparison(runs: Callable[[str], Run], solver: str) -> None:
    """Compare a framework solver against native pimpleFoam on pitzDaily."""
    _assert_runs_match(runs(solver), runs("pimpleFoam"))


def test_pitzDaily_neon_matches_incompressibleFluid(runs: Callable[[str], Run]) -> None:
    """incompressibleFluidNeoN matches incompressibleFluid on pitzDaily."""
    _assert_runs_match(runs("incompressibleFluidNeoN"), runs("incompressibleFluid"))
