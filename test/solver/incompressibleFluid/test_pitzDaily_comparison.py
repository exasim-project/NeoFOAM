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
import subprocess
from pathlib import Path
from typing import Callable

import pytest

from neofoam.tooling.casebuild import block_mesh, from_template, patch

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
    FieldLimits,
    assert_fields_match,
    converge_linear_solves,
    run_solver,
)

#: ``k`` and ``epsilon`` span decades but stay above zero, so they are held per cell.
LIMITS: FieldLimits = {
    "U": {"range": 1e-8, "l2": 2e-9},
    "p": {"range": 1e-8, "l2": 2e-9},
    "k": {"rtol": 1e-8, "l2": 2e-9},
    "epsilon": {"rtol": 1e-8, "l2": 2e-9},
}

_PITZDAILY = Path(__file__).parent.parent.parent.parent / "tutorials" / "pitzDaily"
_NATIVE = "pimpleFoam"


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    """``runs(solver)``: the case after ``solver`` ran on it, each run once per module."""
    end_time = 0.01
    meshed = (
        from_template(_PITZDAILY)
        | block_mesh()
        | patch(
            "system/controlDict",
            {
                "endTime": end_time,
                "writeControl": "adjustable",
                "writeInterval": end_time,
                "writePrecision": 17,
            },
        )
    ).build_at(tmp_path_factory.mktemp("pitzDaily") / "meshed")
    converge_linear_solves(meshed.path)

    @functools.cache
    def run(solver: str) -> Path:
        case = meshed.path.parent / solver
        shutil.copytree(meshed.path, case)
        if solver != _NATIVE:
            run_solver(solver, case, ginkgo_config=NEON_PRESSURE_AMG)
            return case
        result = subprocess.run(
            [_NATIVE, "-case", str(case)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"pimpleFoam failed: {result.stderr}"
        return case

    return run


@pytest.mark.parametrize("solver", ["incompressibleFluid", "incompressibleFluidNeoN"])
def test_pitzDaily_solver_comparison(runs: Callable[[str], Path], solver: str) -> None:
    """Compare a framework solver against native pimpleFoam on pitzDaily."""
    assert_fields_match(runs(solver), runs(_NATIVE), LIMITS)


def test_pitzDaily_neon_matches_incompressibleFluid(runs: Callable[[str], Path]) -> None:
    """incompressibleFluidNeoN matches incompressibleFluid on pitzDaily."""
    assert_fields_match(
        runs("incompressibleFluidNeoN"),
        runs("incompressibleFluid"),
        LIMITS,
    )
