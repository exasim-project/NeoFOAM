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
stalls). ``rtol 1e-8`` with an absolute floor of ``1e-8`` times the field's peak (for
near-zero cells) sits well above the converged solves' round-off (peak-relative <=1e-9)
and far below the 1e-2 a missing non-orthogonal flux correction or a stale epsilon wall
value gives. incompressibleFluid matches pimpleFoam bitwise, so that pair keeps the strict
``rtol 1e-10`` / ``atol 1e-15``: a looser bound would let a real change to it slip through.

The case is meshed once and every solver, pimpleFoam included, runs once per module on
its own copy; the NeoN-vs-incompressibleFluid comparison reuses those two runs. It keeps
the same bound, tighter than the twice-the-bound the two vs-pimpleFoam comparisons imply
by the triangle inequality: incompressibleFluid matches pimpleFoam bitwise, so NeoN
differs from it as from pimpleFoam, by at most 7e-10 of the field's peak (k).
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
    compare_solver_fields,
    converge_linear_solves,
    run_solver,
)

FIELDS_TO_COMPARE = [
    ("U", "volVectorField"),
    ("p", "volScalarField"),
    ("k", "volScalarField"),
    ("epsilon", "volScalarField"),
]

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


#: incompressibleFluid vs pimpleFoam: the two match bitwise.
_BITWISE = {"rtol": 1e-10, "atol": 1e-15}
#: Any comparison with incompressibleFluidNeoN: round-off of the converged solves.
_NEON = {"rtol": 1e-8, "atol_peak_scale": 1e-8}


def _assert_fields_match(case: Path, reference: Path, bound: dict[str, float]) -> None:
    """Fail listing every field of ``case`` outside ``bound`` around ``reference``."""
    all_match, failed_fields, failed_details = compare_solver_fields(
        case, reference, FIELDS_TO_COMPARE, **bound
    )

    if not all_match:
        parts = []
        for fname in failed_fields:
            max_abs, max_rel = failed_details.get(fname, (float("nan"), float("nan")))
            parts.append(f"{fname}(abs={max_abs:.3e}, rel={max_rel:.3e})")
        pytest.fail("Field values differ between solvers: " + ", ".join(parts))


@pytest.mark.parametrize(
    ("solver", "bound"),
    [("incompressibleFluid", _BITWISE), ("incompressibleFluidNeoN", _NEON)],
)
def test_pitzDaily_solver_comparison(
    runs: Callable[[str], Path], solver: str, bound: dict[str, float]
) -> None:
    """Compare a framework solver against native pimpleFoam on pitzDaily."""
    _assert_fields_match(runs(solver), runs(_NATIVE), bound)


def test_pitzDaily_neon_matches_incompressibleFluid(runs: Callable[[str], Path]) -> None:
    """incompressibleFluidNeoN matches incompressibleFluid on pitzDaily."""
    _assert_fields_match(runs("incompressibleFluidNeoN"), runs("incompressibleFluid"), _NEON)
