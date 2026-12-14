# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Steady-state (simpleFoam) parity for incompressibleFluid on pitzDaily.

This is the steady counterpart to ``test_pitzDaily_comparison.py`` (which covers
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
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest
from foamlib import FoamFile

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
    SOLVERS,
    converge_linear_solves,
    get_time_directories,
    read_internal_fields,
    relative_l2_error,
    setup_case,
    use_linear_solver,
)

FIELDS_TO_COMPARE = [
    ("U", "volVectorField"),
    ("p", "volScalarField"),
    ("k", "volScalarField"),
    ("epsilon", "volScalarField"),
]

# Five SIMPLE iterations (deltaT 1), far below residualControl, so both solvers do
# the same number of outer steps; five, not more: see the module docstring.
_END_TIME = 5.0
_WRITE_INTERVAL = 5.0
_WRITE_PRECISION = 17
_REL_L2_TOL = 1e-9

# The framework solver runs in its own interpreter: on a SIMPLE case it aborts
# via FOAM's ``FatalIOError`` -> ``::exit()``, which would kill the test process
# if run in-process. A subprocess contains the abort as a non-zero return code.
_FRAMEWORK_DRIVER = """
import os
os.environ["FOAM_SIGFPE"] = ""
from neofoam.solver.{solver} import run
run(["{solver}"])
"""


_SOURCE_CASE = Path(__file__).parent.parent.parent.parent / "tutorials" / "pitzDaily_steady"
_NATIVE = "simpleFoam"


def _run_framework(solver: str, case: Path) -> None:
    """Run framework ``solver`` on ``case`` in its own interpreter; fail if it aborts."""
    use_linear_solver(solver, case, NEON_PRESSURE_AMG)
    framework = subprocess.run(
        [sys.executable, "-c", _FRAMEWORK_DRIVER.format(solver=solver)],
        cwd=case,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert framework.returncode == 0, (
        f"{solver} aborted on the steady SIMPLE case:\n"
        f"{framework.stdout[-1500:]}\n{framework.stderr[-1500:]}"
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    """``runs(solver)``: the case after ``solver`` ran on it, each run once per module."""
    prepared = tmp_path_factory.mktemp("pitzDaily_steady") / "prepared"
    setup_case(_SOURCE_CASE, prepared, _END_TIME, _WRITE_INTERVAL, write_precision=_WRITE_PRECISION)
    converge_linear_solves(prepared)
    fv_schemes = FoamFile(prepared / "system" / "fvSchemes")
    for name in ("k", "epsilon"):
        scheme = ("bounded", "Gauss", "linearUpwind", f"grad({name})")
        fv_schemes["divSchemes", f"div(phi,{name})"] = scheme

    @functools.cache
    def run(solver: str) -> Path:
        case = prepared.parent / solver
        shutil.copytree(prepared, case)
        if solver != _NATIVE:
            _run_framework(solver, case)
            return case
        native = subprocess.run(
            [_NATIVE, "-case", str(case)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert native.returncode == 0, f"simpleFoam failed: {native.stderr}"
        return case

    return run


def _assert_fields_match(case: Path, reference: Path, label: str) -> None:
    """Fail listing every field of ``case`` too far from ``reference`` in relative L2."""
    final_framework = get_time_directories(case)[-1]
    final_native = get_time_directories(reference)[-1]
    assert final_framework.name == final_native.name == "5", (
        f"final times {final_framework.name} / {final_native.name}, expected 5"
    )
    names = [name for name, _ in FIELDS_TO_COMPARE]
    framework_fields = read_internal_fields(case, final_framework, names)
    native_fields = read_internal_fields(reference, final_native, names)
    errors = {
        name: relative_l2_error(framework_fields[name], native_fields[name]) for name in names
    }
    for name, error in errors.items():
        print(f"[pitzDaily_steady] {label} {name}: relative L2 = {error:.3e}")
    failures = [f"{n}={e:.3e}" for n, e in errors.items() if not e <= _REL_L2_TOL]
    assert not failures, (
        f"pitzDaily_steady: {label} relative L2 above {_REL_L2_TOL:.0e} for " + ", ".join(failures)
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_framework_matches_native_simpleFoam(runs: Callable[[str], Path], solver: str) -> None:
    """A framework solver (SIMPLE) matches native simpleFoam after five iterations."""
    _assert_fields_match(runs(solver), runs(_NATIVE), f"{solver} vs simpleFoam")


def test_neon_matches_incompressibleFluid_simple(runs: Callable[[str], Path]) -> None:
    """incompressibleFluidNeoN (SIMPLE) matches incompressibleFluid after five iterations."""
    _assert_fields_match(
        runs("incompressibleFluidNeoN"),
        runs("incompressibleFluid"),
        "incompressibleFluidNeoN vs incompressibleFluid",
    )
