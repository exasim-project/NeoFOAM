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
The runs are not bitwise equal on an ``x86-64-v3`` toolchain: pybFoam is built
with FMA there, the prebuilt simpleFoam is not. With the tutorial's ``relTol 0.1``
that round-off grows ~2x per iteration, so after fifty iterations it is as large
as a real 1e-6 change to the algorithm. At five it is at most 1.5e-11, while a
1e-6 relative change to the U relaxation factor or ``nu`` gives 6.9e-7 or more.

incompressibleFluidNeoN solves ``p`` with :data:`NEON_PRESSURE_AMG` (the GAMG mapping
stalls at its iteration cap) and is still far from that bound: with every solve
converged to 1e-13 it differs by ~6e-2 (relative L2) in ``k`` after two iterations, the
``corrected`` laplacian of the turbulence equations being one known source (see
``test_pitzDaily_comparison.py``); with the tutorial's ``relTol 0.1`` the different
linear solvers also stop at other iterates.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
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


@pytest.mark.parametrize(
    "solver",
    [
        "incompressibleFluid",
        pytest.param(
            "incompressibleFluidNeoN",
            marks=pytest.mark.xfail(
                strict=True,
                reason="NeoN's corrected laplacian in k/epsilon differs from simpleFoam; "
                "loose relTol also stops at other iterates (module docstring)",
            ),
        ),
    ],
)
def test_framework_matches_native_simpleFoam(tmp_path: Path, solver: str) -> None:
    """A framework solver (SIMPLE) matches native simpleFoam after five iterations."""
    repo_root = Path(__file__).parent.parent.parent.parent
    source_case = repo_root / "tutorials" / "pitzDaily_steady"

    case_framework = tmp_path / "pitzDaily_steady_framework"
    case_native = tmp_path / "pitzDaily_steady_native"

    for case in (case_framework, case_native):
        setup_case(source_case, case, _END_TIME, _WRITE_INTERVAL, write_precision=_WRITE_PRECISION)
        converge_linear_solves(case)
    use_linear_solver(solver, case_framework, NEON_PRESSURE_AMG)

    framework = subprocess.run(
        [sys.executable, "-c", _FRAMEWORK_DRIVER.format(solver=solver)],
        cwd=case_framework,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert framework.returncode == 0, (
        f"{solver} aborted on the steady SIMPLE case:\n"
        f"{framework.stdout[-1500:]}\n{framework.stderr[-1500:]}"
    )

    native = subprocess.run(
        ["simpleFoam", "-case", str(case_native)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert native.returncode == 0, f"simpleFoam failed: {native.stderr}"

    final_framework = get_time_directories(case_framework)[-1]
    final_native = get_time_directories(case_native)[-1]
    assert final_framework.name == final_native.name == "5", (
        f"final times {final_framework.name} / {final_native.name}, expected 5"
    )
    names = [name for name, _ in FIELDS_TO_COMPARE]
    framework_fields = read_internal_fields(case_framework, final_framework, names)
    native_fields = read_internal_fields(case_native, final_native, names)
    errors = {
        name: relative_l2_error(framework_fields[name], native_fields[name]) for name in names
    }
    for name, error in errors.items():
        print(f"[pitzDaily_steady] {name}: relative L2 = {error:.3e}")
    failures = [f"{n}={e:.3e}" for n, e in errors.items() if not e <= _REL_L2_TOL]
    assert not failures, (
        f"pitzDaily_steady: {solver} vs simpleFoam relative L2 above "
        f"{_REL_L2_TOL:.0e} for " + ", ".join(failures)
    )
