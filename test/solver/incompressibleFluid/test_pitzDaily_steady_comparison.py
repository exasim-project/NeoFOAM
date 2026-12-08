# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Steady-state (simpleFoam) parity for incompressibleFluid on pitzDaily.

This is the steady counterpart to ``test_pimpleFoam_comparison.py`` (which covers
the transient ``pimpleFoam`` path). It runs ``incompressibleFluid`` and native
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
"""

from pathlib import Path

from _helpers import run_solver

from neofoam.tooling.casebuild import CaseDir

from .comparison_helpers import relative_l2_error, setup_case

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


def test_framework_matches_native_simpleFoam(tmp_path: Path) -> None:
    """incompressibleFluid (SIMPLE) matches native simpleFoam after five iterations."""
    repo_root = Path(__file__).parent.parent.parent.parent
    source_case = repo_root / "tutorials" / "pitzDaily_steady"

    case = tmp_path / "pitzDaily_steady"
    setup_case(source_case, case, _END_TIME, _WRITE_INTERVAL, write_precision=_WRITE_PRECISION)

    framework = run_solver("incompressibleFluid", CaseDir(case))
    native = run_solver("simpleFoam", CaseDir(case))

    assert framework.time == native.time == 5, (
        f"final times {framework.time} / {native.time}, expected 5"
    )
    names = [name for name, _ in FIELDS_TO_COMPARE]
    errors = {
        name: relative_l2_error(getattr(framework, name), getattr(native, name)) for name in names
    }
    for name, error in errors.items():
        print(f"[pitzDaily_steady] {name}: relative L2 = {error:.3e}")
    failures = [f"{n}={e:.3e}" for n, e in errors.items() if not e <= _REL_L2_TOL]
    assert not failures, (
        f"pitzDaily_steady: incompressibleFluid vs simpleFoam relative L2 above "
        f"{_REL_L2_TOL:.0e} for " + ", ".join(failures)
    )
