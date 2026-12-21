# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend solver comparison: NeoN turbulence vs ``incompressibleFluid``.

Runs the framework ``incompressibleFluidNeoN`` solver — whose turbulence is the
pure-Python NeoN ModelSpec family (laminar / kEpsilon / SpalartAllmaras /
kOmegaSST) — and the trusted pybFoam ``incompressibleFluid`` solver on
identical copies of one seeded box case, then compares the final internal
fields (velocity, pressure and the turbulence fields the model owns) cell-by-cell.

The case is the turbulence tests' no-wall-function box
(:data:`~turbulence._parity_case.TURBULENCE_BOX`, one ``wall`` patch so wallDist is
defined) with the seeded ``0/`` fields of
:data:`~turbulence._parity_case.SEEDED_TURBULENCE` (divergence-free random ``U`` +
random ``k``/``epsilon``/``nuTilda``/``omega``), ``U`` held at zero on every patch, and
every linear solve driven to a very tight tolerance — both backends then discretise
the same equations and converge to the same solution, so the comparison measures
discretisation parity of the full PIMPLE + turbulence step, not linear-solver
residuals.

Process hygiene follows the established comparison tests: each solver runs in
its own subprocess (NeoN/Kokkos per-process global state), and each
field is read back from the corresponding run directory.

Tolerance: ``pytest.approx`` takes ``max(RTOL * |reference|, atol)`` per cell, which
is never looser than the ``rtol + atol`` sum of the ``allclose`` it replaced.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from _helpers import run as run_case
from _solver_cases import solve_fluid_case, solve_neon_case

from neofoam.tooling.casebuild import CaseDir
from solver.incompressibleFluidNeoN._peak_scaled import assert_fields_match_to_peak

from .turbulent_box_case import turbulent_box

# Per-model fields to compare: U/p always, plus the transport unknowns and the
# eddy viscosity the closure owns (laminar owns no transport fields).
CASES = [
    ("laminar", ("U", "p")),
    ("kEpsilon", ("U", "p", "k", "epsilon", "nut")),
    ("SpalartAllmaras", ("U", "p", "nuTilda", "nut")),
    ("kOmegaSST", ("U", "p", "k", "omega", "nut")),
]

# Both backends solve the same matrices to ~1e-13/1e-14; over the 20 fixed
# steps the remaining linear-solver and rounding differences stay tiny.
RTOL = 1e-8
ATOL_SCALE = 1e-10  # atol = ATOL_SCALE * peak |reference field|


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[c[0] for c in CASES])
def test_neon_turbulence_solver_matches_incompressibleFluid(
    model: str, fields: tuple[str, ...], tmp_path: Path
) -> None:
    """incompressibleFluidNeoN (pure-Python NeoN turbulence) tracks incompressibleFluid."""
    case = turbulent_box(model).build_at(tmp_path / "case")

    neon = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluidNeoN")))),
        solve_neon_case,
    )
    incompressibleFluid = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluid")))),
        solve_fluid_case,
    )

    assert_fields_match_to_peak(
        neon, incompressibleFluid, fields, rel=RTOL, abs_scale=ATOL_SCALE, label=model
    )
