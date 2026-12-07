# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend solver comparison: NeoN turbulence vs ``incompressibleFluid``.

Runs the framework ``incompressibleFluidNeoN`` solver — whose turbulence is the
pure-Python NeoN ModelSpec family (laminar / kEpsilon / SpalartAllmaras /
kOmegaSST) — and the trusted pybFoam ``incompressibleFluid`` solver on
byte-identical copies of the seeded ``cases/turbulentBox`` case, then compares
the final internal fields (velocity, pressure and the turbulence fields the
model owns) cell-by-cell.

The case is the committed no-wall-function box (seeded divergence-free random
``U`` + random ``k``/``epsilon``/``nuTilda``/``omega``, all-zeroGradient BCs,
one ``wall`` patch so wallDist is defined) with every linear solve driven to a
very tight tolerance — both backends then discretise the same equations and
converge to the same solution, so the comparison measures discretisation
parity of the full PIMPLE + turbulence step, not linear-solver residuals.

Process hygiene follows the established comparison tests: each solver runs in
its own subprocess (NeoN/Kokkos + OpenFOAM per-process global state), and each
field is read back in its own subprocess too (``run_solver``).

Tolerance: ``pytest.approx`` takes ``max(RTOL * |reference|, atol)`` per cell, which
is never looser than the ``rtol + atol`` sum of the ``allclose`` it replaced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import FPE_TRAP_OFF, run_solver

from neofoam.tooling.casebuild import CaseDir, block_mesh, copy, from_template

_HERE = Path(__file__).parent
_CASE = _HERE / "cases" / "turbulentBox"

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


def _case(model: str, dest: Path) -> CaseDir:
    """The committed case with the model's turbulenceProperties, meshed."""
    return (
        from_template(_CASE)
        | copy(_CASE / "models" / model / "turbulenceProperties", "constant/turbulenceProperties")
        | block_mesh()
    ).build_at(dest)


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[c[0] for c in CASES])
def test_neon_turbulence_solver_matches_incompressibleFluid(
    model: str, fields: tuple[str, ...], tmp_path: Path
) -> None:
    """incompressibleFluidNeoN (pure-Python NeoN turbulence) tracks incompressibleFluid."""
    case = _case(model, tmp_path / "case")

    neon = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)
    incompressibleFluid = run_solver("incompressibleFluid", case, env=FPE_TRAP_OFF)

    assert neon.time == incompressibleFluid.time > 0
    for name in fields:
        reference = getattr(incompressibleFluid, name)
        peak = float(np.max(np.abs(reference))) or 1.0
        assert getattr(neon, name) == pytest.approx(reference, rel=RTOL, abs=ATOL_SCALE * peak), (
            f"{model}: {name}"
        )
