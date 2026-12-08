# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend solver comparison: NeoN turbulence vs ``incompressibleFluid``.

Runs the framework ``incompressibleFluidNeoN`` solver — whose turbulence is the
pure-Python NeoN ModelSpec family (laminar / kEpsilon / SpalartAllmaras /
kOmegaSST) — and the trusted pybFoam ``incompressibleFluid`` solver on
byte-identical copies of one seeded box case, then compares the final internal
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
from _templates.meshes import TURBULENCE_CUBE
from turbulence._parity_case import SEEDED_TURBULENCE, TURBULENCE_BOX, turbulence_properties

from neofoam.fields.bc import FixedValueBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    CaseDir,
    Dim,
    block_mesh,
    field,
    from_template,
    patch,
)

#: Every pressure / velocity solve to 1e-13, as the closures' already are to 1e-14.
_TIGHT_SOLVERS = {
    **{
        f"solvers.{name}": {
            "solver": "PCG",
            "preconditioner": "diagonal",
            "tolerance": 1e-13,
            "relTol": 0,
            "maxIter": 5000,
            "l1ScaledResidual": True,
        }
        for name in ("p", "pFinal")
    },
    **{
        f"solvers.{name}": {
            "solver": "PBiCGStab",
            "preconditioner": "DILU",
            "tolerance": 1e-13,
            "relTol": 0,
            "maxIter": 1000,
            "l1ScaledResidual": True,
        }
        for name in ("U", "UFinal")
    },
    # All-zeroGradient pressure BCs: the closed-domain pressure level is pinned by the
    # reference cell on both backends.
    "PIMPLE.pRefCell": 0,
    "PIMPLE.pRefValue": 0,
}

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
    """The seeded box carrying *model*, meshed.

    20 fixed steps; only the final time is written, the state the comparison reads back.
    NeoN's explicit gradient looks its scheme up by the literal ``grad(p)`` (no
    fall-through to ``default``).
    """
    return (
        from_template(TURBULENCE_BOX)
        | block_mesh(TURBULENCE_CUBE)
        | SEEDED_TURBULENCE
        | field("U", bc={ALL_PATCHES: FixedValueBC(value=[0.0, 0.0, 0.0])})
        | field(
            "p",
            dimensions=Dim.PRESSURE_KINEMATIC,
            internal=0.0,
            bc={ALL_PATCHES: ZeroGradientBC()},
        )
        | patch("system/controlDict", endTime=1e-03, writeInterval=20, writePrecision=16)
        | patch(
            "system/fvSchemes",
            {"gradSchemes.grad(p)": "Gauss linear", "divSchemes.turbulence": "Gauss upwind"},
        )
        | patch("system/fvSolution", _TIGHT_SOLVERS)
        | turbulence_properties(model)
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
