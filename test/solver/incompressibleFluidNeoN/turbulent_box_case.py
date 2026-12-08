# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The seeded box the NeoN turbulence runs use: ``TURBULENCE_BOX`` plus its build steps."""

from __future__ import annotations

from _templates.meshes import TURBULENCE_CUBE
from turbulence._parity_case import SEEDED_TURBULENCE, TURBULENCE_BOX, turbulence_properties

from neofoam.fields.bc import FixedValueBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Pipeline,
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


def turbulent_box(model: str) -> Pipeline:
    """The seeded box carrying *model*, meshed.

    20 fixed steps; only the final time is written, the state the tests read back.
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
    )
