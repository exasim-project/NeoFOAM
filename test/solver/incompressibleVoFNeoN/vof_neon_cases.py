# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The stationary droplet as a casebuild pipeline over its template.

The template holds what is case-specific on disk (the ``blockMeshDict``, ``fvSchemes``,
``fvSolution``, ``constant/`` and the ``setAlphaFieldDict``); the ``controlDict`` and the
initial fields, the fluid at rest, are written here.
"""

from pathlib import Path

from _templates.control import CONTROL

from neofoam.fields.bc import FixedFluxPressureBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    block_mesh,
    field,
    from_template,
    run,
    write,
)

_CASES = Path(__file__).parent / "cases"

_PRESSURE = Dim(mass=1, length=-1, time=-2)

#: The controlDict of the case: a fixed step on Serial, 12 digits, written at the end.
_FIXED_STEP: dict[str, object] = CONTROL | {
    "application": "interFoam",
    "writeControl": "adjustable",
    "writePrecision": 12,
    "adjustTimeStep": False,
    "maxCo": 1,
    "maxAlphaCo": 1,
    "maxDeltaT": 1,
    "executor": "Serial",
    # NeoN allocates from an Umpire pool of memPoolSize GB: the per-step temporaries reuse it.
    "allocator": "UmpirePool",
    "memPoolSize": 1.0,
}

#: ``cases/stationaryDroplet``, meshed: a 2 mm water cylinder at the centre of an 8 mm box,
#: cut exactly by ``setAlphaField``; the top is the open ``atmosphere``, with the patch
#: types NeoN and OpenFOAM evaluate alike.
STATIONARY_DROPLET = (
    from_template(_CASES / "stationaryDroplet")
    | write(
        "system/controlDict",
        _FIXED_STEP | {"endTime": 0.004, "deltaT": 2e-5, "writeInterval": 0.004},
    )
    | block_mesh()
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={ALL_PATCHES: NoSlipBC(), "atmosphere": ZeroGradientBC()},
    )
    | field(
        "p_rgh",
        dimensions=_PRESSURE,
        internal=0.0,
        bc={ALL_PATCHES: FixedFluxPressureBC(value=0.0), "atmosphere": FixedValueBC(value=0.0)},
    )
    | field("alpha.water", dimensions=Dim.NONE, internal=0.0, bc={ALL_PATCHES: ZeroGradientBC()})
    | run("setAlphaField")
)
