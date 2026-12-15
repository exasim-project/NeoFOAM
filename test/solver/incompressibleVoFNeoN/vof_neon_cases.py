# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The closed tank and the stationary droplet as casebuild pipelines over their templates.

The templates hold what is case-specific on disk (the ``blockMeshDict``, ``fvSchemes``,
``fvSolution``, ``constant/`` and the droplet's ``setAlphaFieldDict``); the ``controlDict``
and the initial fields are written here, the fluid at rest in both.
"""

from pathlib import Path

from _templates.control import CONTROL

from neofoam.fields.bc import FixedFluxPressureBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.postprocess import Box
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    block_mesh,
    empty,
    field,
    from_template,
    run,
    set_regions,
    write,
)

_CASES = Path(__file__).parent / "cases"

_PRESSURE = Dim(mass=1, length=-1, time=-2)

#: The controlDict both cases share: a fixed step on Serial, 12 digits, written at the end.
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

#: ``cases/closedTank``, unmeshed: a sealed 2-D tank, 1 m x 0.6 m, 40 x 24 cells.
CLOSED_TANK = from_template(_CASES / "closedTank") | write(
    "system/controlDict", _FIXED_STEP | {"endTime": 0.2, "deltaT": 0.001, "writeInterval": 0.2}
)

#: The meshed tank's fields: every patch a wall, the water at rest below ``z = 0.3``.
TANK_AT_REST = (
    empty()
    | field("U", dimensions=Dim.VELOCITY, internal=(0.0, 0.0, 0.0), bc={ALL_PATCHES: NoSlipBC()})
    | field(
        "p_rgh",
        dimensions=_PRESSURE,
        internal=0.0,
        bc={ALL_PATCHES: FixedFluxPressureBC(value=0.0)},
    )
    | field(
        "alpha.water",
        dimensions=Dim.NONE,
        internal=set_regions(0.0, (Box(min=(-1.0, -1.0, -1.0), max=(2.0, 1.0, 0.3)), 1.0)),
        bc={ALL_PATCHES: ZeroGradientBC()},
    )
)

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
