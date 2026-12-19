# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The stationary droplet and the closed tank: damBreak's dictionaries on their own meshes."""

from _templates.control import CONTROL

from neofoam.fields.bc import FixedFluxPressureBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.postprocess import Box
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Patch,
    block_mesh,
    box,
    empty,
    field,
    patch,
    run,
    set_regions,
    write,
)

from ..incompressibleVoF.dam_break import DAM_BREAK_DICTS
from .dam_break import DIAGONAL_ALPHA, DIAGONAL_P_RGH

_PRESSURE = Dim(mass=1, length=-1, time=-2)

#: The controlDict of both cases: a fixed step on Serial, 12 digits, written at the end.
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

#: damBreak's dictionaries with tighter p_rgh solves.
_TIGHT_P_RGH = (
    DAM_BREAK_DICTS
    | DIAGONAL_P_RGH
    | patch(
        "system/fvSolution",
        {
            "solvers.p_rgh.tolerance": 1e-9,
            "solvers.p_rgh.relTol": 0.01,
            "solvers.p_rghFinal.tolerance": 1e-9,
        },
    )
)

#: A 2 mm water cylinder at the centre of an 8 mm box, 40 x 40 cells, without gravity, cut
#: exactly by ``setAlphaField``; the top is the open ``atmosphere``, with the patch types NeoN
#: and OpenFOAM evaluate alike.
STATIONARY_DROPLET = (
    _TIGHT_P_RGH
    | patch("constant/g", value="(0 0 0)")
    | write(
        "system/controlDict",
        _FIXED_STEP | {"endTime": 0.004, "deltaT": 2e-5, "writeInterval": 0.004},
    )
    | write(
        "system/setAlphaFieldDict",
        {
            "field": "alpha.water",
            "type": "cylinder",
            "radius": 0.002,
            "origin": "(0.004 0.004 0)",
            "direction": "(0 0 1)",
        },
    )
    | block_mesh(
        box(
            n=(40, 40, 1),
            dims=(8e-3, 8e-3, 2e-4),
            patches={
                "walls": Patch("xMin", "xMax", "yMin", type="wall"),
                "atmosphere": Patch("yMax"),
                "frontAndBack": Patch("zMin", "zMax", type="empty"),
            },
        )
    )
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

#: A sealed 2-D tank, 1 m x 0.6 m in x-z, 40 x 24 cells, unmeshed, with p levelled to 1 bar at
#: the top. It brakes at 3 m/s^2 in -x from half a time step after the start on.
CLOSED_TANK = (
    _TIGHT_P_RGH
    | DIAGONAL_ALPHA
    | patch(
        "system/fvSolution",
        {"PIMPLE.pRefPoint": "(0.5125 0.0125 0.5625)", "PIMPLE.pRefValue": 1e5},
    )
    | patch("constant/g", value="(0 0 -9.81)")
    | write(
        "constant/frameAcceleration",
        {"acceleration": "table ((0 (0 0 0)) (0.0005 (-3 0 0)) (1 (-3 0 0)))"},
    )
    | write(
        "system/controlDict",
        _FIXED_STEP | {"endTime": 0.2, "deltaT": 0.001, "writeInterval": 0.2},
    )
    | write(
        "system/blockMeshDict",
        box(
            n=(40, 1, 24),
            dims=(1.0, 0.025, 0.6),
            patches={
                "walls": Patch("xMin", "xMax", "zMin", "zMax", type="wall"),
                "frontAndBack": Patch("yMin", "yMax", type="empty"),
            },
        ),
    )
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
