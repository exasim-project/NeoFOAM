# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The stationary droplet: damBreak's dictionaries on a mesh and fields of its own."""

from _templates.control import CONTROL

from neofoam.fields.bc import FixedFluxPressureBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Patch,
    block_mesh,
    box,
    field,
    patch,
    run,
    write,
)

from ..incompressibleVoF.dam_break import DAM_BREAK_DICTS
from .dam_break import DIAGONAL_P_RGH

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
