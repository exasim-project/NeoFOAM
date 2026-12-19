# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The stationary droplet and the closed tank: damBreak's dictionaries on their own meshes.

Also how a NeoN case, or damBreak, is solved on several ranks (:func:`solve_on_ranks`).
"""

import sys

from _templates.control import CONTROL

from neofoam.fields.bc import FixedFluxPressureBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.postprocess import Box
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    CaseDir,
    Dim,
    Patch,
    Pipeline,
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
from ..incompressibleVoF.parallel_helpers import decompose, reconstruct, run_mpi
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
_AT_REST = (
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


def _tank(steps: Pipeline) -> Pipeline:
    return CLOSED_TANK | steps | block_mesh() | _AT_REST


#: The tank as a box and as a parallelogram (top shifted 0.2 m, 18.4 deg non-orthogonal, one
#: non-orthogonal corrector), meshed, with the water at rest.
TANKS: dict[str, Pipeline] = {
    "box": _tank(empty()),
    "skewed": _tank(
        empty()
        | patch(
            "system/blockMeshDict",
            vertices="((0 0 0) (1 0 0) (1 0.025 0) (0 0.025 0)"
            " (0.2 0 0.6) (1.2 0 0.6) (1.2 0.025 0.6) (0.2 0.025 0.6))",
        )
        | patch(
            "system/fvSolution",
            {"PIMPLE.nNonOrthogonalCorrectors": 1, "PIMPLE.pRefPoint": "(0.7 0.0125 0.5625)"},
        )
    ),
}

#: 3x the relL2 against interFoam at the end time, on one rank and on several. Measured:
#: alpha.water 2.7e-6, p_rgh 2.9e-8, p 1.8e-8, U 1.2e-3 (box) and 1.4e-5, 1.2e-7, 9.8e-8,
#: 7.5e-4 (skewed).
TANK_CEILINGS: dict[str, dict[str, float]] = {
    "box": {"alpha.water": 8.1e-6, "p_rgh": 8.7e-8, "p": 5.4e-8, "U": 3.5e-3},
    "skewed": {"alpha.water": 4.1e-5, "p_rgh": 3.5e-7, "p": 3.0e-7, "U": 2.2e-3},
}


def _without_frame_acceleration(case: CaseDir) -> None:
    (case.path / "constant" / "frameAcceleration").unlink()


#: interFoam's inputs for the braking tank: g - a in constant/g, no frame acceleration.
TILTED_G = empty() | patch("constant/g", value="(3 0 -9.81)") | _without_frame_acceleration


_NEON = """
from neofoam.solver.incompressibleVoFNeoN import run

run(["incompressibleVoFNeoN", "-parallel"])
"""


def solve_on_ranks(solver: str, case: CaseDir, ranks: int) -> str:
    """Decompose *case*, run ``interFoam`` or ``incompressibleVoFNeoN``, reconstruct; the log."""
    decompose(case.path)
    command = [solver, "-parallel"] if solver == "interFoam" else [sys.executable, "-c", _NEON]
    # the GPU runs on 2 and 4 ranks share the one device: 410 s for the skewed tank on 4
    log = run_mpi(command, case.path, ranks, timeout=900)
    reconstruct(case.path)
    return log
