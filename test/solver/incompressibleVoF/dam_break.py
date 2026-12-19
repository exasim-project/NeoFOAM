# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The damBreak case the VoF solver comparisons run, meshed, set and run to 0.05 s."""

from pathlib import Path

import numpy as np
from _helpers import run_utility
from _templates.control import CONTROL, run_for

from neofoam.fields.bc import (
    FixedFluxPressureBC,
    GenericBC,
    InletOutletBC,
    NoSlipBC,
    PressureInletOutletVelocityBC,
    ZeroGradientBC,
)
from neofoam.postprocess import Box
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Step,
    block_mesh,
    field,
    from_template,
    patch,
    set_regions,
    write,
)

from ..incompressibleFluid.comparison_helpers import (
    FieldLimits,
    get_time_directories,
    read_internal_fields,
)

#: The water column: the tutorial's ``setFieldsDict`` box.
_WATER_COLUMN = Box(min=(0.0, 0.0, -1.0), max=(0.1461, 0.292, 1.0))

#: ``cases/damBreak``, the interFoam tutorial with its macros spelled out and its controlDict
#: (without the sampling function object), run to 0.05 s: about seven adaptive steps of the
#: collapsing column, written once at the end. Unmeshed, for a test that reads its
#: dictionaries only.
DAM_BREAK_DICTS = (
    from_template(Path(__file__).parent / "cases" / "damBreak")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "interFoam",
            "deltaT": 0.001,
            "runTimeModifiable": True,
            "adjustTimeStep": True,
            "maxCo": 1,
            "maxAlphaCo": 1,
            "maxDeltaT": 1,
        },
    )
    | run_for(0.05)
)

#: :data:`DAM_BREAK_DICTS` meshed. Its fields are the tutorial's ``0.orig``, the water column
#: set as its ``setFieldsDict`` does.
DAM_BREAK = (
    DAM_BREAK_DICTS
    | block_mesh()
    | field(
        "alpha.water",
        dimensions=Dim.NONE,
        internal=set_regions(0.0, (_WATER_COLUMN, 1.0)),
        bc={
            ALL_PATCHES: ZeroGradientBC(),
            "atmosphere": InletOutletBC(inletValue=0.0, value=0.0),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={
            ALL_PATCHES: NoSlipBC(),
            "atmosphere": PressureInletOutletVelocityBC(value=(0.0, 0.0, 0.0)),
        },
    )
    | field(
        "p_rgh",
        dimensions=Dim(mass=1, length=-1, time=-2),
        internal=0.0,
        bc={
            ALL_PATCHES: FixedFluxPressureBC(value=0.0),
            "atmosphere": GenericBC(type="totalPressure", p0=0.0),
        },
    )
)

#: The limits every comparison holds. ``alpha.water`` lies in [0, 1], so its limit is absolute.
LIMITS: FieldLimits = {
    "alpha.water": {"atol": 1e-8},
    "U": {"range": 1e-8},
    "p_rgh": {"range": 1e-8},
}

#: Geometric VoF (interIsoFoam): ``tutorials/damBreak_isoAdvector``'s alpha solver dict.
ISO_ADVECTOR = patch(
    "system/fvSolution",
    {
        "advectionScheme": "isoAdvector",
        'solvers."alpha.water.*"': {
            "isoFaceTol": 1e-6,
            "surfCellTol": 1e-6,
            "nAlphaBounds": 3,
            "snapTol": 1e-12,
            "clip": True,
            "reconstructionScheme": "isoAlpha",
            "nAlphaSubCycles": 1,
            # Unused by isoAdvector, but interfaceProperties reads it.
            "cAlpha": 1,
        },
    },
)


def alpha_controls(**controls: object) -> Step:
    """Set *controls* in the ``"alpha.water.*"`` solver dict of ``system/fvSolution``."""
    return patch(
        "system/fvSolution",
        {f'solvers."alpha.water.*".{key}': value for key, value in controls.items()},
    )


def assert_water_volume_conserved(case: Path, context: str = "") -> None:
    """``sum(alpha.water * V)`` stays at its start value; 1e-6 relative (measured: 2e-7)."""
    run_utility("postProcess", case, "-func", "writeCellVolumes")

    volumes = []
    for time in (get_time_directories(case)[0], get_time_directories(case)[-1]):
        fields = read_internal_fields(case, time, ["alpha.water", "V"])
        volumes.append(np.sum(fields["alpha.water"] * fields["V"]))
    np.testing.assert_allclose(
        volumes[1], volumes[0], rtol=1e-6, err_msg=f"{context} water volume changed"
    )
