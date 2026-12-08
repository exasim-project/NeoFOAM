# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The damBreak case the VoF solver comparisons run, meshed, set and run to 0.05 s."""

import subprocess
from pathlib import Path

import numpy as np
from _templates.control import CONTROL, run_for

from neofoam.tooling.casebuild import Step, block_mesh, from_template, patch, set_fields, write

from ..incompressibleFluid.comparison_helpers import (
    FieldLimits,
    get_time_directories,
    read_internal_fields,
)

#: ``cases/damBreak``, the interFoam tutorial with its macros spelled out and its controlDict
#: (without the sampling function object), run to 0.05 s: about seven adaptive steps of the
#: collapsing column, written once at the end.
DAM_BREAK = (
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
    | block_mesh()
    | set_fields()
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
    result = subprocess.run(
        ["postProcess", "-func", "writeCellVolumes", "-case", str(case)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"writeCellVolumes failed: {result.stderr}"

    volumes = []
    for time in (get_time_directories(case)[0], get_time_directories(case)[-1]):
        fields = read_internal_fields(case, time, ["alpha.water", "V"])
        volumes.append(np.sum(fields["alpha.water"] * fields["V"]))
    np.testing.assert_allclose(
        volumes[1], volumes[0], rtol=1e-6, err_msg=f"{context} water volume changed"
    )
