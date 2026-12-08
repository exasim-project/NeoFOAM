# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The damBreak case the VoF solver comparisons run, meshed, set and run to 0.05 s."""

from pathlib import Path

from _templates.control import CONTROL, run_for

from neofoam.tooling.casebuild import Step, block_mesh, from_template, patch, set_fields, write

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

#: The fields every comparison checks.
FIELDS = ("alpha.water", "U", "p_rgh")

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
