# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The potentialFoam cases, built with casebuild from their committed meshes.

``potential_channel`` and ``potential_regions`` commit only their multi-block
``blockMeshDict``; their dictionaries, fields and ``preprocess.yaml`` are written here.
"""

from pathlib import Path
from typing import Any

from _templates.fluid import LAPLACIAN_SCHEMES, STATIC_CONTROL
from _templates.regions import fields_to_0_orig

from neofoam.fields.bc import EmptyBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.tooling.casebuild import Dim, Pipeline, Step, field, from_template, write

CASES = Path(__file__).parent / "cases"

#: potentialFoam's run: one step, its fields written with 12 digits.
_CONTROL = STATIC_CONTROL | {"application": "potentialFoam"}

#: potentialFoam's schemes: steady, the Phi Laplacian corrected.
_POTENTIAL_SCHEMES = LAPLACIAN_SCHEMES | {"ddtSchemes": {"default": "steadyState"}}

#: potentialFoam's solver and its three non-orthogonal correctors. The preconditioner is
#: diagonal, not DIC: the NeoN backend maps DIC to Ginkgo's Ic, which fails on the negative
#: diagonal of the Phi Laplacian.
_POTENTIAL_SOLUTION = {
    "solvers": {
        "Phi": {"solver": "PCG", "preconditioner": "diagonal", "tolerance": 1e-12, "relTol": 0}
    },
    "potentialFlow": {"nNonOrthogonalCorrectors": 3},
}

#: The ``fvSolution`` of a default region that solves nothing.
_NO_SOLVER: dict[str, object] = {"solvers": {}}


#: The three-block channel (8 x 8 cells each, the last two narrowing): potentialFoam on p_rgh,
#: inflow at 1 m/s.
POTENTIAL_CHANNEL = (
    from_template(CASES / "potential_channel")
    | write("system/controlDict", _CONTROL)
    | write("system/fvSchemes", _POTENTIAL_SCHEMES)
    | write("system/fvSolution", _POTENTIAL_SOLUTION)
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "inlet": FixedValueBC(value=0.0),
            "outlet": ZeroGradientBC(),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "p_rgh",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.0),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={
            "inlet": FixedValueBC(value=(1.0, 0.0, 0.0)),
            "outlet": ZeroGradientBC(),
            "walls": NoSlipBC(),
            "frontAndBack": EmptyBC(),
        },
    )
)

#: Two blocks, the cellZones ``solid`` and ``air``, split into the regions of the same names:
#: potentialFoam on the air's p_rgh; their start fields in ``0.orig``.
POTENTIAL_REGIONS = (
    from_template(CASES / "potential_regions")
    | write("system/controlDict", _CONTROL)
    | write("system/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/fvSolution", _NO_SOLVER)
    | write("system/air/fvSchemes", _POTENTIAL_SCHEMES)
    | write("system/air/fvSolution", _POTENTIAL_SOLUTION)
    | field(
        "air/p_rgh",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.0),
            "walls": ZeroGradientBC(),
            "air_to_solid": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "air/U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={
            "inlet": FixedValueBC(value=(1.0, 0.0, 0.0)),
            "outlet": ZeroGradientBC(),
            "walls": NoSlipBC(),
            "air_to_solid": NoSlipBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "solid/T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={
            "solidWalls": ZeroGradientBC(),
            "solid_to_air": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | fields_to_0_orig
)

#: The meshing tools that run before potentialFoam, in order.
MESHING: dict[str, tuple[dict[str, Any], ...]] = {
    "potential_channel": ({"tool": "blockMesh"},),
    "potential_regions": (
        {"tool": "blockMesh"},
        {"tool": "splitMeshRegions"},
        {"tool": "restore0Dir"},
    ),
}

#: Each case's potentialFoam entry: ``potentialFoam [-region air] -pName p_rgh -writephi``.
POTENTIAL_FOAM: dict[str, dict[str, Any]] = {
    "potential_channel": {"tool": "potentialFoam", "pName": "p_rgh", "writephi": True},
    "potential_regions": {
        "tool": "potentialFoam",
        "regions": ["air"],
        "pName": "p_rgh",
        "writephi": True,
    },
}

_PIPELINES = {
    "potential_channel": POTENTIAL_CHANNEL,
    "potential_regions": POTENTIAL_REGIONS,
}


def preprocess(*tools: dict[str, Any]) -> Step:
    """The ``system/preprocess.yaml`` that runs *tools* one after the other."""
    chained = [tools[0]] + [
        {**tool, "depends_on": [before["tool"]]} for before, tool in zip(tools, tools[1:])
    ]
    return write("system/preprocess.yaml", {"tools": chained})


def potential_case(name: str, **options: Any) -> Pipeline:
    """The case ``name`` meshed, then potentialFoam with *options* over the case's own."""
    return _PIPELINES[name] | preprocess(*MESHING[name], POTENTIAL_FOAM[name] | options)


def meshing_case(name: str) -> Pipeline:
    """The case ``name`` with only its meshing tools, for the potentialFoam binary to follow."""
    return _PIPELINES[name] | preprocess(*MESHING[name])
