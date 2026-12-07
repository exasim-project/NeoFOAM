# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The multi-region cases the region tests share.

:func:`participants` is a case of one time step that names its regions' solvers,
:func:`decompose` a region's ``decomposeParDict``.
:data:`SPLIT_BLOCKS` is not meshed: its ``system/preprocess.yaml`` blockMeshes two blocks,
cellZones ``left`` and ``right``, and splitMeshRegions makes each a mesh region. Its
two-block ``blockMeshDict`` (no box: two zones) stays committed in ``regions_split_blocks``;
its dictionaries, its ``preprocess.yaml`` and its ``0.orig`` fields are written here.
"""

import shutil
from pathlib import Path

from _templates.control import CONTROL
from _templates.fluid import LAPLACIAN_SCHEMES
from neofoam.fields.bc import EmptyBC, FixedValueBC, GenericBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    CaseDir,
    Dim,
    Pipeline,
    Step,
    empty,
    field,
    from_template,
    write,
)

_HERE = Path(__file__).parent

#: The solver of a heat conduction region's ``T``: PCG to 1e-12.
CONDUCTION_SOLUTION = {
    "solvers": {"T": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-12, "relTol": 0}}
}


def fields_to_0_orig(case: CaseDir) -> None:
    """Move the fields ``field`` wrote to ``0`` to ``0.orig``, which restore0Dir restores."""
    shutil.move(case.path / "0", case.path / "0.orig")


#: Dirichlet-Neumann across the interface patches splitMeshRegions adds, which match:
#: ``left`` (coupledHeatFlux) sends its wall temperature, ``right`` (coupledTemperature) the
#: heat flux into it.
SPLIT_BLOCKS_COUPLING = {
    "exchanges": [
        {
            "name": "interface",
            "ports": {"left": "left_to_right", "right": "right_to_left"},
            "mapping": "nearest-neighbor",
        }
    ],
    "couplings": [
        {
            "name": "coupling",
            "scheme": "serial",
            "maxIterations": 100,
            "exchanges": [
                {"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.5}}
            ],
            "convergence": [
                {"type": "relative", "data": "T", "limit": 1.0e-10},
                {"type": "relative", "data": "q", "limit": 1.0e-10},
            ],
            "wraps": {"left": {"operations": ["solve_T"]}, "right": {"operations": ["solve_T"]}},
        }
    ],
}


#: Two blocks of 4 x 3 cells side by side, ``left`` on x in [0, 1] (400 K at ``hot``), ``right``
#: on [1, 2] (300 K at ``cold``), both at 350 K, their ``T`` on the patches splitMeshRegions
#: adds marked for a Dirichlet-Neumann coupling; two steps of 1e6 s. Its preprocess.yaml is
#: the board_cooling chain without snappyHexMesh.
SPLIT_BLOCKS = (
    from_template(_HERE / "regions_split_blocks")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "multiRun",
            "endTime": 2e6,
            "deltaT": 1e6,
            "writeInterval": 1,
            "writePrecision": 12,
        },
    )
    | write(
        "system/preprocess.yaml",
        {
            "tools": [
                {"tool": "blockMesh"},
                {"tool": "splitMeshRegions", "interfaces": "wall", "depends_on": ["blockMesh"]},
                {"tool": "checkMesh", "depends_on": ["splitMeshRegions"]},
                {"tool": "restore0Dir", "depends_on": ["splitMeshRegions"]},
            ]
        },
    )
    # the times every region steps on; the regions are the mesh regions splitMeshRegions writes
    | write(
        "system/controlDict.yaml",
        {
            "endTime": 2e6,
            "deltaT": 1e6,
            "participants": {"left": "heatConductionNeoN", "right": "heatConductionNeoN"},
        },
    )
    | write("system/coupling.yaml", SPLIT_BLOCKS_COUPLING)
    | write("system/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/fvSolution", {"solvers": {}})
    | write("system/left/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/left/fvSolution", CONDUCTION_SOLUTION)
    | write("system/right/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/right/fvSolution", CONDUCTION_SOLUTION)
    | write("constant/left/thermalProperties", {"rho": 2, "cp": 1, "k": 1, "heatSource": 0})
    | write("constant/right/thermalProperties", {"rho": 0.5, "cp": 1, "k": 3, "heatSource": 0})
    | field(
        "left/T",
        dimensions=Dim.TEMPERATURE,
        internal=350.0,
        bc={
            "hot": FixedValueBC(value=400.0),
            "left_to_right": GenericBC(type="calculated", coupled="coupledHeatFlux", value=350.0),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "right/T",
        dimensions=Dim.TEMPERATURE,
        internal=350.0,
        bc={
            "cold": FixedValueBC(value=300.0),
            "right_to_left": GenericBC(
                type="calculated", coupled="coupledTemperature", value=350.0
            ),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | fields_to_0_orig
)


def participants(entries: dict[str, object]) -> Pipeline:
    """A case of one time step of 1 s whose ``system/controlDict.yaml`` runs ``entries``."""
    return empty() | write(
        "system/controlDict.yaml", {"endTime": 1.0, "deltaT": 1.0, "participants": entries}
    )


def decompose(region: str, parts: int, axis: int = 1) -> Step:
    """Region ``region``'s ``decomposeParDict``: ``parts`` slabs along ``axis`` (0 x, 1 y, 2 z)."""
    n = [1, 1, 1]
    n[axis] = parts
    return write(
        f"system/{region}/decomposeParDict",
        {"numberOfSubdomains": parts, "method": "simple", "coeffs": {"n": "({} {} {})".format(*n)}},
    )
