# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The heatConductionNeoN cases of ``test/solver/heatConductionNeoN``.

:data:`COUPLED_BLOCKS` is the ``coupledBlocks`` tutorial: two solid blocks, ``left`` and
``right``, coupled through ``multiRun``; the tests lay their variants over it with ``patch``,
``write`` and ``field`` steps (two of them :data:`UNCOUPLED_RIGHT`). :data:`BAR` is a
one-region bar. None is meshed: the tests run ``blockMesh`` on the mesh regions they use
(``solver/heatConductionNeoN/_runs.py::build_meshed``). A region's ``fvSchemes`` and
``fvSolution`` are written from ``fluid.LAPLACIAN_SCHEMES`` and
``regions.CONDUCTION_SOLUTION``, its ``thermalProperties`` from :func:`thermal_properties`;
a coupled interface patch is :func:`coupled`.
"""

from pathlib import Path

import numpy as np

from _templates.control import CONTROL
from _templates.fluid import LAPLACIAN_SCHEMES
from _templates.regions import CONDUCTION_SOLUTION
from neofoam.fields.bc import CalculatedBC, EmptyBC, FixedValueBC, GenericBC, ZeroGradientBC
from neofoam.tooling.casebuild import Dim, Patch, box, empty, field, from_template, write

#: Two solid blocks coupled Dirichlet-Neumann: ``left`` on [0, 1] (4 x 3 cells), ``right``
#: on [1, 2] (6 x 5 cells), 350 K at the start; see ``test_coupled_blocks``.
COUPLED_BLOCKS = from_template(
    Path(__file__).parents[2] / "tutorials" / "heatConductionNeoN" / "coupledBlocks"
)


def thermal_properties(
    *, rho: float = 1, cp: float = 1, k: float = 1, heat_source: float = 0
) -> dict[str, float]:
    """A region's ``thermalProperties``."""
    return {"rho": rho, "cp": cp, "k": k, "heatSource": heat_source}


def coupled(condition: str, value: float | str) -> GenericBC:
    """An interface patch the coupling condition *condition* sets, *value* at the start."""
    return GenericBC(type="calculated", coupled=condition, value=value)


#: The bar on [0, 1] in 8 cells, 400 K at x = 0, 300 K at x = 1, adiabatic walls, ``k = 1``,
#: 50 implicit Euler steps of 1e-3 s; see ``test_bar_decay``.
BAR = (
    empty()
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "heatConductionNeoN",
            "endTime": 0.05,
            "deltaT": 0.001,
            "writeInterval": 50,
            "writePrecision": 12,
        },
    )
    | write(
        "system/blockMeshDict",
        box(
            n=(8, 1, 1),
            dims=(1.0, 1.0, 0.1),
            patches={
                "left": Patch("xMin"),
                "right": Patch("xMax"),
                "walls": Patch("yMin", "yMax", type="wall"),
                "frontAndBack": Patch("zMin", "zMax", type="empty"),
            },
        ),
    )
    | write("system/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/fvSolution", CONDUCTION_SOLUTION)
    | write("constant/thermalProperties", thermal_properties())
    | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        # 400 - 100 x + 50 sin(pi x) at the cell centres, to 12 digits
        internal=np.array(
            [
                403.504516101,
                409.028511651,
                410.323480615,
                405.28926402,
                392.78926402,
                372.823480615,
                346.528511651,
                316.004516101,
            ]
        ),
        bc={
            "left": FixedValueBC(value=400.0),
            "right": FixedValueBC(value=300.0),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
)


#: The tutorial's ``right`` block uncoupled: its ``interface`` a plain ``calculated`` patch, so
#: the region runs alone; see ``test_neon_face_order``.
UNCOUPLED_RIGHT = COUPLED_BLOCKS | field("right/T", bc={"interface": CalculatedBC(value=350.0)})
