# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The dictionaries and cases the mesh-region tests of several areas share.

A case no solver runs needs a ``controlDict``, an ``fvSchemes`` and an ``fvSolution`` to open
its mesh and read its fields: :func:`static_case` writes the three, for the default region or
a named one::

    empty() | static_case() | static_case("solid") | block_mesh(...)

:data:`MESH_REGIONS` is the case whose regions' configs ``io``, ``turbulence`` and
``framework`` load; :data:`FSI_WALL` the fluid-structure case of ``solver/incompressibleFluid``
and ``foam``.
"""

from _templates.control import CONTROL
from _templates.turbulence import LAMINAR
from neofoam.fields.bc import EmptyBC, FixedValueBC, MovingWallVelocityBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    Dim,
    Patch,
    Pipeline,
    box,
    empty,
    field,
    write,
)

#: The ``controlDict`` of a case no solver runs: one step of 1 s, written with 12 digits.
STATIC_CONTROL: dict[str, object] = CONTROL | {
    "application": "none",
    "endTime": 1,
    "deltaT": 1,
    "writeInterval": 1,
    "writePrecision": 12,
}

#: ``fvSchemes`` for a transient Laplacian of a scalar: Euler, Gauss linear, corrected.
LAPLACIAN_SCHEMES: dict[str, object] = {
    "ddtSchemes": {"default": "Euler"},
    "gradSchemes": {"default": "Gauss linear"},
    "divSchemes": {"default": "none"},
    "laplacianSchemes": {"default": "Gauss linear corrected"},
    "interpolationSchemes": {"default": "linear"},
    "snGradSchemes": {"default": "corrected"},
}

#: ``fvSolution`` with one solver: T by PCG with DIC, to 1e-6.
T_SOLUTION: dict[str, object] = {
    "solvers": {"T": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-06, "relTol": 0}}
}


def static_case(region: str = "") -> Pipeline:
    """:data:`LAPLACIAN_SCHEMES` and :data:`T_SOLUTION` of *region* (the default region
    without), and the case's :data:`STATIC_CONTROL` with the default region."""
    system = f"system/{region}/" if region else "system/"
    pipeline = (
        empty()
        | write(f"{system}fvSchemes", LAPLACIAN_SCHEMES)
        | write(f"{system}fvSolution", T_SOLUTION)
    )
    return pipeline if region else pipeline | write("system/controlDict", STATIC_CONTROL)


#: Two mesh regions that differ in every file, none meshed: the default region laminar with
#: setFields T 300, the region solid k-epsilon with T 320 and a controlDict of its own that
#: ends at 99, not at the case's 7 (a region reads the case's).
MESH_REGIONS = (
    empty()
    | write(
        "system/controlDict",
        CONTROL
        | {"application": "incompressibleFluidNeoN", "endTime": 7, "deltaT": 1, "writeInterval": 1},
    )
    | write("system/solid/controlDict", {"endTime": 99, "deltaT": 1})
    | LAMINAR
    | write(
        "constant/solid/turbulenceProperties",
        {"simulationType": "RAS", "RAS": {"RASModel": "kEpsilon", "turbulence": "on"}},
    )
    | write("system/setFields.yaml", {"defaults": {"T": 300}})
    | write("system/solid/setFields.yaml", {"defaults": {"T": 320}})
)


#: The FSI fluid: the unit square in 4 x 4 cells, one cell (1 m) thick, all sides walls.
_FSI_SQUARE = box(
    n=(4, 4, 1),
    dims=(1.0, 1.0, 1.0),
    patches={
        "bottom": Patch("yMin", type="wall"),
        "top": Patch("yMax", type="wall"),
        "sides": Patch("xMin", "xMax", type="wall"),
        "frontAndBack": Patch("zMin", "zMax", type="empty"),
    },
)

#: The FSI fluid's simple shear U = (y, 0, 0) at its cell centres, x fastest.
_SHEAR = [(0.125 + 0.25 * (cell // 4), 0.0, 0.0) for cell in range(16)]

#: The FSI fluid's PIMPLE: one outer corrector, two pressure correctors, the moving mesh's
#: flux corrected (``correctPhi``).
_FSI_PIMPLE = {
    "nOuterCorrectors": 1,
    "nCorrectors": 2,
    "nNonOrthogonalCorrectors": 0,
    "correctPhi": "yes",
    "momentumPredictor": "yes",
}
#: every FSI fluid solve, to 1e-12: p, pcorr and cellDisplacement by PCG, U by PBiCGStab
_FSI_SOLVERS = {
    f"{name}{final}": {
        "solver": "PBiCGStab" if name == "U" else "PCG",
        "preconditioner": "DILU" if name == "U" else "DIC",
        "tolerance": 1e-12,
        "relTol": 0,
    }
    for name in ("p", "pcorr", "cellDisplacement", "U")
    for final in ("", "Final")
}


def fsi_coupling(max_iterations: int = 5) -> dict[str, object]:
    """The FSI case's ``system/coupling.yaml``, up to *max_iterations* passes per time step.

    The fluid's ``bottom`` (``0/fluid/pointDisplacement``: ``coupled coupledDisplacement``)
    and the wall's port ``bottom``: the fluid receives the wall's displacement at its patch
    points and sends its traction at its face centres. Implicit, the fluid first, no
    acceleration; the traction converges once a pass repeats the one before.
    """
    loop = {
        "name": "fsi",
        "scheme": "serial",
        "maxIterations": max_iterations,
        "exchanges": [{"name": "wall"}],
        "convergence": [{"type": "relative", "data": "traction", "limit": 1.0e-12}],
        "wraps": {"fluid": {"operations": ["inner_loop"]}, "wall": {"operations": ["move_wall"]}},
    }
    wall = {
        "name": "wall",
        "ports": {"fluid": "bottom", "wall": "bottom"},
        "mapping": "nearest-neighbor",
    }
    return {"exchanges": [wall], "couplings": [loop]}


#: Two time steps of the fluid (region ``fluid/``, :data:`_FSI_SQUARE`, a displacementLaplacian
#: moving mesh, ``U = (y, 0, 0)``, ``p = 2``, ``nu = 0.1``, ``rho = 2`` turning the kinematic
#: pressure and stress into the traction on the wall) coupled (:func:`fsi_coupling`) to the
#: test-only ``wallMotion`` (region ``wall/``: ``D = (0, 0.02 sin(pi x), 0)`` at its 9 points
#: x = 0, 1/8, ..., 1 on y = 0, its "faces" their midpoints) at its ``bottom``. The ``sides``
#: are open: the flow leaves and enters where the moving wall pushes it.
FSI_WALL = (
    empty()
    | write(
        "system/controlDict.yaml",
        {
            "endTime": 0.02,
            "deltaT": 0.01,
            "writeControl": "timeStep",
            "writeInterval": 1,
            "participants": {"fluid": "incompressibleFluid", "wall": "wallMotion"},
        },
    )
    | write("system/coupling.yaml", fsi_coupling())
    | write("constant/wall/wall.yaml", {"amplitude": 0.02, "points": 9})
    | write(
        "constant/fluid/dynamicMeshDict",
        {
            "dynamicFvMesh": "dynamicMotionSolverFvMesh",
            "motionSolverLibs": "(fvMotionSolvers)",
            "motionSolver": "displacementLaplacian",
            "displacementLaplacianCoeffs": {"diffusivity": "uniform"},
        },
    )
    | write(
        "constant/fluid/transportProperties",
        {"transportModel": "Newtonian", "nu": "[0 2 -1 0 0 0 0] 0.1", "rho": 2},
    )
    | write(
        "system/fluid/fvSchemes",
        LAPLACIAN_SCHEMES
        | {
            "divSchemes": {
                "default": "none",
                "div(phi,U)": "bounded Gauss upwind",
                "div((nuEff*dev2(T(grad(U)))))": "Gauss linear",
            }
        },
    )
    | write("system/fluid/fvSolution", {"solvers": _FSI_SOLVERS, "PIMPLE": _FSI_PIMPLE})
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "multiRun",
            "endTime": 0.02,
            "deltaT": 0.01,
            "writeInterval": 1,
            "writePrecision": 12,
            "adjustTimeStep": False,
        },
    )
    | write("constant/fluid/turbulenceProperties", {"simulationType": "laminar"})
    | write("system/fluid/blockMeshDict", _FSI_SQUARE)
    | field(
        "fluid/U",
        dimensions=Dim.VELOCITY,
        internal=_SHEAR,
        bc={
            "bottom": MovingWallVelocityBC(value=(0.0, 0.0, 0.0)),
            "top": FixedValueBC(value=(1.0, 0.0, 0.0)),
            "sides": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "fluid/p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=2.0,
        bc={
            "bottom": ZeroGradientBC(),
            "top": ZeroGradientBC(),
            "sides": FixedValueBC(value=2.0),
            "frontAndBack": EmptyBC(),
        },
    )
    # field() writes only volume and surface fields, not a point field
    | write(
        "0/fluid/pointDisplacement",
        {
            "FoamFile": {
                "version": 2.0,
                "format": "ascii",
                "class": "pointVectorField",
                "object": "pointDisplacement",
            },
            "dimensions": "[0 1 0 0 0 0 0]",
            "internalField": "uniform (0 0 0)",
            "boundaryField": {
                # moved by the wall region's displacement (system/coupling.yaml)
                "bottom": {
                    "type": "fixedValue",
                    "coupled": "coupledDisplacement",
                    "value": "uniform (0 0 0)",
                },
                "top": {"type": "fixedValue", "value": "uniform (0 0 0)"},
                "sides": {"type": "fixedValue", "value": "uniform (0 0 0)"},
                "frontAndBack": {"type": "empty"},
            },
        },
    )
)
