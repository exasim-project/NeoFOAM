# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Templates of the NeoN fluid's buoyancy and mesh-region tests, named for the case they hold.

``used by`` names the folders under ``test/solver/`` whose tests build from it:

===============  ==========================  ==============  =======================
template         mesh (cells)                regions         used by
===============  ==========================  ==============  =======================
STILL_AIR_LAYER  box 1 x 10 x 1              default         incompressibleFluidNeoN
BUOYANT_CHT      box 20 x 10 x 1 (fluid),    fluid, solid    incompressibleFluidNeoN
                 committed 2 x 10 x 4
                 (solid)
BUOYANT_REGION   box 4 x 1 x 1 (default),    default, fluid  incompressibleFluidNeoN,
                 box 1 x 3 x 1 (fluid)                       multiRun
===============  ==========================  ==============  =======================

The air of the first two is one region's files, :func:`_air`: ``incompressibleFluidNeoN``
with the Boussinesq model, laminar, every solve to 1e-12; the still layer holds it as the case,
the CHT case as its region ``fluid``. The plate's two-block mesh (its ``heater`` under the left
half) stays a committed ``blockMeshDict`` (``neon_fluid_buoyant_cht``). None is meshed: the
tests run ``blockMesh`` per region.
"""

from pathlib import Path

import numpy as np

from _templates.control import CONTROL
from _templates.fluid import LAPLACIAN_SCHEMES
from _templates.heat import coupled, thermal_properties
from _templates.meshes import closed_box
from _templates.regions import CONDUCTION_SOLUTION
from neofoam.fields.bc import (
    AlphatWallFunctionBC,
    CalculatedBC,
    EmptyBC,
    FixedFluxPressureBC,
    FixedValueBC,
    NoSlipBC,
    ZeroGradientBC,
)
from neofoam.fields.value_types import to_nonuniform_literal
from neofoam.tooling.casebuild import (
    BoxMesh,
    Dim,
    Patch,
    Pipeline,
    box,
    empty,
    field,
    from_template,
    write,
)

_HERE = Path(__file__).parent

#: The dimensions of ``alphat`` and ``nut``.
_KINEMATIC_VISCOSITY = Dim(length=2, time=-1)

#: Every linear solve converges to round-off.
_CONVERGED = {
    "solver": "PCG",
    "preconditioner": "diagonal",
    "tolerance": 1e-12,
    "relTol": 0,
    "maxIter": 5000,
}
_CONVERGED_ASYMMETRIC = _CONVERGED | {"solver": "PBiCGStab"}

#: Gravity along -y.
_GRAVITY = {
    "FoamFile": {
        "version": 2.0,
        "format": "ascii",
        "class": "uniformDimensionedVectorField",
        "object": "g",
    },
    "dimensions": "[0 1 -2 0 0 0 0]",
    "value": "(0 -9.81 0)",
}

_PIMPLE = {
    "momentumPredictor": True,
    "nOuterCorrectors": 1,
    "nCorrectors": 2,
    "nNonOrthogonalCorrectors": 0,
    "pRefCell": 0,
    "pRefValue": 0,
}


def _schemes(div: dict[str, str]) -> dict[str, object]:
    """Euler, linear and uncorrected schemes with the convection terms *div*."""
    return {
        "ddtSchemes": {"default": "Euler"},
        "gradSchemes": {"default": "Gauss linear"},
        "divSchemes": {
            "default": "none",
            **div,
            "div((nuEff*dev2(T(grad(U)))))": "Gauss linear",
        },
        "laplacianSchemes": {"default": "Gauss linear uncorrected"},
        "interpolationSchemes": {"default": "linear"},
        "snGradSchemes": {"default": "uncorrected"},
    }


def _solution(pressure: str, fields: tuple[str, ...]) -> dict[str, object]:
    """The converged solvers of *pressure* and *fields* (and their finals) and PIMPLE."""
    solvers = {pressure: _CONVERGED, f"{pressure}Final": _CONVERGED}
    for name in fields:
        solvers |= {name: _CONVERGED_ASYMMETRIC, f"{name}Final": _CONVERGED_ASYMMETRIC}
    return {"solvers": solvers, "PIMPLE": _PIMPLE}


#: The default region: laminar, no buoyancy, p and U only.
_REGION0 = (
    empty()
    | write("constant/transportProperties", {"transportModel": "Newtonian", "nu": 1e-05})
    | write("constant/turbulenceProperties", {"simulationType": "laminar"})
    | write("system/fvSchemes", _schemes({"div(phi,U)": "Gauss upwind"}))
    | write("system/fvSolution", _solution("p", ("U",)))
)

#: The region ``fluid``: laminar Boussinesq, gravity along -y.
_FLUID = (
    empty()
    | write("constant/fluid/g", _GRAVITY)
    | write(
        "constant/fluid/transportProperties",
        {
            "transportModel": "Newtonian",
            "nu": 1e-05,
            "beta": 3e-03,
            "TRef": 300,
            "Pr": 0.7,
            "Prt": 0.85,
        },
    )
    | write("constant/fluid/turbulenceProperties", {"simulationType": "laminar"})
    | write(
        "system/fluid/fvSchemes",
        _schemes({"div(phi,U)": "Gauss upwind", "div(phi,T)": "Gauss upwind"}),
    )
    | write(
        "system/fluid/fvSolution",
        _solution("p_rgh", ("U", "T"))
        | {
            "relaxationFactors": {"equations": {name: 1 for name in ("U", "T", "UFinal", "TFinal")}}
        },
    )
)


def _air(region: str) -> Pipeline:
    """The Boussinesq air's ``constant/`` and ``system/`` files in *region* (or ``""``)."""
    return (
        empty()
        | write(f"constant/{region}g", _GRAVITY)
        | write(
            f"constant/{region}transportProperties",
            {
                "transportModel": "Newtonian",
                "nu": 1e-3,
                "beta": 3.3333333e-3,  # 1/T of the perfect gas at 300 K
                "TRef": 300,
                "Pr": 0.7,
                "Prt": 0.85,
                "rho": 1,
                "cp": 1000,
            },
        )
        | write(f"constant/{region}turbulenceProperties", {"simulationType": "laminar"})
        | write(
            f"system/{region}fvSchemes",
            _schemes({"div(phi,U)": "Gauss upwind", "div(phi,T)": "Gauss upwind"}),
        )
        | write(f"system/{region}fvSolution", _solution("p_rgh", ("U", "T")))
    )


#: The ``controlDict`` entries of the cases here, which write 15 digits and no more.
_CONTROL = CONTROL | {"writePrecision": 15, "adjustTimeStep": False}


def _closed_air_box(
    n: tuple[int, int, int], dims: tuple[float, float, float], bottom: str
) -> BoxMesh:
    """A 2D box of air: walls *bottom* (y = 0), ``ceiling`` and ``sides``, empty front and back."""
    return box(
        n=n,
        dims=dims,
        patches={
            bottom: Patch("yMin", type="wall"),
            "ceiling": Patch("yMax", type="wall"),
            "sides": Patch("xMin", "xMax", type="wall"),
            "frontAndBack": Patch("zMin", "zMax", type="empty"),
        },
    )


def _air_at_rest(region: str, bottom: str) -> Pipeline:
    """The air's ``0/`` but ``T`` in *region* (``""`` or ``"fluid/"``): at rest, closed by walls."""
    walls = (bottom, "ceiling", "sides")
    empty_sides = {"frontAndBack": EmptyBC()}
    calculated = {**dict.fromkeys(walls, CalculatedBC(value=0.0)), **empty_sides}
    return (
        empty()
        | field(f"{region}alphat", dimensions=_KINEMATIC_VISCOSITY, internal=0.0, bc=calculated)
        | field(f"{region}nut", dimensions=_KINEMATIC_VISCOSITY, internal=0.0, bc=calculated)
        | field(f"{region}p", dimensions=Dim.PRESSURE_KINEMATIC, internal=0.0, bc=calculated)
        | field(
            f"{region}p_rgh",
            dimensions=Dim.PRESSURE_KINEMATIC,
            internal=0.0,
            bc={**dict.fromkeys(walls, FixedFluxPressureBC(rho="rhok", value=0.0)), **empty_sides},
        )
        | field(
            f"{region}U",
            dimensions=Dim.VELOCITY,
            internal=(0.0, 0.0, 0.0),
            bc={**dict.fromkeys(walls, NoSlipBC()), **empty_sides},
        )
    )


#: A still air layer, 1 m high and 0.1 x 0.1 m in section (one column of 10 cells, so no flow
#: can develop and the air conducts), between a floor at 300 K and a ceiling at 310 K: warm
#: above cold, stable. Two steps of 1e8 s, each long against the diffusion time (700 s), so
#: each is the steady profile.
STILL_AIR_LAYER = (
    _air("")
    | write(
        "system/controlDict",
        _CONTROL
        | {
            "application": "incompressibleFluidNeoN",
            "endTime": 2e8,
            "deltaT": 1e8,
            "writeInterval": 1,
        },
    )
    | write("system/blockMeshDict", _closed_air_box((1, 10, 1), (0.1, 1.0, 0.1), "floor"))
    | _air_at_rest("", "floor")
    | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={
            "floor": FixedValueBC(value=300.0),
            "ceiling": FixedValueBC(value=310.0),
            "sides": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
)

#: The CHT interface: the fluid's ``interface`` and the plate's ``top``, 20 faces each that
#: match, so nearest-neighbor maps them one to one.
CHT_EXCHANGES = [
    {
        "name": "interface",
        "ports": {"fluid": "interface", "solid": "top"},
        "mapping": "nearest-neighbor",
    }
]

#: Dirichlet-Neumann at y = 0: the fluid's interface (``coupledTemperature``) takes the plate's
#: wall temperature, the plate's top (``coupledHeatFlux``) the fluid's heat flux. The loop wraps
#: the fluid's PIMPLE loop (``T`` drives the flow) and the plate's ``solve_T``. Per face the
#: plate conducts 140 times better than the air (k/delta: 8000 against 57 W/(m^2 K)), so each
#: iteration contracts the error about that much: no acceleration.
CHT_LOOP = {
    "name": "cht",
    "scheme": "serial",
    "maxIterations": 30,
    "exchanges": ["interface"],
    "convergence": [
        {"type": "relative", "data": "T", "limit": 1.0e-10},
        {"type": "relative", "data": "q", "limit": 1.0e-10},
    ],
    "wraps": {"fluid": {"operations": ["inner_loop"]}, "solid": {"operations": ["solve_T"]}},
}

#: The plate's temperature: its left half (x < 0.5, the first block) at the heater's 320 K, the
#: right at 300 K; per cell (10 x 4 a block) and per face of ``top`` (10 a block).
_PLATE_T = np.repeat([320.0, 300.0], 40)
PLATE_TOP_T = to_nonuniform_literal(np.repeat([320.0, 300.0], 10).tolist())

#: Buoyant conjugate heat transfer (``multiRun``): the air of :func:`_air` as region
#: ``fluid`` in a 1 x 0.5 m box, 20 x 10 cells, over a 1 x 0.1 m plate (region ``solid``,
#: ``heatConductionNeoN``, 20 x 4 cells) whose left half starts at, and is held from below at,
#: 320 K; the rest is at 300 K. Coupled by :data:`CHT_LOOP` through :data:`CHT_EXCHANGES`; five
#: steps of 0.1 s.
BUOYANT_CHT = (
    from_template(_HERE / "neon_fluid_buoyant_cht")
    | _air("fluid/")
    | write("system/solid/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/solid/fvSolution", CONDUCTION_SOLUTION)
    | write("constant/solid/thermalProperties", thermal_properties(rho=100, cp=1000, k=100))
    | write(
        "system/controlDict",
        _CONTROL | {"application": "multiRun", "endTime": 0.5, "deltaT": 0.1, "writeInterval": 5},
    )
    | write(
        "system/controlDict.yaml",
        {
            "endTime": 0.5,
            "deltaT": 0.1,
            "writeControl": "timeStep",
            "writeInterval": 5,
            "participants": {"fluid": "incompressibleFluidNeoN", "solid": "heatConductionNeoN"},
        },
    )
    | write("system/coupling.yaml", {"exchanges": CHT_EXCHANGES, "couplings": [CHT_LOOP]})
    | write(
        "system/fluid/blockMeshDict", _closed_air_box((20, 10, 1), (1.0, 0.5, 0.1), "interface")
    )
    | _air_at_rest("fluid/", "interface")
    | field(
        "fluid/T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={
            "interface": coupled("coupledTemperature", 300.0),
            "ceiling": FixedValueBC(value=300.0),
            "sides": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "solid/T",
        dimensions=Dim.TEMPERATURE,
        internal=_PLATE_T,
        bc={
            "top": coupled("coupledHeatFlux", PLATE_TOP_T),
            "heater": FixedValueBC(value=320.0),
            "bottom": FixedValueBC(value=300.0),
            "sides": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
)


#: Two closed boxes at rest in OpenFOAM's multi-region layout, one step of 1 s. The default
#: region is a line of 4 unit cells along x without buoyancy. The region ``fluid`` is a column of
#: 3 unit cells along gravity's axis, ``g = (0 -9.81 0)``, with the Boussinesq model
#: (``beta 3e-3``, ``TRef 300``) and ``T``, ``p_rgh`` and their solver settings and schemes, which
#: the default region lacks; its ``T`` is a uniform 310 K.
BUOYANT_REGION = (
    _REGION0
    | _FLUID
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "incompressibleFluidNeoN",
            "endTime": 1,
            "deltaT": 1,
            "writeInterval": 1,
            "writePrecision": 12,
        },
    )
    | write("system/blockMeshDict", closed_box((4, 1, 1)))
    | write("system/fluid/blockMeshDict", closed_box((1, 3, 1)))
    | field("p", dimensions=Dim.PRESSURE_KINEMATIC, internal=0.0, bc={"walls": ZeroGradientBC()})
    | field("U", dimensions=Dim.VELOCITY, internal=(0.0, 0.0, 0.0), bc={"walls": NoSlipBC()})
    | field(
        "fluid/alphat",
        dimensions=_KINEMATIC_VISCOSITY,
        internal=0.0,
        bc={
            "walls": AlphatWallFunctionBC(type="alphatJayatillekeWallFunction", Prt=0.85, value=0.0)
        },
    )
    | field(
        "fluid/p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={"walls": CalculatedBC(value=0.0)},
    )
    | field(
        "fluid/p_rgh",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={"walls": FixedFluxPressureBC(rho="rhok", value=0.0)},
    )
    | field("fluid/T", dimensions=Dim.TEMPERATURE, internal=310.0, bc={"walls": ZeroGradientBC()})
    | field("fluid/U", dimensions=Dim.VELOCITY, internal=(0.0, 0.0, 0.0), bc={"walls": NoSlipBC()})
)
