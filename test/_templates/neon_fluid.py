"""Templates of the NeoN fluid's buoyancy and mesh-region tests, named for the case they hold.

``used by`` names the folders under ``test/solver/`` whose tests build from it:

===============  ==========================  ==============  =======================
template         mesh (cells)                regions         used by
===============  ==========================  ==============  =======================
MESH_REGIONS     box 4 x 1 x 1 (default),    default, fluid  incompressibleFluidNeoN
                 box 1 x 3 x 1 (fluid)
===============  ==========================  ==============  =======================

None is meshed: the tests run ``blockMesh`` per region.
"""

from _templates.control import CONTROL
from _templates.meshes import closed_box
from neofoam.fields.bc import (
    AlphatWallFunctionBC,
    CalculatedBC,
    FixedFluxPressureBC,
    NoSlipBC,
    ZeroGradientBC,
)
from neofoam.tooling.casebuild import Dim, empty, field, write

#: The dimensions of ``alphat``.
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
    | write(
        "constant/fluid/g",
        {
            "FoamFile": {
                "version": 2.0,
                "format": "ascii",
                "class": "uniformDimensionedVectorField",
                "object": "g",
            },
            "dimensions": "[0 1 -2 0 0 0 0]",
            "value": "(0 -9.81 0)",
        },
    )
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


#: Two closed boxes at rest in OpenFOAM's multi-region layout, one step of 1 s. The default
#: region is a line of 4 unit cells along x without buoyancy. The region ``fluid`` is a column of
#: 3 unit cells along gravity's axis, ``g = (0 -9.81 0)``, with the Boussinesq model
#: (``beta 3e-3``, ``TRef 300``) and ``T``, ``p_rgh`` and their solver settings and schemes, which
#: the default region lacks; its ``T`` is a uniform 310 K.
MESH_REGIONS = (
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
