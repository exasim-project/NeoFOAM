# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The cases the C++ unit tests run in, each built from a template plus what differs.

Each entry is named after the develop ``test/setup_*`` directory it replaces. A file a
case shares with its template is not committed again: small differences are ``patch``
steps, and a file that differs throughout (a nonuniform field, its own geometry) is
committed under ``test/_cases/<case>/`` and copied in.

CTest builds every case once, as a fixture (``neofoam_test_case`` in ``test/CMakeLists.txt``),
into ``<build>/test_cases/<case>``, with the ``system/controlDict`` CMake generates for it
(``neofoam_generate_controlDict``)::

    PYTHONPATH=test python test/_cases/cpp.py <case> <build>/test_cases/<case> <controlDict>

A Python test builds a case with ``CASES[name].build_at(dest)``.
"""

import shutil
import sys
from pathlib import Path

from _templates import SETUP_COMPATIBILITY, SETUP_K_EPSILON, SETUP_PIMPLE

from neofoam.tooling.casebuild import Pipeline, copy, patch

_HERE = Path(__file__).parent

_DDT_CORR = _HERE / "setup_ddtCorr"
_OPERATOR = _HERE / "setup_operator"
_PRESSURE_VELOCITY = _HERE / "setup_pressureVelocityCoupling"
_SN_GRAD = _HERE / "setup_snGrad"

_ONE_CELL_THICK = "(hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1))"

#: The k-epsilon wall-function linear solver, which the k-omega SST case uses for omega.
_TURBULENCE_SOLVER = {
    "solver": "PBiCGStab",
    "preconditioner": "diagonal",
    "tolerance": 0,
    "relTol": 1e-10,
}

CASES: dict[str, Pipeline] = {
    "setup_compatibility": SETUP_COMPATIBILITY,
    "setup_operator": (
        SETUP_COMPATIBILITY
        | copy(_OPERATOR, ".")
        | patch("system/blockMeshDict", scale=0.1, blocks=_ONE_CELL_THICK.format(n=5))
        | patch("system/fvSchemes", **{"gradSchemes.limited": "cellLimited Gauss linear 1"})
    ),
    "setup_backwardDdt": (
        SETUP_COMPATIBILITY
        | copy(_HERE / "setup_backwardDdt", ".")
        | patch(
            "0/T",
            internalField="uniform 0",
            **{
                "boundaryField.inlet": {"type": "fixedValue", "value": "uniform 0.01"},
                "boundaryField.outlet": {"type": "fixedValue", "value": "uniform 0.1"},
            },
        )
        | patch(
            "system/fvSchemes",
            **{
                "ddtSchemes.ddt(T)": "backward",
                "ddtSchemes.ddt(rho,U)": "backward",
                "ddtSchemes.ddt(rho,T)": "backward",
                "gradSchemes.limited": "cellLimited Gauss linear 1",
                "laplacianSchemes.default": "Gauss linear corrected",
            },
        )
        | patch(
            "system/fvSolution",
            **{
                "solvers.T": {
                    "solver": "smoothSolver",
                    "smoother": "GaussSeidel",
                    "tolerance": 1e-08,
                    "relTol": 0,
                }
            },
        )
    ),
    "setup_advection": (
        SETUP_COMPATIBILITY
        | copy(_HERE / "setup_advection", ".")
        | patch("0/T", internalField="uniform 0")
        | patch("0/U", internalField="uniform (0 0 0)")
        | patch("system/blockMeshDict", blocks=_ONE_CELL_THICK.format(n=50))
        | patch(
            "system/fvSolution",
            remove=["SIMPLE"],
            **{
                "solvers.T": {
                    "solver": "PBiCGStab",
                    "preconditioner": "DILU",
                    "tolerance": 1e-14,
                    "relTol": 0,
                }
            },
        )
    ),
    "setup_snGrad": (
        SETUP_COMPATIBILITY
        | copy(_SN_GRAD, ".")
        | patch("0/T", internalField="uniform 0", **{"boundaryField.frontAndBack.type": "empty"})
        | patch(
            "0/U", internalField="uniform (0 0 0)", **{"boundaryField.frontAndBack.type": "empty"}
        )
        | patch("constant/transportProperties", DT=1e-05)
        | patch("system/decomposeParDict", numberOfSubdomains=3)
        | patch("system/fvSolution", remove=["SIMPLE"])
    ),
    "setup_pimple": SETUP_PIMPLE,
    "setup_ddtCorr": (
        SETUP_PIMPLE
        | copy(_DDT_CORR, ".")
        | patch("constant/transportProperties", remove=["transportModel"])
        | patch(
            "system/fvSchemes",
            remove=[
                "ddtSchemes.ddt(U)",
                "divSchemes.div((nuEff*dev2(T(grad(U)))))",
                "laplacianSchemes.laplacian(rAUf,p)",
            ],
            **{"ddtSchemes.ddt(nfU)": "BDF1"},
        )
    ),
    "setup_kEpsilon": SETUP_K_EPSILON,
    "setup_epsilonWallFunction": (
        SETUP_K_EPSILON
        | patch("0/epsilon", **{"boundaryField.fixedWalls.type": "epsilonWallFunction"})
        | patch("0/nut", **{"boundaryField.fixedWalls.type": "nutkWallFunction"})
    ),
    "setup_kOmegaSST": (
        SETUP_K_EPSILON
        | copy(_HERE / "setup_kOmegaSST", ".")
        | patch("0/k", **{"boundaryField.fixedWalls.type": "fixedValue"})
        | patch("0/nut", **{"boundaryField.fixedWalls.type": "calculated"})
        | patch("constant/turbulenceProperties", **{"RAS.RASModel": "kOmegaSST"})
        | patch(
            "system/fvSchemes",
            remove=[
                "ddtSchemes.ddt(epsilon)",
                "gradSchemes.grad(epsilon)",
                "divSchemes.div(phi,epsilon)",
                "laplacianSchemes.laplacian(DepsilonEff,epsilon)",
            ],
            **{
                "ddtSchemes.ddt(omega)": "Euler",
                "gradSchemes.grad(omega)": "Gauss linear",
                "divSchemes.div(phi,omega)": "Gauss upwind",
                "laplacianSchemes.laplacian(DomegaEff,omega)": "Gauss linear uncorrected",
            },
        )
        | patch(
            "system/fvSolution",
            remove=["solvers.epsilon", "solvers.epsilonFinal"],
            **{"solvers.omega": _TURBULENCE_SOLVER, "solvers.omegaFinal": _TURBULENCE_SOLVER},
        )
    ),
    "setup_pressureVelocityCoupling": (
        SETUP_K_EPSILON
        | copy(_PRESSURE_VELOCITY, ".")
        | patch("constant/transportProperties", DT=4e-05)
    ),
}


def main(argv: list[str]) -> None:
    """Build the case ``argv[0]`` afresh at ``argv[1]``, with the controlDict ``argv[2]``."""
    name, dest, control_dict = argv
    shutil.rmtree(dest, ignore_errors=True)  # a mesh left from an older build must not survive
    (CASES[name] | copy(control_dict, "system/controlDict")).build_at(dest)


if __name__ == "__main__":
    main(sys.argv[1:])
