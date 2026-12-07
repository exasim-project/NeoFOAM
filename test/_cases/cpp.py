# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The cases the C++ unit tests run in, each built from a template plus what differs.

Each entry is named after the develop ``test/setup_*`` directory it replaces. A file a
case shares with its template is not committed again: small differences are ``patch``
steps, a short file that differs throughout is written whole with ``write``, and a
nonuniform field or a dictionary under test is committed under ``test/_cases/<case>/``
and copied in.
A case that needs more than five steps is a template of its own (``scalar_box_5x5`` for
``setup_snGrad``, ``les_box`` for ``setup_pressureVelocityCoupling``).

CTest builds every case once, as a fixture (``neofoam_test_case`` in ``test/CMakeLists.txt``),
into ``<build>/test_cases/<case>``, with the ``system/controlDict`` CMake generates for it
(``neofoam_generate_controlDict``)::

    PYTHONPATH=test python test/_cases/cpp.py <case> <build>/test_cases/<case> <controlDict>

A Python test builds a case with ``CASES[name].build_at(dest)``.
"""

import shutil
import sys
from pathlib import Path

from _templates import (
    LES_BOX,
    LID_DRIVEN_CAVITY_20X20,
    RAS_BOX,
    SCALAR_BOX_3X3,
    SCALAR_BOX_5X5,
)

from neofoam.tooling.casebuild import Pipeline, copy, patch, write

_HERE = Path(__file__).parent

_OPERATOR = _HERE / "setup_operator"
_RAS_BOX_MESH = _HERE.parent / "_templates" / "ras_box" / "system" / "blockMeshDict"

_ONE_CELL_THICK = "(hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1))"

#: The PCG pressure solver of the ddtCorr case, for p and pFinal.
_DDT_CORR_P_SOLVER = {
    "solver": "PCG",
    "preconditioner": "diagonal",
    "tolerance": 0.0,
    "relTol": 1e-05,
    "maxIter": 5000,
    "smoother": "none",
}

#: The k-epsilon wall-function linear solver, which the k-omega SST case uses for omega.
_TURBULENCE_SOLVER = {
    "solver": "PBiCGStab",
    "preconditioner": "diagonal",
    "tolerance": 0,
    "relTol": 1e-10,
}

CASES: dict[str, Pipeline] = {
    "setup_compatibility": SCALAR_BOX_3X3,
    "setup_operator": (
        SCALAR_BOX_3X3
        | copy(_OPERATOR, ".")
        | patch("system/blockMeshDict", scale=0.1, blocks=_ONE_CELL_THICK.format(n=5))
        | patch("system/fvSchemes", **{"gradSchemes.limited": "cellLimited Gauss linear 1"})
    ),
    "setup_backwardDdt": (
        SCALAR_BOX_3X3
        | copy(_RAS_BOX_MESH, "system/blockMeshDict")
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
        SCALAR_BOX_3X3
        | patch(
            "system/fvSchemes",
            remove=[
                "divSchemes.div(phi,U)",
                "laplacianSchemes.laplacian(Gamma,T)",
                "laplacianSchemes.laplacian(mu,U)",
            ],
            **{
                "ddtSchemes.ddt(nfT)": "Euler",
                "ddtSchemes.type": "Runge-Kutta",
                "ddtSchemes.Runge-Kutta-Method": "Forward-Euler",
                "timeIntegration": {},
                "divSchemes.div(phi,T)": "Gauss upwind",
                "divSchemes.div(phi,nfT)": "Gauss upwind",
            },
        )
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
    "setup_snGrad": SCALAR_BOX_5X5,
    "setup_pimple": LID_DRIVEN_CAVITY_20X20,
    "setup_ddtCorr": (
        LID_DRIVEN_CAVITY_20X20
        | patch(
            "system/blockMeshDict",
            blocks="( hex (0 1 2 3 4 5 6 7) (5 5 5) simpleGrading (1 1 1) )",
            boundary="( movingWall { type wall; faces ( (3 7 6 2) ); }"
            " fixedWalls { type wall;"
            " faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) (0 3 2 1) (4 5 6 7) ); } )",
        )
        | write(
            "system/fvSolution",
            {
                "solvers": {
                    "p": _DDT_CORR_P_SOLVER,
                    "nfp": {"solver": "Ginkgo", "configFile": "config.bj.json"},
                    "pFinal": _DDT_CORR_P_SOLVER,
                    "U": {
                        "solver": "PBiCGStab",
                        "preconditioner": "DILU",
                        "tolerance": 0,
                        "relTol": 0,
                        "maxIter": 5,
                    },
                },
                "PISO": {
                    "nCorrectors": 2,
                    "nNonOrthogonalCorrectors": 0,
                    "pRefCell": 0,
                    "pRefValue": 0,
                },
            },
        )
        | write(
            "config.bj.json",
            {
                "type": "solver::Cg",
                "preconditioner": {"type": "preconditioner::Jacobi", "max_block_size": 1},
                "criteria": {"initial_residual_norm": 1e-05},
            },
        )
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
    "setup_kEpsilon": RAS_BOX,
    "setup_epsilonWallFunction": (
        RAS_BOX
        | patch("0/epsilon", **{"boundaryField.fixedWalls.type": "epsilonWallFunction"})
        | patch("0/nut", **{"boundaryField.fixedWalls.type": "nutkWallFunction"})
    ),
    "setup_kOmegaSST": (
        RAS_BOX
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
    "setup_pressureVelocityCoupling": LES_BOX,
}


def main(argv: list[str]) -> None:
    """Build the case ``argv[0]`` afresh at ``argv[1]``, with the controlDict ``argv[2]``."""
    name, dest, control_dict = argv
    shutil.rmtree(dest, ignore_errors=True)  # a mesh left from an older build must not survive
    (CASES[name] | copy(control_dict, "system/controlDict")).build_at(dest)


if __name__ == "__main__":
    main(sys.argv[1:])
