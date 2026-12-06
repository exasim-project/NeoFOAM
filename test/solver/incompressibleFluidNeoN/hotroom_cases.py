# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The hotRoom parity cases: ``tutorials/hotRoom`` plus per-variant build steps."""

from __future__ import annotations

from pathlib import Path

from neofoam.tooling.casebuild import CaseDir, Pipeline, Step, from_template, patch, write

HOTROOM = Path(__file__).parents[3] / "tutorials" / "hotRoom"

# Every linear solve converges to round-off, so the backends differ by round-off growth alone.
_CONVERGED = {
    "solver": "PCG",
    "preconditioner": "diagonal",
    "tolerance": 1e-12,
    "relTol": 0,
    "maxIter": 5000,
}

_CONVERGED_ASYMMETRIC = {**_CONVERGED, "solver": "PBiCGStab"}

# fvSolution is written as a whole: patch refuses the tutorial's, which holds ``$p_rgh``/``$U``.
_BASE: tuple[Step, ...] = (
    patch("system/controlDict", endTime=6, writeInterval=1, writePrecision=17),
    write(
        "system/fvSolution",
        {
            "solvers": {
                "p_rgh": _CONVERGED,
                "p_rghFinal": _CONVERGED,
                '"(U|T|k|epsilon|R)"': _CONVERGED_ASYMMETRIC,
                '"(U|T|k|epsilon|R)Final"': _CONVERGED_ASYMMETRIC,
            },
            "PIMPLE": {
                "momentumPredictor": True,
                "nOuterCorrectors": 1,
                "nCorrectors": 2,
                "nNonOrthogonalCorrectors": 0,
                "pRefCell": 0,
                "pRefValue": 0,
            },
            "relaxationFactors": {
                "equations": {'"(U|T|k|epsilon|R)"': 1, '"(U|T|k|epsilon|R)Final"': 1},
            },
        },
    ),
)
# The tutorial's fvSchemes with a corrected laplacian, written as a whole: patch refuses the
# tutorial's, which holds ``$turbulence``.
_SKEWED_SCHEMES = {
    "ddtSchemes": {"default": "Euler"},
    "gradSchemes": {"default": "Gauss linear"},
    "divSchemes": {
        "default": "none",
        "div(phi,U)": "Gauss upwind",
        "div(phi,T)": "Gauss upwind",
        "div(phi,k)": "Gauss upwind",
        "div(phi,epsilon)": "Gauss upwind",
        "div(phi,R)": "Gauss upwind",
        "div(R)": "Gauss linear",
        "div((nuEff*dev2(T(grad(U)))))": "Gauss linear",
    },
    "laplacianSchemes": {"default": "Gauss linear corrected"},
    "interpolationSchemes": {"default": "linear"},
    "snGradSchemes": {"default": "uncorrected"},
}
_K_EPSILON: tuple[Step, ...] = (
    *_BASE,
    patch("system/fvSolution", **{"PIMPLE.momentumPredictor": False}),
)
_LAMINAR: tuple[Step, ...] = (
    *_BASE,
    patch("constant/turbulenceProperties", simulationType="laminar", remove=["RAS"]),
)


def _start_from(time: str) -> Step:
    """Rename the case's ``0/`` to ``<time>/``."""

    def step(case: CaseDir) -> None:
        (case.path / "0").rename(case.path / time)

    return step


_VARIANTS: dict[str, tuple[Step, ...]] = {
    "hotRoomLaminar": _LAMINAR,
    "hotRoomKEpsilon": _K_EPSILON,
    # One alphat entry for the patch group ``wall`` instead of one per wall patch.
    "hotRoomWallGroup": (
        *_K_EPSILON,
        patch(
            "0/alphat",
            **{
                "boundaryField.wall": {
                    "type": "alphatJayatillekeWallFunction",
                    "Prt": 0.85,
                    "value": "uniform 0",
                }
            },
            remove=["boundaryField.floor", "boundaryField.ceiling", "boundaryField.fixedWalls"],
        ),
    ),
    # Starts at t = 2 from a 2/ directory; there is no 0/.
    "hotRoomRestart": (
        *_K_EPSILON,
        patch("system/controlDict", startTime=2, endTime=8),
        _start_from("2"),
    ),
    "hotRoomOuterCorrectors": (
        *_LAMINAR,
        patch("system/fvSolution", **{"PIMPLE.nOuterCorrectors": 2}),
    ),
    # Under-relaxes the energy equation and p_rgh on the first of two outer correctors.
    "hotRoomRelaxed": (
        *_LAMINAR,
        patch(
            "system/fvSolution",
            **{
                "PIMPLE.nOuterCorrectors": 2,
                "relaxationFactors.equations.T": 0.7,
                "relaxationFactors.fields": {"p_rgh": 0.7, "p_rghFinal": 1},
            },
        ),
    ),
    # residualControl on T alone: its first check (outer corrector 2) passes, so the loop
    # ends with a final third corrector instead of running all four.
    "hotRoomResidualControl": (
        *_LAMINAR,
        patch(
            "system/fvSolution",
            **{
                "PIMPLE.nOuterCorrectors": 4,
                "PIMPLE.residualControl": {"T": {"tolerance": 1, "relTol": 0}},
            },
        ),
    ),
    # The room sheared in x by half its height: the ceiling is shifted 2.5 m, so the faces
    # between cell layers are 27 degrees off the cell-centre line. snGrad stays uncorrected:
    # the corrected snGrad(rhok) of the predictor would start a flow along the heater on the
    # first step, where OpenFOAM's alphatJayatillekeWallFunction gives the laminar air a wall
    # alphat and NeoN's does not.
    "hotRoomSkewed": (
        *_LAMINAR,
        patch(
            "system/blockMeshDict",
            vertices="((0 0 0) (10 0 0) (12.5 5 0) (2.5 5 0)"
            " (0 0 10) (10 0 10) (12.5 5 10) (2.5 5 10))",
        ),
        write("system/fvSchemes", _SKEWED_SCHEMES),
        patch("system/fvSolution", **{"PIMPLE.nNonOrthogonalCorrectors": 1}),
    ),
    # The heated air leaves through the ceiling instead of turning at it.
    "hotRoomOpenCeiling": (
        *_LAMINAR,
        patch("0/U", **{"boundaryField.ceiling": {"type": "zeroGradient"}}),
        patch("0/T", **{"boundaryField.ceiling": {"type": "zeroGradient"}}),
        patch(
            "0/p_rgh",
            **{
                "boundaryField.ceiling": {
                    "type": "prghPressure",
                    "rho": "rhok",
                    "p": "uniform 0",
                    "value": "uniform 0",
                }
            },
        ),
        patch(
            "0/alphat",
            **{"boundaryField.ceiling": {"type": "calculated", "value": "uniform 0"}},
        ),
    ),
}


#: The names of the hotRoom parity cases.
VARIANTS = tuple(_VARIANTS)


def hotroom(variant: str) -> Pipeline:
    """``tutorials/hotRoom`` with the steps of the named parity *variant*."""
    pipeline = from_template(HOTROOM)
    for step in _VARIANTS[variant]:
        pipeline = pipeline | step
    return pipeline
