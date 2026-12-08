# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case construction shared by the turbulence tests.

Exactly **one** complete case is committed: ``turbulence_box/``, the dictionaries of a
wall-free box (its mesh is ``TURBULENCE_CUBE`` of ``_templates/meshes.py``) carrying the
solver settings (``controlDict`` / ``fvSchemes`` / ``fvSolution``). :data:`TURBULENCE_BOX`
adds a Newtonian ``nu`` of 1e-05 and the uniform ``0/`` fields every case here shares
with :func:`~neofoam.tooling.casebuild.field`, each boundary written out per patch. The
walled cases start from it and write their own mesh (:func:`box_mesh`, or
:func:`~neofoam.tooling.casebuild.box`) and ``patch`` the ``0/`` fields. The six-face box
cases of other test areas (``fields``, ``viscosity``, the NeoN solver comparison) start from the
same base.

No ``constant/turbulenceProperties`` is committed at all: :func:`turbulence_properties`
writes one from :data:`COEFFS`, so every coefficient appears exactly once, in Python,
next to the tests that assert it — and the dictionary both backends run *is* the one
those assertions are written against.

The seeded random ``0/`` fields of the solver comparisons are not committed either:
:data:`SEEDED_TURBULENCE` writes them with
:func:`~neofoam.tooling.casebuild.field`, after ``block_mesh()``. Building such a case
reads the mesh in this process; every model build still happens in
:data:`PARITY_WORKER`, run per role with ``_helpers.run_python``, one ``Foam::Time`` per
process.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
from _templates.control import CONTROL
from _templates.meshes import TURBULENCE_CUBE, unit_cube

from neofoam.fields.bc import CalculatedBC, NoSlipBC, WallFunctionBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    SIDES,
    Dim,
    Patch,
    Pipeline,
    Step,
    block_mesh,
    box,
    configs,
    empty,
    field,
    from_template,
    patch,
    write,
)
from neofoam.turbulence.config import RASProperties, TurbulencePropertiesConfig
from neofoam.viscosity.config import TransportPropertiesConfig

_HERE = Path(__file__).parent

#: The worker the tests run once per role, with the trap on: ``run_python(PARITY_WORKER,
#: case, role, str(case))``. It writes its result as ``.npy`` files in the case.
PARITY_WORKER = _HERE / "_parity_worker.py"

#: Every side of the box zeroGradient.
_ZERO_GRADIENT = dict.fromkeys(SIDES, ZeroGradientBC())

#: The one complete case; every other case starts from it.
TURBULENCE_BOX = (
    from_template(_HERE / "turbulence_box")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "pimpleFoam",
            "endTime": 5e-05,
            "deltaT": 5e-05,
            "writeInterval": 1,
            "writePrecision": 12,
        },
    )
    | configs(TransportPropertiesConfig(nu=1e-05))
    | field("epsilon", dimensions=Dim(length=2, time=-3), internal=14.855, bc=_ZERO_GRADIENT)
    | field("k", dimensions=Dim(length=2, time=-2), internal=0.375, bc=_ZERO_GRADIENT)
    | field(
        "nut",
        dimensions=Dim(length=2, time=-1),
        internal=0.0,
        bc=dict.fromkeys(SIDES, CalculatedBC(value=0.0)),
    )
    | field("nuTilda", dimensions=Dim(length=2, time=-1), internal=5e-05, bc=_ZERO_GRADIENT)
    | field("omega", dimensions=Dim(time=-1), internal=100.0, bc=_ZERO_GRADIENT)
    | field("U", dimensions=Dim.VELOCITY, internal=(1.0, 0.6, 0.35), bc=_ZERO_GRADIENT)
)

#: The base's ``fvSchemes`` entries that only the turbulence closures use, for the cases
#: that solve no turbulence and drop them.
TURBULENCE_SCHEMES = [
    "divSchemes.div(phi,k)",
    "divSchemes.div(phi,epsilon)",
    "divSchemes.div(phi,omega)",
    "divSchemes.div(phi,nuTilda)",
    "divSchemes.div((nuEff*dev2(T(grad(U)))))",
    "wallDist",
]

#: The base's turbulence-field ``fvSolution`` solvers, for the same cases.
TURBULENCE_SOLVERS = [
    f"solvers.{field}{suffix}"
    for field in ("k", "epsilon", "nuTilda", "omega")
    for suffix in ("", "Final")
]


#: The seed of :data:`SEEDED_TURBULENCE`: the same random fields on every run.
SEED = 20260711


def _seeded_turbulence(seed: int, cells: int) -> Pipeline:
    """Random ``U`` / ``k`` / ``epsilon`` / ``nuTilda`` / ``omega`` on the base's *cells* cells.

    ``U = (a y + b z, c x + d z, e x + f y)`` is analytically divergence-free (each
    component is independent of its own coordinate) yet has a full off-diagonal
    ``grad U``, so turbulent production is genuinely exercised while ``createPhi(U)``
    stays divergence-free: the ``div U`` dilatation terms OpenFOAM's kEpsilon adds then
    vanish on both backends, rather than being dropped only on the NeoN side. The
    values are written at ``writePrecision 17``, exact doubles, so that stays true on disk.
    """
    rng = np.random.default_rng(seed)
    a, b, c, d, e, f = rng.uniform(-2.0, 2.0, 6)

    def velocity(mesh: pyf.fvMesh) -> np.ndarray[Any, Any]:
        x, y, z = np.asarray(mesh.C().internalField()).T
        return np.stack([a * y + b * z, c * x + d * z, e * x + f * y], axis=1)

    # Positive, physically plausible spreads about the base's uniform values.
    return (
        empty()
        | patch("system/controlDict", writePrecision=17)
        | field("U", internal=velocity)
        | field("k", internal=rng.uniform(0.2, 0.6, cells))
        | field("epsilon", internal=rng.uniform(8.0, 20.0, cells))
        | field("nuTilda", internal=rng.uniform(1.0e-4, 2.0e-3, cells))  # chi ~ 10..200
        | field("omega", internal=rng.uniform(50.0, 500.0, cells))  # ~ epsilon/(betaStar k)
    )


#: The seeded random ``0/`` fields of the base's 8 x 8 x 8 mesh, keeping the base's
#: boundaries; compose after ``block_mesh()``.
SEEDED_TURBULENCE = _seeded_turbulence(SEED, cells=8**3)


def box_mesh(cells: tuple[int, int, int], walls: tuple[str, ...]) -> Step:
    """Write the base's unit cube with *cells* uniform cells; the patches *walls* are walls."""
    return write("system/blockMeshDict", unit_cube(cells, walls))


# --------------------------------------------------------------------------- #
# Turbulence dictionaries                                                      #
# --------------------------------------------------------------------------- #

#: The ``<model>Coeffs`` block each ``*Coeffs`` dictionary declares: **every**
#: coefficient off its OpenFOAM default. Both backends read the dictionary written
#: from this table, so parity can only mean the NeoN closure honours the overrides,
#: and ``test_config`` asserts these same numbers come back out of the reader.
#:
#: ``SpalartAllmaras`` deliberately omits ``Cw1``: OpenFOAM derives it from
#: ``Cb1`` / ``kappa`` / ``Cb2`` / ``sigmaNut``.
COEFFS: dict[str, dict[str, float]] = {
    "kEpsilon": {
        "Cmu": 0.085,
        "C1": 1.42,
        "C2": 1.68,
        "C3": 0.05,
        "sigmak": 1.2,
        "sigmaEps": 1.11,
    },
    "SpalartAllmaras": {
        "sigmaNut": 0.7,
        "kappa": 0.42,
        "Cb1": 0.14,
        "Cb2": 0.6,
        "Cw2": 0.32,
        "Cw3": 2.1,
        "Cv1": 7.0,
        "Cs": 0.35,
    },
    "kOmegaSST": {
        "alphaK1": 0.8,
        "alphaK2": 1.1,
        "alphaOmega1": 0.55,
        "alphaOmega2": 0.9,
        "gamma1": 0.52,
        "gamma2": 0.46,
        "beta1": 0.08,
        "beta2": 0.09,
        "betaStar": 0.085,
        "a1": 0.32,
        "b1": 1.1,
        "c1": 9.0,
    },
}

#: An entry no closure declares, written into every ``*Coeffs`` block: OpenFOAM
#: ignores an unrecognised key rather than rejecting the dictionary, and so must the
#: coefficient resolution.
UNDECLARED_COEFFICIENT = {"notACoefficient": 42}


def turbulence_config(name: str) -> TurbulencePropertiesConfig:
    """The ``turbulenceProperties`` *name* stands for.

    A bare model name (``laminar``, ``kEpsilon``, ``realizableKE``, …) declares no
    coefficients block, so the closure keeps every OpenFOAM default; the
    ``<model>Coeffs`` spelling selects the same closure through a full override
    block taken from :data:`COEFFS`.
    """
    if name == "laminar":
        return TurbulencePropertiesConfig(simulationType="laminar")
    model = name.removesuffix("Coeffs")
    overrides = (
        {f"{model}Coeffs": {**COEFFS[model], **UNDECLARED_COEFFICIENT}} if name != model else {}
    )
    return TurbulencePropertiesConfig(
        simulationType="RAS",
        RAS=RASProperties(RASModel=model, turbulence=True, printCoeffs=False, **overrides),
    )


def turbulence_properties(name: str) -> Step:
    """Write the ``constant/turbulenceProperties`` *name* stands for."""
    return configs(turbulence_config(name))


# --------------------------------------------------------------------------- #
# Cases                                                                        #
# --------------------------------------------------------------------------- #


def parity_case(model: str) -> Pipeline:
    """The wall-free box the NeoN-vs-pybFoam comparison runs, meshed and seeded, carrying *model*.

    No walls means no wall functions (whose near-wall cell overrides the pure-Python
    model does not replicate); those are :func:`wall_function_case`'s subject.
    """
    return (
        TURBULENCE_BOX
        | turbulence_properties(model)
        | block_mesh(TURBULENCE_CUBE)
        | SEEDED_TURBULENCE
    )


def walled_case() -> Pipeline:
    """A ``kEpsilon`` box whose two z patches are walls, with no ``wallDist`` scheme.

    A unit cube of 4 x 4 x 4 uniform cells, so every wall face's owner-cell centre sits
    exactly half a cell — 0.5/4 = 0.125 m — from its wall. ``U`` starts uniform along x.

    The wall patches' field boundaries stay the base's ``zeroGradient`` /
    ``calculated``: the committed case this replaces declared ``noSlip`` /
    ``kqRWallFunction`` / ``epsilonWallFunction`` / ``nutkWallFunction`` under
    ``"(zMin|zMax)"``, but its later ``".*"`` entry won (OpenFOAM takes the last matching
    pattern), so those never took effect. The tests here assert against the effective ones.

    The inherited ``wallDist`` block is **removed**: OpenFOAM's kEpsilon needs no
    ``wallDist { method … }`` entry — its wall functions read ``nearWallDist``, which is
    pure patch geometry — so the tutorials ship none, and the NeoN closure has to cope
    with its absence (see ``test_near_wall_dist``).
    """
    return (
        TURBULENCE_BOX
        | box_mesh((4, 4, 4), ("zMin", "zMax"))
        | patch("0/U", internalField="uniform (1 0 0)")
        | patch("system/fvSchemes", remove=["wallDist"])
        | turbulence_properties("kEpsilon")
    )


def wall_function_case(model: str) -> Pipeline:
    """A cube whose **four** x/z faces are walls, carrying *model*.

    4 x 4 x 4 uniform cells, so the 16 cells along the four x/z edges each carry two
    wall faces: that exercises the corner weight (1/nWallFaces) of the epsilon / omega
    wall functions, which a single-wall case never reaches. ``k`` / ``epsilon`` /
    ``omega`` are seeded random, written as exact doubles; ``U`` is
    :func:`_wall_parallel_velocity`.

    ``nu = 2e-3`` is chosen so the wall-face
    ``y+ = Cmu^0.25 y sqrt(k) / nu = 34.2 sqrt(k)`` straddles ``yPlusLam = 11.53`` over
    the seeded ``k`` range: ``k`` below 0.113 lands in the viscous branch of the
    STEPWISE ``nutkWallFunction``, ``k`` above it in the log branch — so both branches
    are taken within one run.
    """
    rng = np.random.default_rng(SEED)
    walls = ("xMin", "xMax", "zMin", "zMax")
    patches = {side: Patch(side, type="wall" if side in walls else "patch") for side in SIDES}

    def wall_function(kind: str, value: float) -> dict[str, WallFunctionBC]:
        return {wall: WallFunctionBC(type=kind, value=value) for wall in walls}

    return (
        TURBULENCE_BOX
        | block_mesh(box(n=(4, 4, 4), dims=(1.0, 1.0, 1.0), patches=patches))
        | patch("system/controlDict", writePrecision=17)
        | field("U", internal=_wall_parallel_velocity, bc=dict.fromkeys(walls, NoSlipBC()))
        | field("k", internal=rng.uniform(0.02, 0.25, 64), bc=wall_function("kqRWallFunction", 0.1))
        | field(
            "epsilon",
            internal=rng.uniform(8.0, 20.0, 64),
            bc=wall_function("epsilonWallFunction", 14.855),
        )
        | field(
            "omega",
            internal=rng.uniform(50.0, 500.0, 64),
            bc=wall_function("omegaWallFunction", 100.0),
        )
        | field("nut", bc=wall_function("nutkWallFunction", 0.0))
        | patch("constant/transportProperties", nu=2.0e-3)
        | turbulence_properties(model)
    )


def _wall_parallel_velocity(mesh: pyf.fvMesh) -> np.ndarray[Any, Any]:
    """``U = (0, 2x + 1.5z, 0)``: divergence-free, with no component normal to an x/z wall.

    So ``createPhi(U)`` is conservative to round-off and the dilatation terms OpenFOAM's
    kEpsilon / kOmegaSST carry vanish identically on both backends.
    """
    x, _, z = np.asarray(mesh.C().internalField()).T
    return np.stack([np.zeros_like(x), 2.0 * x + 1.5 * z, np.zeros_like(x)], axis=1)
