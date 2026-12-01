# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The OpenFOAM backend: OpenFOAM's own solver and preconditioner names."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Optional, Union

from pydantic import BaseModel, Field

from neofoam.core.field_metadata import advanced
from neofoam.core.plugin_system import Registered
from neofoam.linear_solvers.base import LinearSolver, Preconditioner

# From OpenFOAM v2406's selection tables, symmetric and asymmetric together.
_SMOOTHERS = [
    "DIC",
    "DICGaussSeidel",
    "DILU",
    "DILUGaussSeidel",
    "FDIC",
    "GaussSeidel",
    "nonBlockingGaussSeidel",
    "symGaussSeidel",
]
_PRECONDITIONERS = [
    "none",
    "diagonal",
    "DIC",
    "FDIC",
    "distributedDIC",
    "DILU",
    "distributedDILU",
    "GAMG",
]


class OpenFoamPreconditioner(Preconditioner):
    """Base of the OpenFOAM preconditioners that take options.

    Written as OpenFOAM's ``preconditioner { preconditioner GAMG; ... }``, so ``type``
    carries the alias ``preconditioner``. One without options is the bare word and needs
    no plugin. Subclass it and decorate with ``@Preconditioner.register`` to add one.
    Registration is not thread-safe.

    Example::

        @Preconditioner.register
        class FoamMine(OpenFoamPreconditioner):
            type: Literal["mine"] = Field("mine", alias="preconditioner")
    """

    backend: ClassVar[str] = "openfoam"


class _GamgOptions(BaseModel):
    """The controls ``GAMGSolver`` and its agglomeration read, with OpenFOAM's defaults."""

    nCellsInCoarsestLevel: Optional[int] = advanced(None, group="Agglomeration", default_hint=10)
    agglomerator: Optional[str] = advanced(None, group="Agglomeration", default_hint="faceAreaPair")
    mergeLevels: Optional[int] = advanced(None, group="Agglomeration", default_hint=1)
    cacheAgglomeration: Optional[str] = advanced(None, group="Agglomeration", default_hint="true")
    nPreSweeps: Optional[int] = advanced(None, group="Sweeps", default_hint=0)
    preSweepsLevelMultiplier: Optional[int] = advanced(None, group="Sweeps", default_hint=1)
    maxPreSweeps: Optional[int] = advanced(None, group="Sweeps", default_hint=4)
    nPostSweeps: Optional[int] = advanced(None, group="Sweeps", default_hint=2)
    postSweepsLevelMultiplier: Optional[int] = advanced(None, group="Sweeps", default_hint=1)
    maxPostSweeps: Optional[int] = advanced(None, group="Sweeps", default_hint=4)
    nFinestSweeps: Optional[int] = advanced(None, group="Sweeps", default_hint=2)
    interpolateCorrection: Optional[str] = advanced(None, group="Correction", default_hint="false")
    scaleCorrection: Optional[str] = advanced(None, group="Correction")
    directSolveCoarsest: Optional[str] = advanced(None, group="Correction", default_hint="false")


@Preconditioner.register
class FoamGAMGPreconditioner(_GamgOptions, OpenFoamPreconditioner):
    """GAMG cycles as a preconditioner, nested in the solver's ``preconditioner`` block."""

    type: Literal["GAMG"] = Field("GAMG", alias="preconditioner")
    smoother: Optional[str] = advanced(None, group="Smoothing", examples=_SMOOTHERS)
    tolerance: Optional[float] = advanced(None, group="Convergence")
    relTol: Optional[float] = advanced(None, group="Convergence")
    maxIter: Optional[int] = advanced(None, group="Convergence")
    minIter: Optional[int] = advanced(None, group="Convergence")
    nVcycles: Optional[int] = advanced(None, group="Convergence", default_hint=2)


# A Krylov solver's preconditioner: a bare name or a registered one with options.
FoamPreconditionerField = Annotated[
    Union[str, Annotated[OpenFoamPreconditioner, Registered(Preconditioner, backend="openfoam")]],  # noqa: UP007
    Field(examples=_PRECONDITIONERS),
]


class OpenFoamSolver(LinearSolver):
    """Base of the OpenFOAM solvers, named as OpenFOAM selects them.

    The model only describes the file: OpenFOAM is the judge of a block when it runs.
    Subclass it and decorate with ``@LinearSolver.register`` to add one. Registration is
    not thread-safe.

    Example::

        @LinearSolver.register
        class FoamMine(OpenFoamSolver):
            solver: Literal["mine"] = "mine"
    """

    backend: ClassVar[str] = "openfoam"

    # The defaults of OpenFOAM's ``lduMatrix::solver::readControls``.
    tolerance: Optional[float] = Field(None, json_schema_extra={"nfDefaultHint": 1e-06})
    relTol: Optional[float] = Field(None, json_schema_extra={"nfDefaultHint": 0})
    maxIter: Optional[int] = Field(None, json_schema_extra={"nfDefaultHint": 1000})
    minIter: Optional[int] = advanced(None, default_hint=0)


@LinearSolver.register
class FoamPCG(OpenFoamSolver):
    """Preconditioned conjugate gradient, for symmetric matrices."""

    solver: Literal["PCG"] = "PCG"
    preconditioner: FoamPreconditionerField = "none"


@LinearSolver.register
class FoamPPCG(OpenFoamSolver):
    """Pipelined preconditioned conjugate gradient, for symmetric matrices."""

    solver: Literal["PPCG"] = "PPCG"
    preconditioner: FoamPreconditionerField = "none"


@LinearSolver.register
class FoamPPCR(OpenFoamSolver):
    """Pipelined preconditioned conjugate residual, for symmetric matrices."""

    solver: Literal["PPCR"] = "PPCR"
    preconditioner: FoamPreconditionerField = "none"


@LinearSolver.register
class FoamFPCG(OpenFoamSolver):
    """Faster preconditioned conjugate gradient, for symmetric matrices."""

    solver: Literal["FPCG"] = "FPCG"
    preconditioner: FoamPreconditionerField = "none"


@LinearSolver.register
class FoamPBiCG(OpenFoamSolver):
    """Preconditioned bi-conjugate gradient, for asymmetric matrices."""

    solver: Literal["PBiCG"] = "PBiCG"
    preconditioner: FoamPreconditionerField = "none"


@LinearSolver.register
class FoamPBiCGStab(OpenFoamSolver):
    """Stabilized preconditioned bi-conjugate gradient, for either matrix type."""

    solver: Literal["PBiCGStab"] = "PBiCGStab"
    preconditioner: FoamPreconditionerField = "none"


@LinearSolver.register
class FoamSmoothSolver(OpenFoamSolver):
    """Iterative solver built on a smoother."""

    solver: Literal["smoothSolver"] = "smoothSolver"
    smoother: Optional[str] = Field(None, examples=_SMOOTHERS)
    nSweeps: Optional[int] = advanced(None, default_hint=1)


@LinearSolver.register
class FoamGAMG(_GamgOptions, OpenFoamSolver):
    """Geometric-algebraic multigrid solver."""

    solver: Literal["GAMG"] = "GAMG"
    smoother: Optional[str] = Field(None, examples=_SMOOTHERS)
