# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The OpenFOAM linear solvers, named as OpenFOAM selects them.

A model only describes the file: OpenFOAM is the judge of a block when it runs.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from neofoam.core.field_metadata import advanced
from neofoam.io.label import Label
from neofoam.linear_solvers.base import OPEN, LinearSolverPlugin, linear_solver
from neofoam.linear_solvers.openfoam.preconditioners import (
    SMOOTHERS,
    Agglomerator,
    CacheAgglomeration,
    DirectSolveCoarsest,
    InterpolateCorrection,
    MaxPostSweeps,
    MaxPreSweeps,
    MergeLevels,
    NCellsInCoarsestLevel,
    NFinestSweeps,
    NPostSweeps,
    NPreSweeps,
    OpenFoamBackend,
    OpenFoamPreconditionerField,
    PostSweepsLevelMultiplier,
    PreSweepsLevelMultiplier,
    ScaleCorrection,
)

#: The controls of an OpenFOAM solver block, with the defaults of
#: ``lduMatrix::solver::readControls`` as hints.
FoamTolerance = Annotated[Optional[float], Field(None, json_schema_extra={"nfDefaultHint": 1e-06})]
FoamRelTol = Annotated[Optional[float], Field(None, json_schema_extra={"nfDefaultHint": 0})]
FoamMaxIter = Annotated[Optional[Label], Field(None, json_schema_extra={"nfDefaultHint": 1000})]
FoamMinIter = Annotated[Optional[Label], advanced(None, default_hint=0)]


@linear_solver
class PCG(LinearSolverPlugin):
    """Preconditioned conjugate gradient, for symmetric matrices."""

    model_config = OPEN

    solver: Literal["PCG"] = "PCG"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    preconditioner: OpenFoamPreconditionerField = "none"


@linear_solver
class PPCG(LinearSolverPlugin):
    """Pipelined preconditioned conjugate gradient, for symmetric matrices."""

    model_config = OPEN

    solver: Literal["PPCG"] = "PPCG"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    preconditioner: OpenFoamPreconditionerField = "none"


@linear_solver
class PPCR(LinearSolverPlugin):
    """Pipelined preconditioned conjugate residual, for symmetric matrices."""

    model_config = OPEN

    solver: Literal["PPCR"] = "PPCR"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    preconditioner: OpenFoamPreconditionerField = "none"


@linear_solver
class FPCG(LinearSolverPlugin):
    """Faster preconditioned conjugate gradient, for symmetric matrices."""

    model_config = OPEN

    solver: Literal["FPCG"] = "FPCG"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    preconditioner: OpenFoamPreconditionerField = "none"


@linear_solver
class PBiCG(LinearSolverPlugin):
    """Preconditioned bi-conjugate gradient, for asymmetric matrices."""

    model_config = OPEN

    solver: Literal["PBiCG"] = "PBiCG"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    preconditioner: OpenFoamPreconditionerField = "none"


@linear_solver
class PBiCGStab(LinearSolverPlugin):
    """Stabilized preconditioned bi-conjugate gradient, for either matrix type."""

    model_config = OPEN

    solver: Literal["PBiCGStab"] = "PBiCGStab"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    preconditioner: OpenFoamPreconditionerField = "none"


@linear_solver
class smoothSolver(LinearSolverPlugin):  # noqa: N801
    """Iterative solver built on a smoother."""

    model_config = OPEN

    solver: Literal["smoothSolver"] = "smoothSolver"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    smoother: Optional[str] = Field(None, examples=SMOOTHERS)
    nSweeps: Optional[Label] = advanced(None, default_hint=1)


@linear_solver
class GAMG(LinearSolverPlugin):
    """Geometric-algebraic multigrid solver."""

    model_config = OPEN

    solver: Literal["GAMG"] = "GAMG"
    backend: OpenFoamBackend = "openfoam"
    tolerance: FoamTolerance
    relTol: FoamRelTol
    maxIter: FoamMaxIter
    minIter: FoamMinIter
    nCellsInCoarsestLevel: NCellsInCoarsestLevel
    agglomerator: Agglomerator
    mergeLevels: MergeLevels
    cacheAgglomeration: CacheAgglomeration
    nPreSweeps: NPreSweeps
    preSweepsLevelMultiplier: PreSweepsLevelMultiplier
    maxPreSweeps: MaxPreSweeps
    nPostSweeps: NPostSweeps
    postSweepsLevelMultiplier: PostSweepsLevelMultiplier
    maxPostSweeps: MaxPostSweeps
    nFinestSweeps: NFinestSweeps
    interpolateCorrection: InterpolateCorrection
    scaleCorrection: ScaleCorrection
    directSolveCoarsest: DirectSolveCoarsest
    smoother: Optional[str] = Field(None, examples=SMOOTHERS)
