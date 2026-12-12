# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The OpenFOAM preconditioners with options, named as OpenFOAM selects them."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from neofoam.core.field_metadata import advanced
from neofoam.io.label import Label
from neofoam.linear_solvers.base import (
    OPEN,
    PRECONDITIONERS,
    Keyed,
    PreconditionerPlugin,
    preconditioner,
)

#: The ``backend`` field of an OpenFOAM plugin: part of its key, never written to the file.
OpenFoamBackend = Annotated[Literal["openfoam"], Field(exclude=True), SkipJsonSchema()]

#: The smoothers of OpenFOAM v2406's selection tables, symmetric and asymmetric together.
SMOOTHERS = [
    "DIC",
    "DICGaussSeidel",
    "DILU",
    "DILUGaussSeidel",
    "FDIC",
    "GaussSeidel",
    "nonBlockingGaussSeidel",
    "symGaussSeidel",
]
# From OpenFOAM v2406's selection tables, symmetric and asymmetric together.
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


# The options ``GAMGSolver`` and its agglomeration read, with OpenFOAM's defaults; a GAMG
# solver and a GAMG preconditioner both declare them.
NCellsInCoarsestLevel = Annotated[
    Optional[Label], advanced(None, group="Agglomeration", default_hint=10)
]
Agglomerator = Annotated[
    Optional[str], advanced(None, group="Agglomeration", default_hint="faceAreaPair")
]
MergeLevels = Annotated[Optional[Label], advanced(None, group="Agglomeration", default_hint=1)]
CacheAgglomeration = Annotated[
    Optional[str], advanced(None, group="Agglomeration", default_hint="true")
]
NPreSweeps = Annotated[Optional[Label], advanced(None, group="Sweeps", default_hint=0)]
PreSweepsLevelMultiplier = Annotated[
    Optional[Label], advanced(None, group="Sweeps", default_hint=1)
]
MaxPreSweeps = Annotated[Optional[Label], advanced(None, group="Sweeps", default_hint=4)]
NPostSweeps = Annotated[Optional[Label], advanced(None, group="Sweeps", default_hint=2)]
PostSweepsLevelMultiplier = Annotated[
    Optional[Label], advanced(None, group="Sweeps", default_hint=1)
]
MaxPostSweeps = Annotated[Optional[Label], advanced(None, group="Sweeps", default_hint=4)]
NFinestSweeps = Annotated[Optional[Label], advanced(None, group="Sweeps", default_hint=2)]
InterpolateCorrection = Annotated[
    Optional[str], advanced(None, group="Correction", default_hint="false")
]
ScaleCorrection = Annotated[Optional[str], advanced(None, group="Correction")]
DirectSolveCoarsest = Annotated[
    Optional[str], advanced(None, group="Correction", default_hint="false")
]


@preconditioner
class GAMG(PreconditionerPlugin):
    """GAMG cycles as a preconditioner, nested in the solver's ``preconditioner`` block.

    Written as OpenFOAM's ``preconditioner { preconditioner GAMG; ... }``, so ``type``
    carries the alias ``preconditioner``; other keys are kept as written.
    """

    model_config = OPEN

    type: Literal["GAMG"] = Field("GAMG", alias="preconditioner")
    backend: OpenFoamBackend = "openfoam"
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
    smoother: Optional[str] = advanced(None, group="Smoothing", examples=SMOOTHERS)
    tolerance: Optional[float] = advanced(None, group="Convergence")
    relTol: Optional[float] = advanced(None, group="Convergence")
    maxIter: Optional[Label] = advanced(None, group="Convergence")
    minIter: Optional[Label] = advanced(None, group="Convergence")
    nVcycles: Optional[Label] = advanced(None, group="Convergence", default_hint=2)


#: A Krylov solver's preconditioner: a bare name, or a registered plugin with options.
#: A name needs no plugin: OpenFOAM is the judge of it when it runs.
OpenFoamPreconditionerField = Annotated[
    Union[  # noqa: UP007
        str, Annotated[Any, Keyed(PRECONDITIONERS, "openfoam", "type", key="preconditioner")]
    ],
    Field(examples=_PRECONDITIONERS),
]
