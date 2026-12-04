# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Ginkgo preconditioners NeoN runs, by their Ginkgo names, and their Ginkgo configs."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal, Optional, Union, cast

from pydantic import BaseModel, Field, PlainSerializer, SerializationInfo, SerializeAsAny
from pydantic.json_schema import SkipJsonSchema

from neofoam.core.field_metadata import advanced, default_hints
from neofoam.linear_solvers.base import (
    OPEN,
    PRECONDITIONERS,
    Keyed,
    PreconditionerPlugin,
    preconditioner,
)

#: The ``backend`` field of a Ginkgo plugin: part of its key, never written to the file.
GinkgoBackend = Annotated[Literal["ginkgo"], Field(exclude=True), SkipJsonSchema()]

# The serialization context of a dump that is a Ginkgo config, not the file's block.
_GINKGO = "ginkgo"


def _namespaced(namespace: str) -> PlainSerializer:
    """Writes a ``type`` as Ginkgo's ``<namespace>::<type>`` in a dump for Ginkgo."""

    def serialize(value: str, info: SerializationInfo) -> str:
        return f"{namespace}::{value}" if info.context == _GINKGO else value

    return PlainSerializer(serialize)


#: The ``type`` of a Ginkgo preconditioner, written ``preconditioner::<type>`` for Ginkgo.
PreconditionerType = _namespaced("preconditioner")
_FactorizationType = _namespaced("factorization")


class _Schwarz(BaseModel):
    """Ginkgo's additive Schwarz around the preconditioner of each rank."""

    type: Literal["preconditioner::Schwarz"] = "preconditioner::Schwarz"
    local_solver: SerializeAsAny[BaseModel]


def _filled(plugin: BaseModel, written: tuple[str, ...]) -> BaseModel:
    """``plugin`` with the default hint of each unset option of ``written``."""
    hints = default_hints(type(plugin))
    unset = {name: hints[name] for name in written}
    return type(plugin).model_validate({**unset, **plugin.model_dump(exclude_none=True)})


def _on_ranks(config: BaseModel, distributed: bool) -> BaseModel:
    """``config``, wrapped in an additive Schwarz in a distributed run.

    A point or factorisation preconditioner cannot span MPI ranks; Schwarz applies it
    to each rank's block.
    """
    return _Schwarz(local_solver=config) if distributed else config


def _dump(config: BaseModel) -> dict[str, Any]:
    """A Ginkgo config model as the dictionary NeoN reads, without the unset options."""
    return config.model_dump(exclude_none=True, context=_GINKGO)


def ginkgo_config(plugin: BaseModel, distributed: bool) -> dict[str, Any]:
    """The Ginkgo config of a preconditioner plugin whose fields are Ginkgo's keys.

    Use it in the ``as_ginkgo_json`` of a preconditioner plugin declaring its ``type`` as
    :data:`PreconditionerType`; a distributed run wraps it in an additive Schwarz.
    Stateless and thread-safe.

    Example::

        def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
            return ginkgo_config(self, distributed)
    """
    return _dump(_on_ranks(plugin, distributed))


@preconditioner
class Jacobi(PreconditionerPlugin):
    """Point Jacobi, or block Jacobi with a block size above 1."""

    model_config = OPEN

    # Ginkgo's own default is 32, a block Jacobi: written with its hint when unset.
    written: ClassVar[tuple[str, ...]] = ("max_block_size",)
    # The OpenFOAM preconditioner NeoN's mapper runs as this one.
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"diagonal": {}}

    type: Annotated[Literal["Jacobi"], PreconditionerType] = "Jacobi"
    backend: GinkgoBackend = "ginkgo"
    max_block_size: Optional[int] = advanced(None, default_hint=1)
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)
    accuracy: Optional[float] = advanced(None, default_hint=0.1)
    aggregate_l1: Optional[bool] = advanced(None, default_hint=False)

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """``preconditioner::Jacobi`` with this plugin's options."""
        return ginkgo_config(_filled(self, self.written), distributed)


class ParIc(BaseModel, extra="allow"):
    """Ginkgo's ParIc: incomplete Cholesky by parallel fixed-point sweeps."""

    type: Annotated[Literal["ParIc"], _FactorizationType] = "ParIc"
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)
    iterations: Optional[int] = advanced(None, default_hint=0)


class IcFactorization(BaseModel, extra="allow"):
    """Ginkgo's Ic: the exact incomplete Cholesky without fill-in."""

    type: Annotated[Literal["Ic"], _FactorizationType] = "Ic"
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)
    algorithm: Optional[Literal["sparselib", "syncfree"]] = advanced(None, default_hint="sparselib")


class ParIlu(BaseModel, extra="allow"):
    """Ginkgo's ParIlu: incomplete LU by parallel fixed-point sweeps."""

    type: Annotated[Literal["ParIlu"], _FactorizationType] = "ParIlu"
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)
    iterations: Optional[int] = advanced(None, default_hint=0)


class IluFactorization(BaseModel, extra="allow"):
    """Ginkgo's Ilu: the exact incomplete LU without fill-in."""

    type: Annotated[Literal["Ilu"], _FactorizationType] = "Ilu"
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)
    algorithm: Optional[Literal["sparselib", "syncfree"]] = advanced(None, default_hint="sparselib")


@preconditioner
class Ic(PreconditionerPlugin):
    """Incomplete Cholesky."""

    model_config = OPEN

    # Ginkgo's own default is a ParIc that keeps one factor only.
    written: ClassVar[tuple[str, ...]] = ("factorization",)
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"DIC": {}}

    type: Annotated[Literal["Ic"], PreconditionerType] = "Ic"
    backend: GinkgoBackend = "ginkgo"
    factorization: Optional[
        Annotated[Union[ParIc, IcFactorization], Field(discriminator="type")]  # noqa: UP007
    ] = advanced(None, default_hint={"type": "ParIc"})

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """``preconditioner::Ic`` with its factorization."""
        return ginkgo_config(_filled(self, self.written), distributed)


@preconditioner
class Ilu(PreconditionerPlugin):
    """Incomplete LU."""

    model_config = OPEN

    # Ginkgo's own default too; written as the NeoN mapper writes it.
    written: ClassVar[tuple[str, ...]] = ("factorization",)
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"DILU": {}}

    type: Annotated[Literal["Ilu"], PreconditionerType] = "Ilu"
    backend: GinkgoBackend = "ginkgo"
    factorization: Optional[
        Annotated[Union[ParIlu, IluFactorization], Field(discriminator="type")]  # noqa: UP007
    ] = advanced(None, default_hint={"type": "ParIlu"})

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """``preconditioner::Ilu`` with its factorization."""
        return ginkgo_config(_filled(self, self.written), distributed)


class PgmCoarsening(BaseModel, extra="forbid"):
    """Pgm coarsening options of :class:`Multigrid`, under Ginkgo's own names."""

    max_iterations: Optional[int] = advanced(None, default_hint=15)
    max_unassigned_ratio: Optional[float] = advanced(None, default_hint=0.05)
    deterministic: Optional[bool] = advanced(None, default_hint=False)
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)


class _Pgm(PgmCoarsening):
    """A :class:`PgmCoarsening` as the ``mg_level`` entry of Ginkgo's multigrid."""

    type: Literal["multigrid::Pgm"] = "multigrid::Pgm"


class _Iterations(BaseModel):
    """Ginkgo's criterion that stops after a fixed number of iterations."""

    type: Literal["Iteration"] = "Iteration"
    max_iters: int


class _CgSweeps(BaseModel):
    """A fixed number of preconditioned Cg iterations, as a smoother or coarsest solver."""

    type: Literal["solver::Cg"] = "solver::Cg"
    preconditioner: SerializeAsAny[BaseModel]
    criteria: _Iterations


class _MultigridConfig(BaseModel, extra="allow"):
    """What :class:`Multigrid` derives of Ginkgo's ``solver::Multigrid`` config.

    The extra keys are the options :class:`Multigrid` holds under Ginkgo's names.
    """

    type: Literal["solver::Multigrid"] = "solver::Multigrid"
    min_coarse_rows: int
    mg_level: _Pgm
    pre_smoother: Optional[_CgSweeps]
    post_smoother: Optional[_CgSweeps]
    post_uses_pre: Optional[bool]
    coarsest_solver: Optional[_CgSweeps]
    # One cycle per application of the preconditioner.
    criteria: _Iterations = _Iterations(max_iters=1)


@preconditioner
class Multigrid(PreconditionerPlugin):
    """Algebraic multigrid with Pgm coarsening.

    The smoother is ``Cg``, a fixed number of Jacobi-preconditioned Cg iterations
    (``nPreSweeps``, ``nPostSweeps``), or ``Jacobi``, Ginkgo's own relaxed Jacobi
    (``smoother_iters``, ``smoother_relax``). The coarsest level is solved by
    ``nCoarsestSweeps`` such Cg iterations or by Ginkgo's direct LU. Ginkgo has no scaling
    of the coarse-grid correction; ``smoother_relax`` is its only relaxation.
    """

    model_config = OPEN

    # NeoN's mapper runs OpenFOAM's GAMG as this one: it takes these options of the solver
    # block, and the block keeps only its controls besides.
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"GAMG": {}}
    solver_options: ClassVar[tuple[str, ...]] = ("nCellsInCoarsestLevel", "nPreSweeps")
    solver_controls: ClassVar[frozenset[str]] = frozenset(
        {"tolerance", "relTol", "maxIter", "minIter", "minIterFactor", "checkFrequency"}
        | {"l1ScaledResidual", "coupled", "criteria"}
    )
    # Options written with their default hint when unset, as Ginkgo's own default differs.
    written: ClassVar[tuple[str, ...]] = (
        "nCellsInCoarsestLevel",
        "max_levels",
        "cycle",
        "smoother",
        "nPreSweeps",
        "coarsest_solver",
        "nCoarsestSweeps",
        "default_initial_guess",
    )
    # The options that are not Ginkgo's keys: ``as_ginkgo_json`` derives Ginkgo's entries of them.
    derived: ClassVar[set[str]] = {
        "type",
        "nCellsInCoarsestLevel",
        "coarsening",
        "smoother",
        "nPreSweeps",
        "nPostSweeps",
        "coarsest_solver",
        "nCoarsestSweeps",
    }

    type: Literal["Multigrid"] = "Multigrid"
    backend: GinkgoBackend = "ginkgo"
    nCellsInCoarsestLevel: Optional[int] = advanced(None, group="Hierarchy", default_hint=64)
    max_levels: Optional[int] = advanced(None, group="Hierarchy", default_hint=10)
    cycle: Optional[Literal["v", "f", "w"]] = advanced(None, group="Hierarchy", default_hint="v")
    default_initial_guess: Optional[Literal["zero", "rhs", "provided"]] = advanced(
        None, group="Hierarchy", default_hint="zero"
    )
    smoother: Optional[Literal["Cg", "Jacobi"]] = advanced(
        None, group="Smoothing", default_hint="Cg"
    )
    nPreSweeps: Optional[int] = advanced(None, group="Smoothing", default_hint=1)
    nPostSweeps: Optional[int] = advanced(
        None, group="Smoothing", description="Unset, the post smoother is the pre smoother."
    )
    smoother_iters: Optional[int] = advanced(None, group="Smoothing", default_hint=1)
    smoother_relax: Optional[float] = advanced(None, group="Smoothing", default_hint=0.9)
    mid_case: Optional[Literal["standalone", "both", "pre_smoother", "post_smoother"]] = advanced(
        None, group="Smoothing", default_hint="standalone"
    )
    coarsest_solver: Optional[Literal["Cg", "Direct"]] = advanced(
        None, group="Coarsest level", default_hint="Cg"
    )
    nCoarsestSweeps: Optional[int] = advanced(None, group="Coarsest level", default_hint=8)
    coarsening: Optional[PgmCoarsening] = advanced(None, group="Pgm coarsening")

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """``solver::Multigrid``: one cycle of Pgm multigrid per application.

        The Cg smoother is not Ginkgo's Ir: NeoN reads every ``solver`` key as its
        backend word, so Ir's inner solver cannot be nested. A sweep count of 0 would
        never run it, so it is raised to 1.
        """
        filled = cast(Multigrid, _filled(self, self.written))
        jacobi = _on_ranks(_filled(Jacobi(), Jacobi.written), distributed)

        def cg(chosen: Optional[str], sweeps: Optional[int]) -> Optional[_CgSweeps]:
            if chosen != "Cg" or sweeps is None:
                return None
            return _CgSweeps(preconditioner=jacobi, criteria=_Iterations(max_iters=max(1, sweeps)))

        post_smoother = cg(filled.smoother, filled.nPostSweeps)
        config = _MultigridConfig(
            min_coarse_rows=filled.nCellsInCoarsestLevel,
            mg_level=_Pgm(**dict(filled.coarsening or {})),
            pre_smoother=cg(filled.smoother, filled.nPreSweeps),
            post_smoother=post_smoother,
            post_uses_pre=None if post_smoother is None else False,
            coarsest_solver=cg(filled.coarsest_solver, filled.nCoarsestSweeps),
        )
        # An option written under Ginkgo's own name reaches Ginkgo as written and wins
        # over the one derived for it.
        return {**_dump(config), **filled.model_dump(exclude_none=True, exclude=self.derived)}


#: A Ginkgo solver's preconditioner: a bare name, or a registered plugin with options.
GinkgoPreconditionerField = Union[  # noqa: UP007
    str, Annotated[Any, Keyed(PRECONDITIONERS, "ginkgo", "type")]
]
