# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Ginkgo backend: the solvers and preconditioners NeoN runs, by their Ginkgo names."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FieldSerializationInfo,
    SerializeAsAny,
    field_serializer,
)
from typing_extensions import Self

from neofoam.core.field_metadata import advanced, default_hints
from neofoam.core.plugin_system import Registered
from neofoam.linear_solvers.base import LinearSolver, Preconditioner

_PLUGINS = Registered(Preconditioner, backend="ginkgo")
# The Ginkgo solvers NeoN's Ginkgo backend builds from a ``type`` entry.
_SOLVER_TYPES = ["solver::Cg", "solver::Bicg", "solver::Bicgstab", "solver::Gmres", "solver::Ir"]
# The serialization context of a dump that is a Ginkgo config, not the file's block.
_GINKGO = "ginkgo"


class _Namespaced(BaseModel):
    """Writes ``type`` as Ginkgo's ``<namespace>::<type>`` in a dump for Ginkgo."""

    namespace: ClassVar[str]

    @field_serializer("type", check_fields=False)
    def _ginkgo_type(self, value: str, info: FieldSerializationInfo) -> str:
        return f"{self.namespace}::{value}" if info.context == _GINKGO else value


class _Schwarz(BaseModel):
    """Ginkgo's additive Schwarz around the preconditioner of each rank."""

    type: Literal["preconditioner::Schwarz"] = "preconditioner::Schwarz"
    local_solver: SerializeAsAny[BaseModel]


class GinkgoPreconditioner(Preconditioner, _Namespaced):
    """Base of the Ginkgo preconditioners, written ``preconditioner Ic;``.

    Subclass it and decorate with ``@Preconditioner.register`` to add one: the fields are
    Ginkgo's keys, so NeoN gets the plugin's dump as ``preconditioner::<type>``, unless
    the plugin overrides ``config``. With options it is written
    ``preconditioner { type Multigrid; ... }``. Registration is not thread-safe.

    Example::

        @Preconditioner.register
        class Sor(GinkgoPreconditioner):
            type: Literal["Sor"] = "Sor"
    """

    backend: ClassVar[str] = "ginkgo"
    namespace: ClassVar[str] = "preconditioner"
    # Options written with their default hint when unset, as Ginkgo's own default differs.
    written: ClassVar[tuple[str, ...]] = ()

    def _filled(self) -> Self:
        """The plugin with the default hint of each unset ``written`` option."""
        hints = default_hints(type(self))
        unset = {name: hints[name] for name in self.written}
        return type(self).model_validate({**unset, **self.model_dump(exclude_none=True)})

    def config(self, distributed: bool) -> BaseModel:
        """The Ginkgo config as a model, wrapped in an additive Schwarz in a distributed run.

        A point or factorisation preconditioner cannot span MPI ranks; Schwarz applies
        it to each rank's block.
        """
        return _Schwarz(local_solver=self._filled()) if distributed else self._filled()

    def to_ginkgo(self, distributed: bool) -> dict[str, Any]:
        """The Ginkgo config: the dump of ``config`` without the unset options."""
        return self.config(distributed).model_dump(exclude_none=True, context=_GINKGO)


@Preconditioner.register
class Jacobi(GinkgoPreconditioner):
    """Point Jacobi, or block Jacobi with a block size above 1."""

    # Ginkgo's own default is 32, a block Jacobi.
    written = ("max_block_size",)

    type: Literal["Jacobi"] = "Jacobi"
    max_block_size: Optional[int] = advanced(None, default_hint=1)
    skip_sorting: Optional[bool] = advanced(None, default_hint=False)
    accuracy: Optional[float] = advanced(None, default_hint=0.1)
    aggregate_l1: Optional[bool] = advanced(None, default_hint=False)


class _Factorization(_Namespaced, extra="allow"):
    """What Ginkgo's incomplete factorisations share; undeclared keys go to Ginkgo."""

    namespace: ClassVar[str] = "factorization"

    skip_sorting: Optional[bool] = advanced(None, default_hint=False)


class ParIc(_Factorization):
    """Ginkgo's ParIc: incomplete Cholesky by parallel fixed-point sweeps."""

    type: Literal["ParIc"] = "ParIc"
    iterations: Optional[int] = advanced(None, default_hint=0)


class IcFactorization(_Factorization):
    """Ginkgo's Ic: the exact incomplete Cholesky without fill-in."""

    type: Literal["Ic"] = "Ic"
    algorithm: Optional[Literal["sparselib", "syncfree"]] = advanced(None, default_hint="sparselib")


class ParIlu(_Factorization):
    """Ginkgo's ParIlu: incomplete LU by parallel fixed-point sweeps."""

    type: Literal["ParIlu"] = "ParIlu"
    iterations: Optional[int] = advanced(None, default_hint=0)


class IluFactorization(_Factorization):
    """Ginkgo's Ilu: the exact incomplete LU without fill-in."""

    type: Literal["Ilu"] = "Ilu"
    algorithm: Optional[Literal["sparselib", "syncfree"]] = advanced(None, default_hint="sparselib")


@Preconditioner.register
class Ic(GinkgoPreconditioner):
    """Incomplete Cholesky."""

    # Ginkgo's own default is a ParIc that keeps one factor only.
    written = ("factorization",)

    type: Literal["Ic"] = "Ic"
    factorization: Optional[
        Annotated[Union[ParIc, IcFactorization], Field(discriminator="type")]  # noqa: UP007
    ] = advanced(None, default_hint={"type": "ParIc"})


@Preconditioner.register
class Ilu(GinkgoPreconditioner):
    """Incomplete LU."""

    # Ginkgo's own default too; written as the NeoN mapper writes it.
    written = ("factorization",)

    type: Literal["Ilu"] = "Ilu"
    factorization: Optional[
        Annotated[Union[ParIlu, IluFactorization], Field(discriminator="type")]  # noqa: UP007
    ] = advanced(None, default_hint={"type": "ParIlu"})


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


@Preconditioner.register
class Multigrid(GinkgoPreconditioner):
    """Algebraic multigrid with Pgm coarsening.

    The smoother is ``Cg``, a fixed number of Jacobi-preconditioned Cg iterations
    (``nPreSweeps``, ``nPostSweeps``), or ``Jacobi``, Ginkgo's own relaxed Jacobi
    (``smoother_iters``, ``smoother_relax``). The coarsest level is solved by
    ``nCoarsestSweeps`` such Cg iterations or by Ginkgo's direct LU. Ginkgo has no scaling
    of the coarse-grid correction; ``smoother_relax`` is its only relaxation.
    """

    written = (
        "nCellsInCoarsestLevel",
        "max_levels",
        "cycle",
        "smoother",
        "nPreSweeps",
        "coarsest_solver",
        "nCoarsestSweeps",
        "default_initial_guess",
    )
    # The options that are not Ginkgo's keys: ``config`` derives Ginkgo's entries of them.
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

    def config(self, distributed: bool) -> BaseModel:
        """One cycle of Pgm multigrid per application.

        The Cg smoother is not Ginkgo's Ir: NeoN reads every ``solver`` key as its
        backend word, so Ir's inner solver cannot be nested. A sweep count of 0 would
        never run it, so it is raised to 1.
        """
        filled = self._filled()
        jacobi = Jacobi().config(distributed)

        def cg(chosen: Optional[str], sweeps: Optional[int]) -> Optional[_CgSweeps]:
            if chosen != "Cg" or sweeps is None:
                return None
            return _CgSweeps(preconditioner=jacobi, criteria=_Iterations(max_iters=max(1, sweeps)))

        post_smoother = cg(filled.smoother, filled.nPostSweeps)
        return _MultigridConfig(
            min_coarse_rows=filled.nCellsInCoarsestLevel,
            mg_level=_Pgm(**dict(filled.coarsening or {})),
            pre_smoother=cg(filled.smoother, filled.nPreSweeps),
            post_smoother=post_smoother,
            post_uses_pre=None if post_smoother is None else False,
            coarsest_solver=cg(filled.coarsest_solver, filled.nCoarsestSweeps),
            **filled.model_dump(exclude_none=True, exclude=self.derived),
        )


class GinkgoSolver(LinearSolver):
    """Base of the Ginkgo solvers, written ``solver Cg; preconditioner Ic; ...``.

    Subclass it and decorate with ``@LinearSolver.register`` to add one; declared fields
    and any other key are passed to Ginkgo as written. The preconditioner is a bare name
    or a registered one with its options. Nothing is checked for the matrix or the
    pairing: Ginkgo reports what it cannot run. Registration is not thread-safe.

    Example::

        Cg.model_validate({"solver": "Cg", "preconditioner": "Ic", "relTol": 0.05})
    """

    backend: ClassVar[str] = "ginkgo"

    preconditioner: Union[str, Annotated[GinkgoPreconditioner, _PLUGINS]] = "none"  # noqa: UP007

    def to_ginkgo(self, distributed: bool) -> dict[str, Any]:
        """The block under Ginkgo's type names, as the NeoN mapper reads a native block.

        The controls stay as written: the mapper turns them into Ginkgo's criteria. So
        does a preconditioner name no plugin holds, ``none`` included: the mapper judges it.
        """
        settings = self.model_dump(exclude_none=True)
        settings.update(solver="Ginkgo", type=f"solver::{self.solver}")
        chosen = self.preconditioner
        named: dict[str, Any] = {
            plugin.model_fields["type"].default: plugin for plugin in _PLUGINS.plugins()
        }
        if isinstance(chosen, str) and chosen not in named:
            return settings
        plugin = named[chosen]() if isinstance(chosen, str) else chosen
        return {**settings, "preconditioner": plugin.to_ginkgo(distributed)}


@LinearSolver.register
class Cg(GinkgoSolver):
    """Ginkgo conjugate gradient."""

    solver: Literal["Cg"] = "Cg"


@LinearSolver.register
class Bicg(GinkgoSolver):
    """Ginkgo bi-conjugate gradient."""

    solver: Literal["Bicg"] = "Bicg"


@LinearSolver.register
class Bicgstab(GinkgoSolver):
    """Ginkgo stabilized bi-conjugate gradient."""

    solver: Literal["Bicgstab"] = "Bicgstab"


@LinearSolver.register
class Gmres(GinkgoSolver):
    """Ginkgo restarted GMRES."""

    solver: Literal["Gmres"] = "Gmres"
    krylov_dim: Optional[int] = advanced(None, default_hint=100)
    flexible: Optional[bool] = advanced(None, default_hint=False)
    ortho_method: Optional[Literal["mgs", "cgs", "cgs2"]] = advanced(None, default_hint="mgs")


@LinearSolver.register
class Ir(GinkgoSolver):
    """Ginkgo iterative refinement; its preconditioner is the inner solver."""

    solver: Literal["Ir"] = "Ir"
    preconditioner: Union[str, Annotated[GinkgoPreconditioner, _PLUGINS]] = "Jacobi"  # noqa: UP007
    relaxation_factor: Optional[float] = advanced(None, default_hint=1)


# Registered last so the fallback is never the form's first arm.
@LinearSolver.register
class GinkgoNative(LinearSolver):
    """A block in Ginkgo's own terms, kept as written: a JSON ``configFile`` or a full
    ``type solver::Cg; preconditioner { type preconditioner::Jacobi; ... }`` dictionary.

    Use it for settings the named solvers do not cover. The preconditioner is an
    OpenFOAM word the mapper translates or a Ginkgo dictionary, kept as written like
    every other undeclared key. NeoN is its only judge.

    Example::

        GinkgoNative.model_validate({"solver": "Ginkgo", "configFile": "cg.json"})
    """

    model_config = ConfigDict(title="Ginkgo dictionary or config file")

    backend: ClassVar[str] = "ginkgo"

    solver: Literal["Ginkgo"] = "Ginkgo"
    configFile: Optional[str] = Field(None, title="JSON file (relative to the case directory)")
    type: Optional[str] = Field(None, examples=_SOLVER_TYPES)
