# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Ginkgo linear solvers NeoN runs, by their Ginkgo names.

Nothing is checked for the matrix or the pairing: Ginkgo reports what it cannot run.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neofoam.core.field_metadata import advanced
from neofoam.linear_solvers.base import (
    OPEN,
    PRECONDITIONERS,
    LinearSolverPlugin,
    MaxIter,
    MinIter,
    RelTol,
    RunsOnGinkgo,
    Tolerance,
    linear_solver,
    plugin_key,
)
from neofoam.linear_solvers.ginkgo.preconditioners import GinkgoBackend, GinkgoPreconditionerField

# The Ginkgo solvers NeoN's Ginkgo backend builds from a ``type`` entry.
_SOLVER_TYPES = ["solver::Cg", "solver::Bicg", "solver::Bicgstab", "solver::Gmres", "solver::Ir"]


def check_config_file(block: Any) -> Any:
    """``block`` as given; a ``configFile`` anywhere but alone on ``solver Ginkgo`` raises.

    The file defines the whole solver, so only ``solver Ginkgo`` reads it, and no
    ``type`` or ``preconditioner`` may stand beside it; the controls may, as the
    criteria. Use it before a block may fall back to an open dictionary, which would
    keep the ``configFile`` no plugin reads. Stateless and thread-safe.

    Example::

        check_config_file({"solver": "GAMG", "configFile": "p.json"})  # ValueError
    """
    if not isinstance(block, dict) or "configFile" not in block:
        return block
    if block.get("solver") != "Ginkgo":
        raise ValueError(
            f"configFile is read only by 'solver Ginkgo', not by solver {block.get('solver')!r}"
        )
    beside = [key for key in ("type", "preconditioner") if key in block]
    if beside:
        raise ValueError(f"configFile defines the whole solver: {', '.join(beside)} beside it")
    return block


def solver_config(block: BaseModel, distributed: bool) -> dict[str, Any]:
    """A Ginkgo solver block under Ginkgo's type names, as the NeoN mapper reads a native one.

    Use it in the ``as_ginkgo_json`` of a solver plugin whose ``solver`` is Ginkgo's name and
    whose ``preconditioner`` is a :data:`GinkgoPreconditionerField`; declared fields and
    any other key are passed to Ginkgo as written. The controls stay as written: the
    mapper turns them into Ginkgo's criteria. So does a preconditioner name no plugin
    holds, ``none`` included: the mapper judges it. Stateless and thread-safe.

    Example::

        def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
            return solver_config(self, distributed)
    """
    settings = block.model_dump(exclude_none=True)
    settings.update(solver="Ginkgo", type=f"solver::{settings['solver']}")
    chosen = settings.get("preconditioner")
    plugin: Any = getattr(block, "preconditioner", None)
    if isinstance(chosen, str):
        named = PRECONDITIONERS.get(plugin_key("ginkgo", chosen))
        if named is None:
            return settings
        plugin = named()
    return {**settings, "preconditioner": cast(RunsOnGinkgo, plugin).as_ginkgo_json(distributed)}


@linear_solver
class Cg(LinearSolverPlugin):
    """Ginkgo conjugate gradient."""

    model_config = OPEN

    # NeoN's mapper runs OpenFOAM's GAMG solver as Cg preconditioned by Ginkgo's multigrid.
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {
        "PCG": {},
        "GAMG": {"preconditioner": "Multigrid"},
    }

    solver: Literal["Cg"] = "Cg"
    backend: GinkgoBackend = "ginkgo"
    tolerance: Tolerance
    relTol: RelTol
    maxIter: MaxIter
    minIter: MinIter
    preconditioner: GinkgoPreconditionerField = "none"

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """The block as ``solver::Cg``, its preconditioner as its Ginkgo config."""
        return solver_config(self, distributed)


@linear_solver
class Bicg(LinearSolverPlugin):
    """Ginkgo bi-conjugate gradient."""

    model_config = OPEN

    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"PBiCG": {}}

    solver: Literal["Bicg"] = "Bicg"
    backend: GinkgoBackend = "ginkgo"
    tolerance: Tolerance
    relTol: RelTol
    maxIter: MaxIter
    minIter: MinIter
    preconditioner: GinkgoPreconditionerField = "none"

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """The block as ``solver::Bicg``, its preconditioner as its Ginkgo config."""
        return solver_config(self, distributed)


@linear_solver
class Bicgstab(LinearSolverPlugin):
    """Ginkgo stabilized bi-conjugate gradient."""

    model_config = OPEN

    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"PBiCGStab": {}}

    solver: Literal["Bicgstab"] = "Bicgstab"
    backend: GinkgoBackend = "ginkgo"
    tolerance: Tolerance
    relTol: RelTol
    maxIter: MaxIter
    minIter: MinIter
    preconditioner: GinkgoPreconditionerField = "none"

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """The block as ``solver::Bicgstab``, its preconditioner as its Ginkgo config."""
        return solver_config(self, distributed)


@linear_solver
class Gmres(LinearSolverPlugin):
    """Ginkgo restarted GMRES."""

    model_config = OPEN

    solver: Literal["Gmres"] = "Gmres"
    backend: GinkgoBackend = "ginkgo"
    tolerance: Tolerance
    relTol: RelTol
    maxIter: MaxIter
    minIter: MinIter
    preconditioner: GinkgoPreconditionerField = "none"
    krylov_dim: Optional[int] = advanced(None, default_hint=100)
    flexible: Optional[bool] = advanced(None, default_hint=False)
    ortho_method: Optional[Literal["mgs", "cgs", "cgs2"]] = advanced(None, default_hint="mgs")

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """The block as ``solver::Gmres``, its preconditioner as its Ginkgo config."""
        return solver_config(self, distributed)


@linear_solver
class Ir(LinearSolverPlugin):
    """Ginkgo iterative refinement; its preconditioner is the inner solver."""

    model_config = OPEN

    # Its smoother has no Ginkgo setting: Ir runs its preconditioner, Jacobi unless named.
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"smoothSolver": {}}

    solver: Literal["Ir"] = "Ir"
    backend: GinkgoBackend = "ginkgo"
    tolerance: Tolerance
    relTol: RelTol
    maxIter: MaxIter
    minIter: MinIter
    preconditioner: GinkgoPreconditionerField = "Jacobi"
    relaxation_factor: Optional[float] = advanced(None, default_hint=1)

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """The block as ``solver::Ir``, its preconditioner as its Ginkgo config."""
        return solver_config(self, distributed)


# Registered last so the fallback is never the form's first arm.
@linear_solver
class Ginkgo(LinearSolverPlugin):
    """A block in Ginkgo's own terms, kept as written: a JSON ``configFile`` or a full
    ``type solver::Cg; preconditioner { type preconditioner::Jacobi; ... }`` dictionary.

    Use it for settings the named solvers do not cover. The preconditioner is an
    OpenFOAM word the mapper translates or a Ginkgo dictionary, kept as written like
    every other undeclared key. NeoN is its only judge.

    Example::

        Ginkgo.model_validate({"solver": "Ginkgo", "configFile": "cg.json"})
    """

    model_config = ConfigDict(**OPEN, title="Ginkgo dictionary or config file")

    solver: Literal["Ginkgo"] = "Ginkgo"
    backend: GinkgoBackend = "ginkgo"
    tolerance: Tolerance
    relTol: RelTol
    maxIter: MaxIter
    minIter: MinIter
    configFile: Optional[str] = Field(None, title="JSON file (relative to the case directory)")
    type: Optional[str] = Field(None, examples=_SOLVER_TYPES)

    @model_validator(mode="before")
    @classmethod
    def _config_file_alone(cls, data: Any) -> Any:
        """A ``configFile`` with a ``type`` or ``preconditioner`` beside it raises."""
        return check_config_file(data)
