# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Ginkgo backend: a block in Ginkgo's own terms, as NeoN's fvSolution mapper reads it."""

from __future__ import annotations

from typing import ClassVar, Literal, Optional

from pydantic import ConfigDict, Field

from neofoam.linear_solvers.base import LinearSolver

# The Ginkgo solvers NeoN's Ginkgo backend builds from a ``type`` entry.
_SOLVER_TYPES = ["solver::Cg", "solver::Bicg", "solver::Bicgstab", "solver::Gmres", "solver::Ir"]


@LinearSolver.register
class GinkgoNative(LinearSolver):
    """A block in Ginkgo's own terms, kept as written: a JSON ``configFile`` or a full
    ``type solver::Cg; preconditioner { type preconditioner::Jacobi; ... }`` dictionary.

    Use it for a NeoN solver whose settings OpenFOAM's names do not cover. The
    preconditioner is an OpenFOAM word the mapper translates or a Ginkgo dictionary,
    kept as written like every other undeclared key. NeoN is its only judge.

    Example::

        GinkgoNative.model_validate({"solver": "Ginkgo", "configFile": "cg.json"})
    """

    model_config = ConfigDict(title="Ginkgo dictionary or config file")

    backend: ClassVar[str] = "ginkgo"

    solver: Literal["Ginkgo"] = "Ginkgo"
    configFile: Optional[str] = Field(None, title="JSON file (relative to the case directory)")
    type: Optional[str] = Field(None, examples=_SOLVER_TYPES)
