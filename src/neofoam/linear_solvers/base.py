# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What every linear-solver and preconditioner plugin shares, whatever its backend."""

from __future__ import annotations

from typing import Any, Callable, ClassVar, Optional

from pydantic import BaseModel, ConfigDict

from neofoam.core.field_metadata import advanced
from neofoam.core.plugin_system import PluginSystem


@PluginSystem.register(discriminator_variable="entry", discriminator="type", key=("backend",))
class Preconditioner(BaseModel):
    """The family of the preconditioners with options, selected by ``type``.

    Subclass a backend's base such as :class:`OpenFoamPreconditioner`, which sets
    ``backend``, and decorate with ``@Preconditioner.register``; declared fields are the
    options, other keys are kept as written. ``(backend, type)`` is unique. A solver
    block holds a preconditioner as its bare name or as this dictionary. Nothing is
    checked against the solver: the backend reports an unusable choice when it runs.
    Instances are plain data and thread-safe; registration is not.

    Example::

        @Preconditioner.register
        class FoamMine(OpenFoamPreconditioner):
            type: Literal["mine"] = Field("mine", alias="preconditioner")
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    register: ClassVar[Callable[[type[Any]], type[Any]]]
    # The naming dialect of the plugin, such as "ginkgo" or "openfoam".
    backend: ClassVar[str]

    type: str


@PluginSystem.register(discriminator_variable="entry", discriminator="solver", key=("backend",))
class LinearSolver(BaseModel):
    """The family of the ``solvers.<field>`` blocks, selected by the ``solver`` key.

    Subclass a backend's base such as :class:`OpenFoamSolver`, which sets ``backend``, and
    decorate with ``@LinearSolver.register``. ``(backend, solver)`` is unique; a slice of
    a backend takes that backend's plugins. The controls here mean the same on every
    backend; keys a plugin does not declare are kept as written. Instances are plain
    data and thread-safe; registration is not.

    Example::

        @LinearSolver.register
        class FoamMine(OpenFoamSolver):
            solver: Literal["mine"] = "mine"
    """

    model_config = ConfigDict(extra="allow")

    register: ClassVar[Callable[[type[Any]], type[Any]]]
    # The naming dialect of the plugin, such as "ginkgo" or "openfoam".
    backend: ClassVar[str]

    solver: str
    tolerance: Optional[float] = None
    relTol: Optional[float] = None
    maxIter: Optional[int] = None
    minIter: Optional[int] = advanced(None)
