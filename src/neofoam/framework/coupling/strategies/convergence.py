# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Convergence measures of a coupling loop: :class:`CouplingConvergence`."""

from __future__ import annotations

from typing import Any, Literal, NamedTuple, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from neofoam.core.plugin_system import PluginSystem

from ..comm.channel import Data
from .precice_algorithms import precice_algorithms, xml


class StreamChange(NamedTuple):
    """What one stream sent in the previous and the current iteration, for a convergence check."""

    previous: Data
    current: Data


@PluginSystem.register(discriminator_variable="convergence", discriminator="type")
class CouplingConvergence(BaseModel):
    """Whether a coupling loop converged, by each stream's last change; a plugin family.

    ``data`` names the data field a measure compares (``T``), ``None`` for all of them.
    """

    model_config = ConfigDict(extra="forbid")
    data: Optional[str] = None

    def __call__(self, changes: list[StreamChange]) -> bool:
        """Whether the data converged, from ``changes``."""
        raise NotImplementedError

    def new_series(self) -> None:
        """A time step starts: a measure keeping state across iterations resets it."""


@CouplingConvergence.register
class RelativeConvergence(CouplingConvergence):
    """Converged once every array named ``data`` changes by less than ``limit`` (2-norms).

    Example::

        CouplingLoop("n", ("interface",), convergence=(RelativeConvergence(data="T", limit=1e-5),))
    """

    type: Literal["relative"] = "relative"
    data: str
    limit: float = Field(gt=0)

    def __call__(self, changes: list[StreamChange]) -> bool:
        return all(
            np.linalg.norm(np.asarray(change.current[name]) - np.asarray(change.previous[name]))
            <= self.limit * np.linalg.norm(change.current[name])
            for change in changes
            for name in change.current
            if name == self.data
        )


class _PreciceConvergence(CouplingConvergence):
    """A convergence measure of preCICE's (``cplscheme/impl``), one per stream of ``data``."""

    # preCICE's name of the measure; its other fields are the limits, named as the binding's
    type: str
    data: str
    _measures: dict[int, Any] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: Any) -> None:
        """Fail at load when NeoFOAM lacks preCICE's algorithms."""
        precice_algorithms(self.type)

    def new_series(self) -> None:
        """Start a new series of every stream's measure."""
        for measure in self._measures.values():
            measure.new_series()

    def __call__(self, changes: list[StreamChange]) -> bool:
        """Converged once every stream's ``data`` converged (2-norms over all its values)."""
        converged = True
        for index, change in enumerate(changes):
            if self.data not in change.current:
                continue
            measure = self._measures.get(index)
            if measure is None:
                module = precice_algorithms(self.type)
                measure = self._measures[index] = module.ConvergenceMeasure(
                    self.type, **self.model_dump(exclude={"type", "data"})
                )
            # every stream measured: a residual-relative measure keeps each one's first residual
            converged = (
                measure.measure(
                    np.ravel(np.asarray(change.previous[self.data], dtype=float)),
                    np.ravel(np.asarray(change.current[self.data], dtype=float)),
                )
                and converged
            )
        return converged


@CouplingConvergence.register
class AbsoluteConvergence(_PreciceConvergence):
    """preCICE's absolute measure: converged once ``|current - previous| <= limit``.

    Example::

        convergence: [{type: absolute, data: T, limit: 1.0e-6}]
    """

    type: Literal["absolute"] = "absolute"
    limit: float = Field(gt=0)


@CouplingConvergence.register
class ResidualRelativeConvergence(_PreciceConvergence):
    """preCICE's residual-relative measure: relative to the first change of the time step.

    Converged once the change is at most ``limit`` times the first change of the time step.

    Example::

        convergence: [{type: residual-relative, data: T, limit: 1.0e-3}]
    """

    type: Literal["residual-relative"] = "residual-relative"
    limit: float = Field(gt=0, le=1)


@CouplingConvergence.register
class AbsoluteOrRelativeConvergence(_PreciceConvergence):
    """preCICE's absolute-or-relative measure: whichever of the two converges first.

    Converged once the change is at most ``abs-limit`` or at most ``rel-limit`` times
    ``|current|``.

    Example::

        convergence: [{type: absolute-or-relative, data: T, abs-limit: 1e-8, rel-limit: 1e-5}]
    """

    type: Literal["absolute-or-relative"] = "absolute-or-relative"
    abs_limit: float = Field(gt=0, validation_alias=xml("abs-limit"))
    rel_limit: float = Field(gt=0, le=1, validation_alias=xml("rel-limit"))
