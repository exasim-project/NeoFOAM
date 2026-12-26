# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Accelerations of the data carried into a coupling iteration: :class:`CouplingAcceleration`."""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from neofoam.core.plugin_system import PluginSystem

from ..comm.channel import Data


@PluginSystem.register(discriminator_variable="acceleration", discriminator="type")
class CouplingAcceleration(BaseModel):
    """Relaxes the data carried into an iteration, per exchange; a plugin family.

    It keeps state across iterations: give each exchange its own.
    """

    model_config = ConfigDict(extra="forbid")

    def __call__(self, sent: list[Data], iteration: int) -> list[Data]:
        """The relaxed ``sent`` for iteration ``iteration``."""
        raise NotImplementedError


@CouplingAcceleration.register
class ConstantRelaxation(CouplingAcceleration):
    """``x = x_last + relaxation * (sent - x_last)``; :class:`AitkenRelaxation` adapts the factor.

    The first data of every time step (iteration 1) passes unchanged.

    Example::

        CouplingLoop("n", ("i",), acceleration={"i": ConstantRelaxation(relaxation=0.7)})
    """

    type: Literal["constant"] = "constant"
    relaxation: float = Field(gt=0, le=1)
    _last: Optional[Any] = PrivateAttr(default=None)

    def __call__(self, sent: list[Data], iteration: int) -> list[Data]:
        values = _flatten(sent)
        if iteration == 1:
            self._restart()
        if self._last is not None:
            residual = values - self._last
            values = self._last + self._factor(residual, iteration) * residual
        self._last = values
        return _unflatten(values, sent)

    def _restart(self) -> None:
        """Forget the time step before: a new one starts."""
        self._last = None

    def _factor(self, residual: Any, iteration: int) -> float:
        """The relaxation factor of ``residual`` in ``iteration``."""
        return self.relaxation


@CouplingAcceleration.register
class AitkenRelaxation(ConstantRelaxation):
    """Under-relaxes by Aitken's dynamic factor; for when a fixed factor converges slowly.

    The first relaxed iteration of every time step uses ``relaxation``; a
    ``max_relaxation`` keeps the factor within ``±max_relaxation`` (default: no bound).

    Example::

        CouplingLoop("n", ("i",), acceleration={"i": AitkenRelaxation(relaxation=0.5)})
    """

    type: Literal["aitken"] = "aitken"  # type: ignore[assignment]
    # no default bound: a slowly contracting interface needs a large factor (1 / (1 - rate));
    # a bound of 2 took coupled_slabs from 16 to 50 iterations a step
    max_relaxation: Optional[float] = Field(default=None, gt=0)
    _residual: Optional[Any] = PrivateAttr(default=None)
    _omega: float = PrivateAttr(default=0.0)

    def _restart(self) -> None:
        super()._restart()
        self._residual = None

    def _factor(self, residual: Any, iteration: int) -> float:
        previous, self._residual = self._residual, residual
        # a round-off previous residual would drive the factor to zero and stall the loop
        if previous is None or np.linalg.norm(previous) <= 1e-6 * np.linalg.norm(residual):
            self._omega = self.relaxation
            return self._omega
        change = residual - previous
        squared = float(change @ change)
        if squared > 0.0:
            self._omega *= -float(previous @ change) / squared
            if self.max_relaxation is not None:
                self._omega = float(np.clip(self._omega, -self.max_relaxation, self.max_relaxation))
        return self._omega


def _flatten(sent: list[Data]) -> Any:
    """All arrays of ``sent`` as one flat array, fields in name order."""
    arrays = [np.ravel(data[name]) for data in sent for name in sorted(data)]
    return np.concatenate(arrays) if arrays else np.zeros(0)


def _unflatten(values: Any, like: list[Data]) -> list[Data]:
    """The flat ``values`` back in the names and shapes of ``like``."""
    sizes = [np.size(data[name]) for data in like for name in sorted(data)]
    pieces = iter(np.split(values, np.cumsum(sizes)[:-1]))
    return [
        {name: next(pieces).reshape(np.shape(data[name])) for name in sorted(data)} for data in like
    ]
