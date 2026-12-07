# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Accelerations of the data carried into a coupling iteration: :class:`CouplingAcceleration`."""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from neofoam.core.plugin_system import PluginSystem

from ..comm.channel import Data
from .precice_algorithms import precice_algorithms, xml


@PluginSystem.register(discriminator_variable="acceleration", discriminator="type")
class CouplingAcceleration(BaseModel):
    """Relaxes the data carried into an iteration, per exchange; a plugin family.

    It keeps state across iterations: give each exchange its own.
    """

    model_config = ConfigDict(extra="forbid")

    def __call__(self, sent: list[Data], iteration: int) -> list[Data]:
        """The relaxed ``sent`` for iteration ``iteration``."""
        raise NotImplementedError

    def converged(self, sent: list[Data]) -> None:
        """The time step's coupling ended: its last iteration sent ``sent``.

        An acceleration learning across time steps keeps it (preCICE's
        ``iterationsConverged``); the others ignore it.
        """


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


class IQNFilter(BaseModel):
    """The QR filter of IQN-ILS's least-squares system, preCICE's ``<filter type= limit=>``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["QR1", "QR1-absolute", "QR2", "QR3"] = "QR3"
    limit: float = Field(default=1e-2, gt=0)


class IQNPreconditioner(BaseModel):
    """How IQN-ILS scales each data, preCICE's ``<preconditioner type= ...>``.

    ``constant`` scales none (all factors 1).
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["constant", "value", "residual", "residual-sum"] = "residual-sum"
    freeze_after: int = Field(default=-1, ge=-1, validation_alias=xml("freeze-after"))
    update_on_threshold: bool = Field(default=True, validation_alias=xml("update-on-threshold"))


@CouplingAcceleration.register
class IQNILSAcceleration(CouplingAcceleration):
    """Interface quasi-Newton (least squares), preCICE's ``IQNILSAcceleration`` itself.

    Needs ``neofoam.precice_algorithms`` (NeoFOAM built with
    ``NEOFOAM_WITH_PRECICE_ALGORITHMS``). Options and defaults are preCICE's
    ``<acceleration:IQN-ILS>``. Each data field of each stream of the exchange is
    a preCICE data; ``data`` names the primary ones (none: all), the others follow
    their update (secondary data). The first data of every time step (iteration 1)
    passes unchanged. Iteration 2 of the first time step relaxes by
    ``initial-relaxation``; every later iteration is a quasi-Newton step.
    :meth:`converged` closes a time step (``iterationsConverged``) before the next
    one's iteration 1.

    Example::

        acceleration: {type: iqn-ils, time-windows-reused: 2, filter: {type: QR2, limit: 1e-3}}
    """

    type: Literal["iqn-ils"] = "iqn-ils"
    initial_relaxation: float = Field(
        default=0.1, gt=0, le=1, validation_alias=xml("initial-relaxation")
    )
    enforce_initial_relaxation: bool = Field(
        default=False, validation_alias=xml("enforce-initial-relaxation")
    )
    max_used_iterations: int = Field(default=100, gt=0, validation_alias=xml("max-used-iterations"))
    time_windows_reused: int = Field(default=10, ge=0, validation_alias=xml("time-windows-reused"))
    filter: IQNFilter = Field(default_factory=IQNFilter)
    preconditioner: IQNPreconditioner = Field(default_factory=IQNPreconditioner)
    data: Optional[list[str]] = Field(default=None, min_length=1)
    _iqn: Any = PrivateAttr(default=None)
    # what the last iteration took in, and whether converged() closed its time step
    _input: list[Any] = PrivateAttr(default_factory=list)
    _closed: bool = PrivateAttr(default=False)

    def model_post_init(self, context: Any) -> None:
        """Fail at load when NeoFOAM lacks preCICE's algorithms."""
        precice_algorithms(self.type)

    def __call__(self, sent: list[Data], iteration: int) -> list[Data]:
        values = _vectors(sent)
        if self._iqn is None:
            self._iqn = self._create([name for data in sent for name in sorted(data)], values)
            self._iqn.initialize(values)
            self._input = values
            return sent
        if iteration == 1:
            if not self._closed:
                raise RuntimeError(
                    f"acceleration '{self.type}': a time step starts before converged() closed "
                    "the last one"
                )
            # what the time step starts from passes, as preCICE sends a converged window's
            # values on; accelerated, it would be a pass of the window before, and the next
            # quasi-Newton step would return it
            self._closed = False
            self._input = values
            return sent
        self._input = list(self._iqn.accelerate(self._input, values))
        return _unflatten(np.concatenate(self._input), sent)

    def converged(self, sent: list[Data]) -> None:
        """Close the time step as preCICE does when its implicit scheme converges.

        preCICE (``BaseCouplingScheme::doImplicitStep``) then calls
        ``iterationsConverged`` instead of ``performAcceleration``, and this does the
        same, with preCICE's own code (the binding): the last iteration's pair, what it
        took in (``_input``, the last quasi-Newton step's values) and gave back
        (``sent``), primary and secondary data alike, goes into V and W; preCICE's
        ``iterationsConverged`` updates the QR factorisation, the secondary W and the
        columns of past time steps (``time-windows-reused``), and resets its
        preconditioner when asked. Nothing is relaxed: the time step ends with the
        last iteration's unrelaxed values, which the next time step starts from
        (iteration 1 passes them, as preCICE extrapolates a converged window's values
        constantly).

        One difference is the loop's, not this class's: the native loop runs one pass
        flagged final after the convergence measures hold, its data a quasi-Newton step
        of the converged iteration's, where preCICE stops at the converged iteration.
        With early convergence a time step therefore takes one iteration more and adds
        one column more to the history than in preCICE; at ``maxIterations`` the two
        agree.
        """
        if self._iqn is None:
            return
        self._iqn.converged(self._input, _vectors(sent))
        self._closed = True

    def _create(self, names: list[str], values: list[Any]) -> Any:
        """preCICE's IQN-ILS for the data ``names`` of the sizes of ``values``."""
        if self.data is not None and not set(self.data) & set(names):
            raise ValueError(
                f"acceleration '{self.type}': none of its data {self.data} is sent (the "
                f"exchange sends {sorted(set(names))})"
            )
        return precice_algorithms(self.type).IQNILS(
            sizes=[len(value) for value in values],
            primary=[self.data is None or name in self.data for name in names],
            initial_relaxation=self.initial_relaxation,
            enforce_initial_relaxation=self.enforce_initial_relaxation,
            max_used_iterations=self.max_used_iterations,
            time_windows_reused=self.time_windows_reused,
            filter=self.filter.type,
            filter_limit=self.filter.limit,
            preconditioner=self.preconditioner.type,
            freeze_after=self.preconditioner.freeze_after,
            update_on_threshold=self.preconditioner.update_on_threshold,
        )


def _vectors(sent: list[Data]) -> list[Any]:
    """Every data field of ``sent`` as a 1-d float array, in :func:`_flatten`'s order."""
    return [np.ravel(np.asarray(data[name], dtype=float)) for data in sent for name in sorted(data)]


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
