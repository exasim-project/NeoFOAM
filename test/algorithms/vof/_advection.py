# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advection-only VoF: transport ``alpha`` with MULES in a prescribed velocity."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Protocol, cast

import numpy as np
import pybFoam as pyf

from neofoam.algorithms.solution_loop.config import SMALL
from neofoam.solver.incompressibleVoF.configs import ControlDictConfig

from ._neon_backend import _NeoNBackend
from ._openfoam_backend import VelocityFunction, _OpenFOAMBackend

Backend = Literal["openfoam", "neon"]


@dataclass(frozen=True)
class AdvectionResult:
    """``alpha`` at the start time and at every write time of one run.

    ``alpha[i]`` is the internal field at ``times[i]``, so ``alpha @ cell_volumes`` is the
    phase volume per write time.
    """

    times: np.ndarray
    alpha: np.ndarray
    cell_volumes: np.ndarray


class AlphaTransport(Protocol):
    """One time step of alpha transport, on a backend's own fields.

    ``courant_numbers`` gives the flow and interface Courant numbers of the current time
    step, ``scale_flux`` sets ``phi = factor*phi0`` from the start-time flux ``phi0``;
    ``advance`` runs one alpha solve over the current time step.
    """

    def alpha(self) -> np.ndarray: ...
    def cell_volumes(self) -> np.ndarray: ...
    def courant_numbers(self) -> tuple[float, float]: ...
    def advance(self) -> None: ...
    def scale_flux(self, factor: float) -> None: ...


@dataclass
class FluxModulation:
    """advectorVoF's time dependence of the initial flux (its ``isoAdvector`` dict).

    ``period`` gives ``phi = phi0*cos(2 pi (t + dt/2)/period)`` and ``spirallingFlow``
    ``phi = phi0*cos(pi (t + dt/2)/spirallingFlow)``, with ``t`` the start of the step;
    ``reverseTime`` negates ``phi0`` once ``t >= reverseTime``.

    Stateful: ``reverseTime`` flips ``sign`` once, so call :meth:`factor` once per step, in
    time order.
    """

    period: float
    spiralling_flow: float
    reverse_time: float
    sign: float = 1.0

    @classmethod
    def read(cls) -> Optional[FluxModulation]:
        """The case's modulation, or ``None`` when the flux is constant in time."""
        fv_solution = pyf.dictionary.read("system/fvSolution")
        if not fv_solution.found("isoAdvector"):
            return None
        controls = fv_solution.subDict("isoAdvector")
        modulation = cls(
            period=float(controls.getOrDefault[float]("period", 0.0)),
            spiralling_flow=float(controls.getOrDefault[float]("spirallingFlow", 0.0)),
            reverse_time=float(controls.getOrDefault[float]("reverseTime", 0.0)),
        )
        if max(modulation.period, modulation.spiralling_flow, modulation.reverse_time) <= 0:
            return None
        return modulation

    def factor(self, time: float, delta_t: float) -> float:
        """``phi/phi0`` for the step from ``time`` of length ``delta_t``."""
        if self.reverse_time > 0 and time >= self.reverse_time:
            self.sign = -self.sign
            self.reverse_time = -1.0
        # advectorVoF's operation order, so the cosine is the same double; negating
        # phi0 or the factor is exact, so phi is bitwise advectorVoF's.
        factor = self.sign
        if self.period > 0:
            factor = self.sign * math.cos(2.0 * math.pi * (time + 0.5 * delta_t) / self.period)
        if self.spiralling_flow > 0:
            factor = self.sign * math.cos(math.pi * (time + 0.5 * delta_t) / self.spiralling_flow)
        return factor


def advect(
    backend: Backend, executor: str = "Serial", velocity: Optional[VelocityFunction] = None
) -> AdvectionResult:
    """Advect ``alpha.water`` of the case in the working directory to ``endTime``.

    The equivalent of TwoPhaseFlow's ``advectorVoF`` with its MULES scheme: no momentum and
    no pressure, only the phase fraction moving through the flux of ``U``. ``velocity``
    replaces ``U`` by ``U(cell centres, t)`` at the middle of every step (openfoam only).

    The MULES source is interFoam's ``Su = 0``, not advectorVoF's
    ``Su = div(phi)*min(alpha, 1)``: the two agree when ``phi`` is divergence-free.

    One call per process: a run constructs the process's one ``Foam::Time``, and the neon
    backend initializes Kokkos.
    """
    # Foam::Time keeps a reference to the argList: it must outlive the run.
    arg_list = pyf.argList(["advect", "-noFunctionObjects"])
    runtime = pyf.Time(arg_list)
    return run_time_loop(runtime, create_transport(runtime, backend, executor, velocity))


def create_transport(
    runtime: pyf.Time,
    backend: Backend,
    executor: str = "Serial",
    velocity: Optional[VelocityFunction] = None,
) -> AlphaTransport:
    """The backend's alpha transport; wrap it to change what one time step does."""
    if backend == "openfoam":
        return _OpenFOAMBackend(runtime, "alpha.water", velocity)
    if velocity is not None:
        raise NotImplementedError("a velocity function needs backend='openfoam'")
    return _NeoNBackend(runtime, "alpha.water", executor)


def run_time_loop(runtime: pyf.Time, transport: AlphaTransport) -> AdvectionResult:
    """advectorVoF's time loop around ``transport``'s alpha step, to ``endTime``."""
    controls = ControlDictConfig.load()
    modulation = FluxModulation.read()
    times = [runtime.value()]
    alphas = [transport.alpha()]

    _set_delta_t(runtime, transport, controls)
    while runtime.run():
        _set_delta_t(runtime, transport, controls)
        if modulation is not None:
            transport.scale_flux(modulation.factor(runtime.value(), runtime.deltaTValue()))
        runtime.increment()
        transport.advance()
        if runtime.outputTime():
            times.append(runtime.value())
            alphas.append(transport.alpha())

    return AdvectionResult(np.array(times), np.array(alphas), transport.cell_volumes())


def _set_delta_t(runtime: pyf.Time, transport: AlphaTransport, controls: ControlDictConfig) -> None:
    """advectorVoF's ``setDeltaT.H``: undamped, limited by both Courant numbers."""
    if not controls.adjustTimeStep:
        return
    co_num, alpha_co_num = transport.courant_numbers()
    factor = min(
        controls.maxCo / (co_num + SMALL),
        cast(float, controls.maxAlphaCo) / (alpha_co_num + SMALL),
    )
    runtime.setDeltaT(min(factor * runtime.deltaTValue(), controls.maxDeltaT))
