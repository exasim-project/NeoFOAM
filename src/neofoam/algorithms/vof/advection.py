# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advection-only VoF: transport ``alpha`` with MULES in a prescribed velocity."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Protocol, cast

import numpy as np
import pybFoam as pyf

from neofoam.algorithms.solution_loop.config import SMALL, VoFTimeControlConfig

from ._openfoam_backend import _OpenFOAMBackend

Backend = Literal["openfoam", "neon"]

VelocityFunction = Callable[[np.ndarray, float], np.ndarray]
"""A prescribed velocity ``U(x, t)``: cell centres ``(n, 3)`` and time to ``(n, 3)``."""


@dataclass(frozen=True)
class AdvectionResult:
    """``alpha`` at the start time and at every write time of one run.

    ``alpha[i]`` is the internal field at ``times[i]``; ``cell_volumes`` are the
    mesh cell volumes, so ``alpha @ cell_volumes`` is the phase volume per write
    time. Plain numpy: it holds no reference to the run's mesh.

    Example::

        result = advect(case, "openfoam")
        volume_drift = result.alpha @ result.cell_volumes - result.alpha[0] @ result.cell_volumes
    """

    times: np.ndarray
    alpha: np.ndarray
    cell_volumes: np.ndarray


class AlphaTransport(Protocol):
    """One time step of alpha transport, on a backend's own fields.

    :func:`create_transport` builds one; :func:`run_time_loop` drives it. Implement
    it, typically by wrapping a created transport, to change what one time step
    does (two alpha solves per step, say) while keeping advectorVoF's time loop.
    ``courant_numbers`` gives the flow and interface Courant numbers of the current time
    step, ``scale_flux`` sets ``phi = factor*phi0`` from the start-time flux ``phi0``;
    ``advance`` runs one alpha solve over the current time step.

    Example::

        class TwoSolves:
            def __init__(self, transport: AlphaTransport) -> None:
                self._transport = transport

            def advance(self) -> None:
                self._transport.advance()
                self._transport.advance()

            ...  # the other methods delegate to self._transport
    """

    def alpha(self) -> np.ndarray: ...
    def cell_volumes(self) -> np.ndarray: ...
    def courant_numbers(self) -> tuple[float, float]: ...
    def advance(self) -> None: ...
    def write(self) -> None: ...
    def scale_flux(self, factor: float) -> None: ...


@dataclass
class FluxModulation:
    """advectorVoF's time dependence of the initial flux (its ``isoAdvector`` dict).

    ``period`` gives ``phi = phi0*cos(2 pi (t + dt/2)/period)`` and ``spirallingFlow``
    ``phi = phi0*cos(pi (t + dt/2)/spirallingFlow)``, with ``t`` the start of the step;
    ``reverseTime`` negates ``phi0`` once ``t >= reverseTime``.

    :func:`run_time_loop` reads it once per run and asks it for each step's
    ``phi/phi0``; read it yourself only to drive a flux outside that loop. It is
    stateful: ``reverseTime`` flips ``sign`` once, so call :meth:`factor` once per
    step, in time order.

    Example::

        modulation = FluxModulation.read()
        if modulation is not None:
            transport.scale_flux(modulation.factor(runtime.value(), runtime.deltaTValue()))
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
    case: Path,
    backend: Backend = "openfoam",
    executor: str = "Serial",
    write: bool = False,
    velocity: VelocityFunction | None = None,
) -> AdvectionResult:
    """Advect the case's ``alpha.<phase>`` from ``startTime`` to ``endTime``.

    The equivalent of TwoPhaseFlow's ``advectorVoF`` with its MULES scheme: no momentum and
    no pressure, only the phase fraction moving through the flux of ``U``; use the
    ``incompressibleVoF`` solver for a two-phase flow. ``backend`` is ``"openfoam"``
    (OpenFOAM's MULES through pybFoam) or ``"neon"`` (the NeoN kernels on the ``Serial``,
    ``CPU`` or ``GPU`` ``executor``); both run the ``alphaEqn.H`` loop of
    :mod:`neofoam.algorithms.mules` in the same time loop. ``write`` also writes
    ``alpha.<phase>`` at the write times. ``velocity`` replaces ``U`` by
    ``U(cell centres, t)`` at the middle of every step (openfoam backend only).

    Read from the case, which must be meshed:

    * ``<startTime>/alpha.<phase>`` and ``<startTime>/U``, or ``phi`` when it has one.
    * The ``alpha.<phase>`` solver dict of ``system/fvSolution``, once at the start
      (:class:`~neofoam.algorithms.mules.MulesAlphaControls`).
    * The ``isoAdvector`` dict there, advectorVoF's time-dependent flux
      (:class:`FluxModulation`).
    * The time controls of ``system/controlDict``. ``adjustTimeStep yes`` follows
      advectorVoF's undamped ``setDeltaT.H``, whose interface Courant number counts cells
      with ``0.01 < alpha < 0.99``.

    The MULES source is interFoam's ``Su = 0``, not advectorVoF's
    ``Su = div(phi)*min(alpha, 1)``: the two agree when ``phi`` is divergence-free. The neon
    backend solves the ``MULESCorr`` predictor with Ginkgo, so it agrees with the openfoam
    one to the solver tolerance there, and raises ``NotImplementedError`` for a case its
    kernels do not implement (``check_neon_mules_case``).

    One call per process: a run constructs the process's one ``Foam::Time``, and the neon
    backend initializes Kokkos. The working directory is the case meanwhile, and function
    objects are disabled.

    Example::

        result = advect(Path("discUniFlow"), "neon", "GPU")
        print(result.times, result.alpha.shape)
    """
    with _working_directory(case):
        # Foam::Time keeps a reference to the argList: it must outlive the run.
        arg_list = pyf.argList(["advect", "-noFunctionObjects"])
        runtime = pyf.Time(arg_list)
        transport = create_transport(runtime, backend, executor, velocity)
        return run_time_loop(runtime, transport, write)


@contextmanager
def _working_directory(case: Path) -> Iterator[None]:
    """Run inside ``case``: pybFoam and the dictionary readers resolve paths from there."""
    previous = Path.cwd()
    os.chdir(case)
    try:
        yield
    finally:
        os.chdir(previous)


def create_transport(
    runtime: pyf.Time,
    backend: Backend,
    executor: str = "Serial",
    velocity: VelocityFunction | None = None,
) -> AlphaTransport:
    """The backend's alpha transport, on the already constructed ``runtime``.

    Use :func:`advect` to run a case; build the transport yourself only to wrap it
    (see :class:`AlphaTransport`) before :func:`run_time_loop`. Call it with the case
    as the working directory; ``backend``, ``executor`` and ``velocity`` are those of
    :func:`advect`. The neon backend initializes Kokkos: one transport per process.

    Example::

        runtime = pyf.Time(pyf.argList(["advect", "-noFunctionObjects"]))
        transport = create_transport(runtime, "neon", "GPU")
    """
    alpha_name = _alpha_field_name(Path(str(runtime.timeName())))
    if backend == "openfoam":
        return _OpenFOAMBackend(runtime, alpha_name, velocity)
    if backend == "neon":
        if velocity is not None:
            raise NotImplementedError(
                "a prescribed velocity function needs the flux on the NeoN executor "
                "refreshed every step, which the NeoFOAM bindings cannot do yet "
                "(no host-to-device copy for a surface field); use backend='openfoam'"
            )
        # Imported here: the openfoam backend does not need the NeoN bindings.
        from ._neon_backend import _NeoNBackend  # noqa: PLC0415

        return _NeoNBackend(runtime, alpha_name, executor)
    raise ValueError(f"unknown backend {backend!r}: expected 'openfoam' or 'neon'")


def _alpha_field_name(start_time_dir: Path) -> str:
    """The one ``alpha.<phase>`` field of the start time directory."""
    names = sorted(
        path.name for path in start_time_dir.glob("alpha.*") if not path.name.endswith(".orig")
    )
    if len(names) != 1:
        raise ValueError(
            f"expected exactly one alpha.<phase> field in {start_time_dir.resolve()}, found {names}"
        )
    return names[0]


def run_time_loop(
    runtime: pyf.Time, transport: AlphaTransport, write: bool = False
) -> AdvectionResult:
    """advectorVoF's time loop around ``transport``'s alpha step, to ``endTime``.

    Use :func:`advect` to run a case; call this only with a transport you wrapped
    (see :class:`AlphaTransport`). The time step, the flux modulation and the write
    times are :func:`advect`'s, read from the case in the working directory.

    Example::

        result = run_time_loop(runtime, TwoSolves(create_transport(runtime, "openfoam")))
    """
    # Validated: adjustTimeStep yes needs maxAlphaCo, which has no default.
    controls = VoFTimeControlConfig.load()
    modulation = FluxModulation.read()
    volumes = transport.cell_volumes()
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
            if write:
                transport.write()

    return AdvectionResult(np.array(times), np.array(alphas), volumes)


def _set_delta_t(
    runtime: pyf.Time, transport: AlphaTransport, controls: VoFTimeControlConfig
) -> None:
    """advectorVoF's ``setDeltaT.H``: undamped, limited by both Courant numbers."""
    if not controls.adjustTimeStep:
        return
    co_num, alpha_co_num = transport.courant_numbers()
    factor = min(
        controls.maxCo / (co_num + SMALL),
        cast(float, controls.maxAlphaCo) / (alpha_co_num + SMALL),
    )
    runtime.setDeltaT(min(factor * runtime.deltaTValue(), controls.maxDeltaT))
