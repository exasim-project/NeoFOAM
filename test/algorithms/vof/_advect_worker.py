# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""One advection run of the case on a backend; emits ``times``, ``alpha`` and ``cell_volumes``.

Arguments, through ``_helpers.run_worker``: ``<openfoam|neon> <executor>``, then one of

- nothing: ``advect`` as it is.
- ``two_passes <rescale>``: two alpha solves per time step, the second at ``rescale*phi``, as
  interFoam with ``nOuterCorrectors 2``. ``phi`` is restored before the next step.
- ``velocity <period>``: ``U cos(2 pi t/period)`` as a prescribed velocity instead of a scaled
  flux.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
from _worker import emit

from algorithms.vof._disc_case import U0
from neofoam.algorithms.vof import (
    AdvectionResult,
    AlphaTransport,
    advect,
    create_transport,
    run_time_loop,
)


class _TwoPasses:
    """``transport`` with two alpha solves per ``advance``, the second at ``rescale*phi``."""

    def __init__(self, transport: AlphaTransport, rescale: float) -> None:
        self._transport = transport
        self._rescale = rescale
        self._factor = 1.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._transport, name)

    def scale_flux(self, factor: float) -> None:
        self._factor = factor
        self._transport.scale_flux(factor)

    def advance(self) -> None:
        self._transport.advance()
        if self._rescale != 1.0:
            self._transport.scale_flux(self._rescale * self._factor)
        self._transport.advance()
        if self._rescale != 1.0:
            self._transport.scale_flux(self._factor)


def _two_passes(backend: Any, executor: str, rescale: str) -> AdvectionResult:
    # Foam::Time keeps a reference to the argList: it must outlive the run.
    arg_list = pyf.argList(["advect", "-noFunctionObjects"])
    runtime = pyf.Time(arg_list)
    transport = create_transport(runtime, backend, executor)
    return run_time_loop(runtime, _TwoPasses(transport, float(rescale)))


def _velocity(backend: Any, executor: str, period: str) -> AdvectionResult:
    def velocity(cell_centres: np.ndarray, time: float) -> np.ndarray:
        factor = math.cos(2.0 * math.pi * time / float(period))
        return np.tile(np.array(U0) * factor, (len(cell_centres), 1))

    return advect(Path.cwd(), backend, executor, velocity=velocity)


def _main(backend: Any, executor: str, mode: str = "advect", value: str = "") -> None:
    if mode == "two_passes":
        result = _two_passes(backend, executor, value)
    elif mode == "velocity":
        result = _velocity(backend, executor, value)
    else:
        result = advect(Path.cwd(), backend, executor)
    emit({name: values.tolist() for name, values in vars(result).items()})


if __name__ == "__main__":
    _main(*sys.argv[1:])
