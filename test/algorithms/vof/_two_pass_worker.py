# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advect with two alpha solves per time step, the second optionally at a rescaled flux.

What interFoam does with ``nOuterCorrectors 2``: both passes of a step start
from the step's old-time alpha, and a flux changed between them makes ``phiCN``
blend the two. With ``<rescale>`` the second pass runs at ``rescale*phi`` and
``phi`` is restored after it, before the next step.

Usage: ``python _two_pass_worker.py <case-dir> <openfoam|neon> <executor> <rescale|none> <out.npz>``
"""

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pybFoam as pyf

from neofoam.algorithms.vof import AlphaTransport, create_transport, run_time_loop


class _TwoPasses:
    """``transport`` with two alpha solves per ``advance``, the second at ``rescale*phi``."""

    def __init__(self, transport: AlphaTransport, rescale: Optional[float]) -> None:
        self._transport = transport
        self._rescale = rescale
        self._factor = 1.0

    def alpha(self) -> np.ndarray:
        return self._transport.alpha()

    def cell_volumes(self) -> np.ndarray:
        return self._transport.cell_volumes()

    def courant_numbers(self, delta_t: float) -> tuple[float, float]:
        return self._transport.courant_numbers(delta_t)

    def write(self) -> None:
        self._transport.write()

    def scale_flux(self, factor: float) -> None:
        self._factor = factor
        self._transport.scale_flux(factor)

    def advance(self) -> None:
        self._transport.advance()
        if self._rescale is not None:
            self._transport.scale_flux(self._rescale * self._factor)
        self._transport.advance()
        if self._rescale is not None:
            self._transport.scale_flux(self._factor)


def _main(case: Path, backend: str, executor: str, rescale: str, out: Path) -> None:
    os.chdir(case)
    # Foam::Time keeps a reference to the argList: it must outlive the run.
    arg_list = pyf.argList(["advect", "-noFunctionObjects"])
    runtime = pyf.Time(arg_list)
    transport = create_transport(runtime, backend, executor)  # type: ignore[arg-type]
    two_passes = _TwoPasses(transport, None if rescale == "none" else float(rescale))
    result = run_time_loop(runtime, two_passes)
    np.savez(out, times=result.times, alpha=result.alpha)


if __name__ == "__main__":
    _main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]))
