# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advect with the openfoam backend in the velocity ``U0 cos(2 pi t/period)``.

The oracle for the ``isoAdvector { period }`` flux: the same flow, but as a
prescribed velocity function, which the backend evaluates at the middle of each
step and turns into ``phi = fvc::flux(U)``.

Arguments, through ``_helpers.run_worker``: ``<period> <Ux> <Uy> <Uz>``.
"""

import math
import sys
from pathlib import Path

import numpy as np
from _worker import emit

from neofoam.algorithms.vof import advect


def _main(period: float, u0: np.ndarray) -> None:
    def velocity(cell_centres: np.ndarray, time: float) -> np.ndarray:
        return np.tile(u0 * math.cos(2.0 * math.pi * time / period), (len(cell_centres), 1))

    result = advect(Path.cwd(), "openfoam", velocity=velocity)
    emit({"times": result.times.tolist(), "alpha": result.alpha.tolist()})


if __name__ == "__main__":
    _main(float(sys.argv[1]), np.array([float(v) for v in sys.argv[2:5]]))
