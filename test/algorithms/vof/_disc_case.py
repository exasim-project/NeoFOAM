# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A disc of water in a uniform diagonal flow on a 32x32 2D box, for the advection-only runs.

40 steps of 0.005 (cell Courant number 0.16 in x), written at 0.1 and 0.2, MULES with
``nAlphaCorr 2``, one sub-cycle and no ``MULESCorr``. Closed, the walls carry zero velocity, so
no flux crosses them and the alpha volume is conserved; the disc stays clear of them. Open, the
walls carry the flow's velocity and alpha is ``inletOutlet``, and the disc starts near the
outflow, so part of it leaves the box by the end time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from _templates.control import CONTROL

from neofoam.fields.bc import EmptyBC, FixedValueBC, InletOutletBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    Dim,
    Patch,
    Pipeline,
    block_mesh,
    box,
    field,
    from_template,
    patch,
    write,
)

_PARITY = Path(__file__).parent / "cases" / "parity"
_N = 32
# Sub-cells per cell and direction that sample the disc.
_N_SUB = 8
_RADIUS = 0.15

#: The flow's uniform velocity.
U0 = (1.0, 0.5, 0.0)

_MESH = box(
    n=(_N, _N, 1),
    dims=(1.0, 1.0, 1 / _N),
    patches={
        "walls": Patch("yMax", "xMin", "xMax", "yMin", type="wall"),
        "frontAndBack": Patch("zMin", "zMax", type="empty"),
    },
)

_CONTROL = CONTROL | {
    "application": "none",
    "endTime": 0.2,
    "deltaT": 0.005,
    "writeControl": "runTime",
    "writeInterval": 0.1,
    "writePrecision": 17,
    "adjustTimeStep": False,
    "maxCo": 1,
    "maxAlphaCo": 0.2,
    "maxDeltaT": 1,
}

_ALPHA_CONTROLS = {
    "nAlphaCorr": 2,
    "nAlphaSubCycles": 1,
    "MULESCorr": False,
    "solver": "smoothSolver",
    "smoother": "symGaussSeidel",
    "tolerance": 1e-12,
    "relTol": 0,
}


def _disc(centre: tuple[float, float]) -> Callable[[Any], np.ndarray]:
    """The volume fraction of a disc in each cell, sampled on sub-cells."""

    def fractions(mesh: Any) -> np.ndarray:
        centres = np.asarray(mesh.C().internalField())[:, :2]
        offsets = ((np.arange(_N_SUB) + 0.5) / _N_SUB - 0.5) / _N
        subcells = centres[:, None, None, :] + np.stack(np.meshgrid(offsets, offsets), axis=-1)
        return (np.linalg.norm(subcells - centre, axis=-1) < _RADIUS).mean(axis=(1, 2))

    return fractions


def disc_case(
    alpha: Mapping[str, object] | None = None,
    control: Mapping[str, object] | None = None,
    ddt: str = "Euler",
    open_box: bool = False,
) -> Pipeline:
    """The meshed case, with changes to the alpha solver dict, controlDict and ddt scheme."""
    if open_box:
        centre, wall_velocity = (0.75, 0.6), U0
        wall_alpha: Any = InletOutletBC(inletValue=0.0, value=0.0)
    else:
        centre, wall_velocity = (0.3, 0.35), (0.0, 0.0, 0.0)
        wall_alpha = ZeroGradientBC()
    controls = {**_ALPHA_CONTROLS, **(alpha or {})}
    return (
        from_template(_PARITY)
        | write("system/controlDict", _CONTROL | dict(control or {}))
        | patch("system/fvSolution", {f'solvers."alpha.*".{key}': v for key, v in controls.items()})
        | patch("system/fvSchemes", {("ddtSchemes", "default"): ddt})
        | block_mesh(_MESH)
        | field(
            "U",
            dimensions=Dim.VELOCITY,
            internal=U0,
            bc={"walls": FixedValueBC(value=wall_velocity), "frontAndBack": EmptyBC()},
        )
        | field(
            "alpha.water",
            dimensions=Dim.NONE,
            internal=_disc(centre),
            bc={"walls": wall_alpha, "frontAndBack": EmptyBC()},
            precision=17,
        )
    )
