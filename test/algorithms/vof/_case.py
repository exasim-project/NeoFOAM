# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The case both backends read: ``cases/parity`` on one mesh, with every input field in ``0/``.

Positions are relative to the mean cell centre. The velocities are a solid-body rotation
with a vertical drift (face fluxes of every sign and size) and a uniform translation. The
phase fractions differ in what they exercise:

- ``alpha``: a sharp sphere, zeroGradient walls; no wall compression, no wall extrema.
- ``alphaFixed``: the sphere with fixedValue 1 walls, which carry alpha in and out.
- ``alphaFixedShifted``: ``alphaFixed`` moved by 0.05, the base flux of one MULES correction.
- ``alphaInletOutlet``, ``alphaOutletInlet``: a ramp, so the mixed walls hold fractional values.
- ``alphaSmooth``: a tanh sphere whose interface cells lie away from the fastest cells.
- ``alpha.water``: a tilted water/air interface that leaves [0, 1] by 0.05 (and more on the
  walls), so the clamp of the mixture viscosity acts.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from _templates.control import CONTROL
from _templates.meshes import parity_mesh

from neofoam.fields.bc import FixedValueBC, GenericBC, InletOutletBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Pipeline,
    block_mesh,
    copy,
    empty,
    field,
    from_template,
    write,
)

_CASES = Path(__file__).parent / "cases"
_RADIUS = 0.3

_ZERO_GRADIENT = {ALL_PATCHES: ZeroGradientBC()}
_FIXED = {ALL_PATCHES: FixedValueBC(value=1.0)}


def _profile(values: Callable[[np.ndarray], np.ndarray]) -> Callable[[Any], np.ndarray]:
    """Evaluate *values* on the ``(3, n)`` cell centres relative to their mean."""

    def at_cells(mesh: Any) -> np.ndarray:
        centres = np.array(mesh.C().internalField())
        return values((centres - centres.mean(axis=0)).T)

    return at_cells


def _wave(values: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Callable[[Any], np.ndarray]:
    """Evaluate *values* on x and y relative to their mean, scaled by the cell centres' extent."""

    def of_xyz(xyz: np.ndarray) -> np.ndarray:
        x, y, _ = xyz / np.ptp(xyz, axis=1).max()
        return values(x, y)

    return _profile(of_xyz)


def _sphere(shift: float = 0.0) -> Callable[[Any], np.ndarray]:
    return _profile(lambda xyz: (np.linalg.norm(xyz - shift, axis=0) < _RADIUS).astype(float))


_RAMP = _profile(lambda xyz: np.minimum(np.linalg.norm(xyz, axis=0) / 0.9, 1.0))

_ALPHAS: dict[str, dict[str, Any]] = {
    "alpha": {"internal": _sphere(), "bc": _ZERO_GRADIENT},
    "alphaFixed": {"internal": _sphere(), "bc": _FIXED},
    "alphaFixedShifted": {"internal": _sphere(0.05), "bc": _FIXED},
    "alphaInletOutlet": {
        "internal": _RAMP,
        "bc": {ALL_PATCHES: InletOutletBC(inletValue=1.0, value=1.0)},
    },
    "alphaOutletInlet": {
        "internal": _RAMP,
        "bc": {ALL_PATCHES: GenericBC(type="outletInlet", outletValue=1.0, value=1.0)},
    },
    "alphaSmooth": {
        "internal": _profile(
            lambda xyz: 0.5 * (1 - np.tanh((np.linalg.norm(xyz, axis=0) - _RADIUS) / 0.05))
        ),
        "bc": _ZERO_GRADIENT,
    },
    "alpha.water": {
        "internal": _wave(lambda x, y: 0.55 * (1 - np.tanh((y + 0.3 * x) / 0.1)) - 0.05),
        "bc": {ALL_PATCHES: FixedValueBC(value=1.2)},
    },
}

_FIELDS: dict[str, dict[str, Any]] = {
    **{name: {"dimensions": Dim.NONE, **alpha} for name, alpha in _ALPHAS.items()},
    "URotation": {
        "dimensions": Dim.VELOCITY,
        "internal": _profile(lambda xyz: np.stack([-xyz[1], xyz[0], 0 * xyz[2] + 0.2], axis=1)),
        "bc": _ZERO_GRADIENT,
    },
    "UTranslation": {
        "dimensions": Dim.VELOCITY,
        "internal": (0.5, -0.3, 0.2),
        "bc": _ZERO_GRADIENT,
    },
    "T": {
        "dimensions": Dim.TEMPERATURE,
        "internal": _wave(lambda x, y: 300 + 10 * np.sin(3 * x) * np.cos(2 * y)),
        "bc": _ZERO_GRADIENT,
    },
    "rAU": {
        "dimensions": Dim(time=1),
        "internal": _wave(lambda x, y: 1e-3 * (1 + 0.5 * np.sin(3 * x + 1) * np.cos(2 * y))),
        "bc": _ZERO_GRADIENT,
    },
}


def _meshing(mesh: str) -> Pipeline:
    if mesh == "damBreak":
        dam_break = _CASES / "damBreak" / "blockMeshDict"
        return empty() | copy(dam_break, "system/blockMeshDict") | block_mesh()
    return parity_mesh(mesh)


def meshed_case(mesh: str) -> Pipeline:
    """The dictionaries on *mesh*, without fields."""
    controls = {
        "application": "none",
        "endTime": 1,
        "deltaT": 1,
        "writeInterval": 1,
        "timePrecision": 16,
    }
    return (
        from_template(_CASES / "parity")
        | write("system/controlDict", CONTROL | controls)
        | _meshing(mesh)
    )


def parity_case(mesh: str) -> Pipeline:
    """:func:`meshed_case` with every field; 17 digits, so both backends read the same doubles."""
    pipeline = meshed_case(mesh)
    for name, entries in _FIELDS.items():
        pipeline = pipeline | field(name, **entries, precision=17)
    if mesh == "damBreak":
        pipeline = pipeline | field("alpha.water", bc={"atmosphere": FixedValueBC(value=-0.1)})
    return pipeline
