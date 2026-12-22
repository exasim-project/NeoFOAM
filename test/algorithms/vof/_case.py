# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The case both backends read: ``cases/parity`` on :data:`MESH`, every input field in ``0/``.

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

``p_rgh`` has fixedFluxPressure walls, ``p_rghFixed`` fixedValue ones. ``TfixedGradient`` is ``T``
with a wall gradient.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from _templates.control import PARITY_CONTROL
from _templates.meshes import ONE_WALL, UNIT_SQUARE_4X4, parity_mesh

from neofoam.fields.bc import (
    FixedFluxPressureBC,
    FixedValueBC,
    GenericBC,
    InletOutletBC,
    ZeroGradientBC,
)
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Pipeline,
    block_mesh,
    box,
    empty,
    field,
    from_template,
    write,
)

_CASES = Path(__file__).parent / "cases"

#: The one mesh: the kernels have no mesh-dependent branch, but a uniform mesh hides an
#: owner/neighbour swap or a wrong cell index, which this sheared and graded box does not.
MESH = "gradedSheared"

#: The exceptions, for the tensor that ``exactReconstruct`` inverts: ``safeInverse`` completes the
#: empty direction of a 2-D cell, and must not take a flat 3-D cell (a million times wider than
#: high) for one.
RECONSTRUCT_MESHES = {
    "planar": UNIT_SQUARE_4X4,
    "flat": box(n=(5, 5, 5), dims=(1.0, 1e-6, 1.0), patches=ONE_WALL),
}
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

_TEMPERATURE = _wave(lambda x, y: 300 + 10 * np.sin(3 * x) * np.cos(2 * y))
_PRESSURE = {
    "dimensions": Dim(mass=1, length=-1, time=-2),
    "internal": _wave(lambda x, y: 1000 * 9.81 * (0.5 - y) + 20 * x),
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
        "internal": _TEMPERATURE,
        "bc": _ZERO_GRADIENT,
    },
    "TfixedGradient": {
        "dimensions": Dim.TEMPERATURE,
        "internal": _TEMPERATURE,
        "bc": {ALL_PATCHES: GenericBC(type="fixedGradient", gradient=50.0)},
    },
    "p_rgh": {**_PRESSURE, "bc": {ALL_PATCHES: FixedFluxPressureBC(value=0.0)}},
    "p_rghFixed": {**_PRESSURE, "bc": {ALL_PATCHES: FixedValueBC(value=50.0)}},
    "rAU": {
        "dimensions": Dim(mass=-1, length=3, time=1),
        "internal": _wave(lambda x, y: 1e-3 * (1 + 0.5 * np.sin(3 * x + 1) * np.cos(2 * y))),
        "bc": _ZERO_GRADIENT,
    },
}


def meshed_case(mesh: str = MESH) -> Pipeline:
    """The dictionaries on *mesh*, without fields."""
    box_mesh = RECONSTRUCT_MESHES.get(mesh)
    return (
        from_template(_CASES / "parity")
        | write("system/controlDict", PARITY_CONTROL)
        | (empty() | block_mesh(box_mesh) if box_mesh else parity_mesh(mesh, _CASES))
    )


def parity_case(mesh: str = MESH) -> Pipeline:
    """:func:`meshed_case` with every field; 17 digits, so both backends read the same doubles."""
    pipeline = meshed_case(mesh)
    for name, entries in _FIELDS.items():
        pipeline = pipeline | field(name, **entries, precision=17)
    return pipeline
