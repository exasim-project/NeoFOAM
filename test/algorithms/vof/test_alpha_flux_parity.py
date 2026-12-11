# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend parity of the VoF alpha fluxes (pybFoam vs NeoFOAM bindings).

The phase fraction is the ``sharpSphere`` case's sphere (alpha 1 inside, 0
outside) in a prescribed velocity, ``phi = fvc::flux(U)``: a solid-body rotation
with a vertical drift (face fluxes of every sign and size) or a uniform
translation. Two fields cover the boundary treatment: ``alpha`` has zeroGradient
walls; ``alphaFixed`` has fixedValue 1 walls, which with the zeroGradient ``U``
carry alpha inflow and outflow.

Tolerances are relative L2 norms, as in the steady simpleFoam parity tests, and
the same on every executor. Serial follows OpenFOAM's arithmetic order, but
pybFoam and the prebuilt OpenFOAM may differ in FMA use (as on the ubuntu-latest
CI runner), which moves the last bits. On CPU (Kokkos threads) and GPU the
per-cell sums are atomic and add up in a different order (the GPU also fuses
multiply-adds), with the same effect, and their order changes from run to run (not bitwise
reproducible). One place amplifies that: the interface
normal ``gradAlphaf/(|gradAlphaf| + deltaN)`` with ``deltaN = 1e-8/h`` turns a
round-off gradient (~1e-16/h) into a normal of size ~1e-8, so the alpha flux gets
``1e-8`` (seen: 7e-10 on the GPU).

The two compression pieces of ``alpha_phase_flux`` are tested on their own,
boundary faces included: the compression velocity ``phic`` and the compression
flux ``add_interface_compression_flux`` adds, the latter with ``phir = phi``
(``phic = phi`` and a unit ``nhatf``; it is linear in any face flux, and ``phi``
is the same on every executor, which keeps the nHatf round-off out). Both are
per-face kernels without sums, so they get ``1e-14``,
a few ulps (seen per face in CI: 3e-16). On the binary walls of ``alpha`` and
``alphaFixed`` the boundary compression ``(phir_b*(1 - alpha_b))*alpha_b`` is 0
whatever the kernel does, so ``alphaInletOutlet`` (inletOutlet walls holding a
fractional 0.25) checks that its reference is not. Its patch values are first
corrected with ``phi`` on both backends, as a solver step leaves them (on read,
OpenFOAM keeps the ``value`` entry while NeoN evaluates the patch without flux).

``interface_nhatf`` is compared with its boundary values (gaussGrad's boundary
correction, after the flux-aware boundary correction of alpha on both
backends); the fractional inletOutlet walls give a nonzero wall-normal
gradient there. It carries the same round-off as the alpha flux, so the same
``1e-8``.

NeoN's ``alpha_phase_flux`` is composed as the NeoN MULES ops compose it
(``vanleer_flux``, then ``add_interface_compression_flux`` of
``interface_compression_velocity`` and ``interface_nhatf``). Every per-step
binding it uses also writes into an existing field (``out=``); the ``out``
cases fill buffers of stale values that way and must meet the same tolerances.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest

from ._parity_backends import (
    _assert_relative_l2,
    _correct_boundary,
    _Simulation,
    _use_velocity,
    nb,
    pyb,
)
from .conftest import EXECUTORS, MESH_NAMES

_FLUX_L2_TOL = 1e-8
_PER_FACE_L2_TOL = 1e-14


@dataclass(frozen=True)
class _PhaseFluxRun:
    """The field, ``c_alpha``, velocity and neon binding variant of one alphaPhiUn comparison."""

    field: str
    c_alpha: float
    rotate: bool
    into: bool


@dataclass(frozen=True)
class _CompressionRun:
    """The field, whether its reference walls carry compression, and the velocity."""

    field: str
    compresses_on_walls: bool
    rotate: bool


def _velocity_id(rotate: bool) -> str:
    return "rotation" if rotate else "translation"


PHASE_FLUX_RUNS = [
    pytest.param(
        _PhaseFluxRun(field, c_alpha, rotate, into),
        id=f"{field}-cAlpha{c_alpha}-{_velocity_id(rotate)}-{'out' if into else 'new'}",
    )
    for field, c_alpha, rotate, into in itertools.product(
        ["alpha", "alphaFixed"], [0.0, 1.0], [True, False], [False, True]
    )
]
COMPRESSION_RUNS = [
    pytest.param(
        _CompressionRun(field, compresses_on_walls, rotate),
        id=f"{field}-{_velocity_id(rotate)}",
    )
    for (field, compresses_on_walls), rotate in itertools.product(
        [("alpha", False), ("alphaFixed", False), ("alphaInletOutlet", True)], [True, False]
    )
]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("run", PHASE_FLUX_RUNS)
def test_alpha_phase_flux_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    run: _PhaseFluxRun,
) -> None:
    sim = parity_simulation(mesh, executor)
    _use_velocity(sim, run.rotate)
    alpha = sim.field(run.field)

    expected = pyb.vof.alpha_phase_flux(alpha, run.c_alpha)
    result = nb.vof.alpha_phase_flux(alpha, run.c_alpha, run.into)[: expected.shape[0]]

    _assert_relative_l2(
        result, expected, _FLUX_L2_TOL, f"{mesh}/{executor}/{run.field} cAlpha={run.c_alpha}"
    )


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("c_alpha", [0.5, 1.0])
@pytest.mark.parametrize("into", [False, True], ids=["new", "out"])
def test_interface_compression_velocity_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    c_alpha: float,
    into: bool,
) -> None:
    sim = parity_simulation(mesh, executor)
    phi = _use_velocity(sim)

    expected = pyb.vof.compression_velocity(phi, c_alpha)
    result = nb.vof.compression_velocity(phi, c_alpha, into)

    _assert_relative_l2(result, expected, _PER_FACE_L2_TOL, f"{mesh}/{executor} cAlpha={c_alpha}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("run", COMPRESSION_RUNS)
def test_add_interface_compression_flux_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    run: _CompressionRun,
) -> None:
    sim = parity_simulation(mesh, executor)
    _use_velocity(sim, run.rotate)
    alpha = _correct_boundary(sim.field(run.field))

    expected = pyb.vof.compression_flux(alpha)
    result = nb.vof.compression_flux(alpha)

    # the seed itself: only fractional walls make the boundary term observable
    walls = expected[sim.mesh.n_internal_faces :]
    assert np.any(walls != 0) == run.compresses_on_walls, f"{mesh}/{run.field}: walls {walls}"
    _assert_relative_l2(result, expected, _PER_FACE_L2_TOL, f"{mesh}/{executor}/{run.field}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("field", ["alpha", "alphaInletOutlet"])
def test_interface_nhatf_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    field: str,
) -> None:
    sim = parity_simulation(mesh, executor)
    _use_velocity(sim)
    alpha = sim.field(field)

    expected = pyb.vof.nhatf(alpha)
    result = nb.vof.nhatf(alpha)

    _assert_relative_l2(result, expected, _FLUX_L2_TOL, f"{mesh}/{executor}/{field}")
