# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend parity of MULES explicit solve and correct (pybFoam vs NeoFOAM bindings).

The phase fraction is the ``sharpSphere`` case's sphere in a prescribed velocity,
``phi = fvc::flux(U)``: a solid-body rotation with a vertical drift or a uniform
translation. Four fields cover the boundary treatment of MULES: ``alpha`` has
zeroGradient walls; ``alphaFixed`` has fixedValue 1 walls, which with the
zeroGradient ``U`` carry alpha inflow and outflow and so exercise OpenFOAM's
widening of the local extrema at fixed-value patches; ``alphaInletOutlet`` and
``alphaOutletInlet`` have the mixed inletOutlet / outletInlet walls (0.25 on
inflow / outflow faces), which OpenFOAM counts as fixing the value
(``mixedFvPatchField::fixesValue()``) while NeoN does not. ``mules.correct`` with
a base field whose sphere is shifted (``alphaFixedShifted``, the
``alpha-alphaFixed`` case) gives a nonzero boundary correction flux, which
exercises the outlet limiting of ``limiterCorr``; ``relax_old = 0.5`` is
interFoam's ``alpha1 = 0.5*alpha1 + 0.5*alpha10`` blend. Each test first corrects
alpha's patch values with ``phi`` on both backends, as a solver's previous step
leaves them (on read, OpenFOAM keeps an inletOutlet patch's ``value`` entry while
NeoN evaluates it without the flux). The flux-aware boundary
correction the MULES ops run is compared on its own, per face and exactly (it
only selects the patch value or the cell value).

The tolerance is a relative L2 norm, as in the steady simpleFoam parity tests, and
the same on every executor. Serial follows OpenFOAM's arithmetic order, but
pybFoam and the prebuilt OpenFOAM may differ in FMA use (as on the ubuntu-latest
CI runner), which moves the last bits. On CPU (Kokkos threads) and GPU the
per-cell sums are atomic and add up in a different order (the GPU also fuses
multiply-adds), with the same effect, and their order changes from run to run
(not bitwise reproducible). The interface normal
``gradAlphaf/(|gradAlphaf| + deltaN)`` with ``deltaN = 1e-8/h`` amplifies that to
~1e-8 of the compression flux peak, and the nonlinear limiter steps grow it in
alpha (seen: 5e-7 relative L2 on the GPU, 1.4e-6 peak difference per cell in CI).
Besides the relative L2 norm, which a few bad cells barely move, every cell must
be within ``_ALPHA_MAX_ABS_TOL`` of OpenFOAM's alpha (alpha is O(1)).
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

FIELDS = ["alpha", "alphaFixed", "alphaInletOutlet", "alphaOutletInlet"]


@dataclass(frozen=True)
class _ExplicitSolveRun:
    """The field, step count, velocity and alphaEqn corrector count of one explicit solve."""

    field: str
    n_steps: int
    rotate: bool
    n_corr: int


@dataclass(frozen=True)
class _CorrectRun:
    """The corrected field, the field of its upwind base flux and the old-field blend."""

    field: str
    base: str
    relax_old: float


# outletInlet's outflow faces drain 1 from cells holding less, which MULES does not
# bound (alpha reaches -6 in 20 steps), and the parallel round-off then grows past
# the tolerance; one step still exercises its extrema
EXPLICIT_SOLVE_RUNS = [
    pytest.param(
        _ExplicitSolveRun(field, n_steps, rotate, n_corr),
        id=f"{field}-{n_steps}-{'rotation' if rotate else 'translation'}-nAlphaCorr{n_corr}",
    )
    for field, n_steps, rotate, n_corr in itertools.product(FIELDS, [1, 20], [True, False], [1, 2])
    if (field, n_steps) != ("alphaOutletInlet", 20)
]
CORRECT_RUNS = [
    pytest.param(_CorrectRun(field, base, relax_old), id=f"{label}-relax{relax_old}")
    for (label, field, base), relax_old in itertools.product(
        [
            *((field, field, field) for field in FIELDS),
            ("alpha-alphaFixed", "alpha", "alphaFixedShifted"),
        ],
        [0.0, 0.5],
    )
]

DELTA_T = 0.02  # Courant number below 0.3 on all meshes for |U| <= 0.75


_ALPHA_L2_TOL = 5e-6
_ALPHA_MAX_ABS_TOL = 1e-5


def _assert_matches(result: np.ndarray, expected: np.ndarray, msg: str) -> None:
    _assert_relative_l2(result, expected, _ALPHA_L2_TOL, msg)
    np.testing.assert_allclose(result, expected, rtol=0, atol=_ALPHA_MAX_ABS_TOL, err_msg=msg)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("run", EXPLICIT_SOLVE_RUNS)
def test_mules_explicit_solve_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    run: _ExplicitSolveRun,
) -> None:
    """With nAlphaCorr 2 the second corrector limits around the corrected alpha but
    advances from the step's start (psi.oldTime()), as interFoam's alphaEqn does."""
    sim = parity_simulation(mesh, executor)
    _use_velocity(sim, run.rotate)
    alpha = _correct_boundary(sim.field(run.field))

    expected = pyb.mules.explicit_solve(alpha, DELTA_T, 1.0, run.n_steps, run.n_corr)
    result = nb.mules.explicit_solve(alpha, DELTA_T, 1.0, run.n_steps, run.n_corr)

    _assert_matches(
        result,
        expected,
        f"{mesh}/{executor}/{run.field} {run.n_steps} steps x {run.n_corr} correctors",
    )


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("run", CORRECT_RUNS)
def test_mules_correct_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    run: _CorrectRun,
) -> None:
    sim = parity_simulation(mesh, executor)
    _use_velocity(sim)
    alpha = _correct_boundary(sim.field(run.field))
    base = sim.field(run.base)

    expected = pyb.mules.correct(alpha, base, DELTA_T, 1.0, run.relax_old)
    result = nb.mules.correct(alpha, base, DELTA_T, 1.0, run.relax_old)

    _assert_matches(
        result, expected, f"{mesh}/{executor}/{run.field}<-{run.base} relax {run.relax_old}"
    )


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("rotate", [True, False], ids=["rotation", "translation"])
def test_correct_boundary_conditions_with_flux_matches_openfoam(
    parity_simulation: Callable[[str, str], _Simulation],
    mesh: str,
    executor: str,
    field: str,
    rotate: bool,
) -> None:
    sim = parity_simulation(mesh, executor)
    _use_velocity(sim, rotate)
    alpha = sim.field(field)

    expected = pyb.vof.corrected_boundary(alpha)
    result = nb.vof.corrected_boundary(alpha)

    np.testing.assert_array_equal(result, expected, err_msg=f"{mesh}/{executor}/{field}")
