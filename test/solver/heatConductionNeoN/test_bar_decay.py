# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""heatConductionNeoN on one region: a bar decaying to the linear profile.

``BAR``: [0, 1], 8 cells, 400 K at x = 0, 300 K at x = 1, adiabatic walls,
``alpha = 1``, from ``400 - 100 x + 50 sin(pi x)``. The linear part is exact
on the mesh and the sine mode an eigenvector of the discrete laplacian
(``lambda_h = 4/dx^2 sin^2(pi dx/2)``), so after 50 implicit Euler steps of
1e-3 s the amplitude is exactly ``50 / (1 + dt lambda_h)^50 = 30.7906...``,
up to the linear solver (1e-12 per step; 1e-8 K): ``SOLVER_TOL`` = 2.5e-11 of the
peak (about 400 K). The continuous amplitude ``50 exp(-pi^2 t) = 30.5249...`` is within
the mesh and time-step error, 0.6 K (2 % of the mode): ``MESH_TOL`` = 1.5e-3 of the peak.
``BAR_STEADY`` (``steadyState``) is the linear profile in one step. The expected values
are at the cell centres. Each run is a process of its own (``_helpers.run``): Kokkos and
``Foam::Time`` are per process.
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import BAR

from neofoam.tooling.casebuild import patch
from solver.heatConductionNeoN._runs import build_meshed, solve

DISCRETE_T = np.array([
    399.75695177, 398.356351355, 394.351464016, 386.448985859,
    373.948985859, 356.851464016, 335.856351355, 312.25695177,
])  # fmt: skip
CONTINUOUS_T = np.array([
    399.705112817, 398.208726508, 394.130527819, 386.188373845,
    373.688373845, 356.630527819, 335.708726508, 312.205112817,
])  # fmt: skip
BAR_STEADY = BAR | patch("system/fvSchemes", {"ddtSchemes.default": "steadyState"})
LINEAR_T = np.array([393.75, 381.25, 368.75, 356.25, 343.75, 331.25, 318.75, 306.25])
#: Fractions of the peak (see the module docstring).
SOLVER_TOL = 2.5e-11
MESH_TOL = 1.5e-3


@pytest.fixture(scope="module")
def bar(tmp_path_factory: pytest.TempPathFactory) -> np.ndarray:
    return run(build_meshed(BAR, tmp_path_factory.mktemp("bar") / "bar"), solve)


def test_bar_decays_as_the_discrete_sine_mode(bar: np.ndarray) -> None:
    assert_close(bar, DISCRETE_T, SOLVER_TOL, "bar, discrete")


def test_bar_decays_close_to_the_continuous_sine_mode(bar: np.ndarray) -> None:
    assert_close(bar, CONTINUOUS_T, MESH_TOL, "bar, continuous")


def test_bar_steady_is_the_linear_profile(tmp_path: Path) -> None:
    case = build_meshed(BAR_STEADY, tmp_path / "bar")

    T = run(case, solve)

    assert_close(T, LINEAR_T, SOLVER_TOL, "barSteady")
