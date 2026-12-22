# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MULES explicit solve and correct: NeoFOAM bindings against pybFoam.

The fields cover MULES' boundary treatment: fixedValue and mixed patches widen the local
extrema (OpenFOAM counts inletOutlet and outletInlet as fixing the value, NeoN does not), and
the shifted base flux gives a boundary correction, which only the outlets limit.

alpha must agree to 5e-6 in relative L2 and, as a few bad cells barely move that, to 1e-5 in
every cell: nHatf differs by ~1e-8 (``test_alpha_flux_parity``) and the nonlinear limiter
steps amplify it (seen: 5e-7 relative L2 on the GPU, 1.4e-6 peak in CI). The flux that MULES
limits in place is linear in alpha and gets the same relative L2; a correction between equal
fluxes vanishes, so its round-off gets 4e-11 (seen: 4.4e-12 on the GPU). The corrected wall
values agree within ``ROUND_OFF``: the conditions only select the patch or the cell value.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ._assertions import ROUND_OFF, assert_close, assert_relative_l2
from ._outputs import unpack
from .conftest import EXECUTORS, Workers, variants_on_meshes

FIELDS = ["alpha", "alphaFixed", "alphaInletOutlet", "alphaOutletInlet"]
VELOCITIES = ["URotation", "UTranslation"]
DELTA_T = 0.02  # Courant number below 0.3 on all meshes for |U| <= 0.75

# (field, velocity, steps, alphaEqn correctors); outletInlet's outflow faces drain 1 from cells
# holding less, which MULES does not bound (alpha reaches -6 in 20 steps): one step only
EXPLICIT_SOLVES = variants_on_meshes(
    [
        (field, velocity, n_steps, n_corr)
        for field, velocity, n_steps, n_corr in itertools.product(
            FIELDS, VELOCITIES, [1, 20], [1, 2]
        )
        if (field, n_steps) != ("alphaOutletInlet", 20)
    ],
    representatives=[
        ("alphaFixed", "URotation", 20, 2),
        ("alphaInletOutlet", "UTranslation", 20, 1),
    ],
)
# (field, field of the upwind base flux, blend of the uncorrected alpha)
CORRECTIONS = variants_on_meshes(
    [
        *((field, field, relax_old) for field in FIELDS for relax_old in (0.0, 0.5)),
        ("alpha", "alphaFixedShifted", 0.0),
        ("alpha", "alphaFixedShifted", 0.5),
    ],
    representatives=[
        ("alphaInletOutlet", "alphaInletOutlet", 0.0),
        ("alpha", "alphaFixedShifted", 0.5),
    ],
)


def _assert_matches(result: np.ndarray, expected: np.ndarray, msg: str) -> None:
    """Every entry of every output, then alpha and the limited flux each in its own norm."""
    np.testing.assert_array_equal(result["output"], expected["output"], err_msg=msg)
    np.testing.assert_allclose(result["value"], expected["value"], rtol=0, atol=1e-5, err_msg=msg)
    for name, round_off in {"alpha": 0.0, "flux": 4e-11}.items():
        outputs = unpack(result, name), unpack(expected, name)
        assert_relative_l2(*outputs, 5e-6, f"{msg} {name}", round_off)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh, field, velocity, n_steps, n_corr", EXPLICIT_SOLVES)
def test_mules_explicit_solve_matches_openfoam(
    workers: Workers,
    mesh: str,
    field: str,
    velocity: str,
    n_steps: int,
    n_corr: int,
    executor: str,
) -> None:
    """A second corrector limits around the corrected alpha but advances from the step's start."""
    openfoam, neon = workers(mesh, executor)
    inputs = {"field": field, "velocity": velocity, "n_steps": n_steps, "n_corr": n_corr}

    expected = openfoam.evaluate("mules_explicit", **inputs, delta_t=DELTA_T)
    result = neon.evaluate("mules_explicit", **inputs, delta_t=DELTA_T)

    _assert_matches(result, expected, f"{mesh}/{executor} {inputs}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh, field, base, relax_old", CORRECTIONS)
def test_mules_correct_matches_openfoam(
    workers: Workers, mesh: str, field: str, base: str, relax_old: float, executor: str
) -> None:
    openfoam, neon = workers(mesh, executor)
    inputs = {"field": field, "base": base, "relax_old": relax_old, "velocity": "URotation"}

    expected = openfoam.evaluate("mules_correct", **inputs, delta_t=DELTA_T)
    result = neon.evaluate("mules_correct", **inputs, delta_t=DELTA_T)

    _assert_matches(result, expected, f"{mesh}/{executor} {inputs}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize(
    "mesh, field, velocity",
    variants_on_meshes(
        list(itertools.product(FIELDS, VELOCITIES)),
        representatives=[("alphaInletOutlet", "URotation"), ("alphaOutletInlet", "URotation")],
    ),
)
def test_correct_boundary_conditions_with_flux_matches_openfoam(
    workers: Workers, mesh: str, field: str, velocity: str, executor: str
) -> None:
    openfoam, neon = workers(mesh, executor)

    expected = openfoam.evaluate("corrected_walls", field=field, velocity=velocity)
    result = neon.evaluate("corrected_walls", field=field, velocity=velocity)

    assert_close(result, expected, ROUND_OFF, f"{mesh}/{executor} {field}")
