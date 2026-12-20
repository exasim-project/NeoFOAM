# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's alpha fluxes: NeoFOAM bindings against pybFoam, internal and boundary faces.

Tolerances are relative L2 norms, the same on every executor. nHatf, and with it the alpha
flux, gets ``1e-8`` (seen: 7e-10 on the GPU): ``gradAlphaf/(|gradAlphaf| + deltaN)`` with
``deltaN = 1e-8/h`` turns a round-off gradient (~1e-16/h) into a normal of size ~1e-8, and
the round-off differs by FMA use and, on CPU and GPU, by the order of atomic sums. The two
per-face kernels have no such step and get ``1e-14``, a few ulps (seen: 3e-16).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ._assertions import assert_relative_l2
from .conftest import EXECUTORS, Workers, variants_on_meshes

_NHATF_L2_TOL = 1e-8
_PER_FACE_L2_TOL = 1e-14

_VELOCITIES = ["URotation", "UTranslation"]

PHASE_FLUXES = variants_on_meshes(
    list(itertools.product(["alpha", "alphaFixed"], _VELOCITIES, [0.0, 1.0], [False, True])),
    representatives=[
        ("alpha", "UTranslation", 1.0, False),
        ("alphaFixed", "URotation", 1.0, True),
    ],
)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh, field, velocity, c_alpha, into", PHASE_FLUXES)
def test_alpha_phase_flux_matches_openfoam(
    workers: Workers,
    mesh: str,
    field: str,
    velocity: str,
    c_alpha: float,
    into: bool,
    executor: str,
) -> None:
    """alphaPhiUn, composed as a solver does; ``into`` runs the ``out=`` form of the bindings."""
    openfoam, neon = workers(mesh, executor)
    inputs = {"field": field, "velocity": velocity, "c_alpha": c_alpha}

    expected = openfoam.evaluate("phase_flux", **inputs)
    result = neon.evaluate("phase_flux", **inputs, into=into)

    assert_relative_l2(result, expected, _NHATF_L2_TOL, f"{mesh}/{executor} {inputs}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize(
    "mesh, c_alpha, into",
    variants_on_meshes(
        list(itertools.product([0.5, 1.0], [False, True])), representatives=[(0.5, True)]
    ),
)
def test_interface_compression_velocity_matches_openfoam(
    workers: Workers, mesh: str, c_alpha: float, into: bool, executor: str
) -> None:
    openfoam, neon = workers(mesh, executor)
    inputs = {"velocity": "URotation", "c_alpha": c_alpha}

    expected = openfoam.evaluate("compression_velocity", **inputs)
    result = neon.evaluate("compression_velocity", **inputs, into=into)

    assert_relative_l2(result, expected, _PER_FACE_L2_TOL, f"{mesh}/{executor} {inputs}")


# (field, velocity, whether the walls carry compression): (phir*(1 - alpha))*alpha is 0 on the
# binary walls whatever the kernel does, so only alphaInletOutlet's fractional ones test it
COMPRESSION_FLUXES = variants_on_meshes(
    [
        (field, velocity, field == "alphaInletOutlet")
        for field in ("alpha", "alphaFixed", "alphaInletOutlet")
        for velocity in _VELOCITIES
    ],
    representatives=[("alphaInletOutlet", "URotation", True)],
)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh, field, velocity, compresses_on_walls", COMPRESSION_FLUXES)
def test_add_interface_compression_flux_matches_openfoam(
    workers: Workers,
    mesh: str,
    field: str,
    velocity: str,
    compresses_on_walls: bool,
    executor: str,
) -> None:
    """With ``phir = phi``, which keeps the round-off of nHatf out."""
    openfoam, neon = workers(mesh, executor)
    inputs = {"field": field, "velocity": velocity}

    expected = openfoam.evaluate("compression_flux", **inputs)
    result = neon.evaluate("compression_flux", **inputs)

    # on two ranks those of rank 1
    walls = expected[-np.atleast_1d(openfoam.evaluate("n_wall_faces"))[-1] :]
    assert np.any(walls != 0) == compresses_on_walls, f"{mesh}/{field}: walls {walls}"
    assert_relative_l2(result, expected, _PER_FACE_L2_TOL, f"{mesh}/{executor} {inputs}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize(
    "mesh, field",
    variants_on_meshes(
        [("alpha",), ("alphaInletOutlet",)], representatives=[("alphaInletOutlet",)]
    ),
)
def test_interface_nhatf_matches_openfoam(
    workers: Workers, mesh: str, field: str, executor: str
) -> None:
    openfoam, neon = workers(mesh, executor)
    inputs = {"field": field, "velocity": "URotation"}

    expected = openfoam.evaluate("nhatf", **inputs)
    result = neon.evaluate("nhatf", **inputs)

    assert_relative_l2(result, expected, _NHATF_L2_TOL, f"{mesh}/{executor} {inputs}")
