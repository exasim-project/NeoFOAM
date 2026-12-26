# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's alpha fluxes: NeoFOAM bindings against pybFoam, internal and boundary faces.

The tolerances are the same on every executor. nHatf, and with it the alpha flux, gets
``1e-8`` in relative L2 (seen: 7e-10 on the GPU): ``gradAlphaf/(|gradAlphaf| + deltaN)`` with
``deltaN = 1e-8/h`` turns a round-off gradient (~1e-16/h) into a normal of size ~1e-8, and
the round-off differs by FMA use and, on CPU and GPU, by the order of atomic sums. The two
per-face kernels have no such step and agree within ``ROUND_OFF`` in every face.
"""

from __future__ import annotations

import numpy as np
import pytest
from _compare import assert_close

from ._assertions import ROUND_OFF, assert_relative_l2
from .conftest import EXECUTORS, Workers

_NHATF_L2_TOL = 1e-8

# (field, the ``out=`` form): fixedValue walls carry alpha in and out, and phic is zero on them
PHASE_FLUXES = [("alphaFixed", False), ("alphaInletOutlet", True)]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("field, into", PHASE_FLUXES)
def test_alpha_phase_flux_matches_openfoam(
    workers: Workers, field: str, into: bool, executor: str
) -> None:
    """alphaPhiUn, composed as a solver does; ``into`` runs the ``out=`` form of the bindings."""
    openfoam, neon = workers(executor)
    inputs = {"field": field, "velocity": "URotation", "c_alpha": 1.0}

    expected = openfoam.evaluate("phase_flux", **inputs)
    result = neon.evaluate("phase_flux", **inputs, into=into)

    assert_relative_l2(result, expected, _NHATF_L2_TOL, f"{executor} {inputs} into={into}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("into", [False, True])
def test_interface_compression_velocity_matches_openfoam(
    workers: Workers, into: bool, executor: str
) -> None:
    """cAlpha 0.5, so a kernel that drops cAlpha fails."""
    openfoam, neon = workers(executor)
    inputs = {"velocity": "URotation", "c_alpha": 0.5}

    expected = openfoam.evaluate("compression_velocity", **inputs)
    result = neon.evaluate("compression_velocity", **inputs, into=into)

    assert_close(result, expected, ROUND_OFF, f"{executor} into={into}")


# (field, whether the walls carry compression): (phir*(1 - alpha))*alpha is 0 on the binary
# walls whatever the kernel does, so only alphaInletOutlet's fractional ones test it
COMPRESSION_FLUXES = [("alpha", False), ("alphaInletOutlet", True)]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("field, compresses_on_walls", COMPRESSION_FLUXES)
def test_add_interface_compression_flux_matches_openfoam(
    workers: Workers, field: str, compresses_on_walls: bool, executor: str
) -> None:
    """With ``phir = phi``, which keeps the round-off of nHatf out."""
    openfoam, neon = workers(executor)
    inputs = {"field": field, "velocity": "URotation"}

    expected = openfoam.evaluate("compression_flux", **inputs)
    result = neon.evaluate("compression_flux", **inputs)

    walls = expected[-int(openfoam.evaluate("n_wall_faces")) :]
    assert np.any(walls != 0) == compresses_on_walls, f"{field}: walls {walls}"
    assert_close(result, expected, ROUND_OFF, f"{executor} {inputs}")


@pytest.mark.parametrize("executor", EXECUTORS)
def test_interface_nhatf_matches_openfoam(workers: Workers, executor: str) -> None:
    """On alphaInletOutlet, whose fractional walls give a boundary normal."""
    openfoam, neon = workers(executor)
    inputs = {"field": "alphaInletOutlet", "velocity": "URotation"}

    expected = openfoam.evaluate("nhatf", **inputs)
    result = neon.evaluate("nhatf", **inputs)

    assert_relative_l2(result, expected, _NHATF_L2_TOL, f"{executor} {inputs}")
