# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's face forces, pressure constraint and velocity update against pybFoam.

Every term agrees within ``ROUND_OFF`` (seen: 8e-16), the surface tension force too: where nHatf
amplifies the round-off (see ``test_alpha_flux_parity``), alpha is flat and ``snGrad(alpha1)``
cancels it. The exception is ``TfixedGradient`` with ``50*ROUND_OFF`` (seen: 2e-14): NeoN recovers
the wall gradient from ``(wall value - cell value)*deltaCoeffs``, a small difference of values of
300, whose round-off is relative to ``300*deltaCoeffs``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ._assertions import ROUND_OFF, assert_close
from ._case import MESH, RECONSTRUCT_MESHES
from .conftest import EXECUTORS, Workers


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("field", ["p_rgh", "p_rghFixed"])
def test_constrain_pressure_matches_openfoam(workers: Workers, field: str, executor: str) -> None:
    """It sets the gradient of fixedFluxPressure walls and leaves fixedValue ones alone."""
    openfoam, neon = workers(executor)

    expected = openfoam.evaluate("constrained_pressure", field=field)
    result = neon.evaluate("constrained_pressure", field=field)

    assert_close(result, expected, ROUND_OFF, f"{executor} {field}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", [MESH, *RECONSTRUCT_MESHES])
def test_update_velocity_buoyant_matches_openfoam(
    workers: Workers, mesh: str, executor: str
) -> None:
    openfoam, neon = workers(executor, mesh)

    expected = openfoam.evaluate("buoyant_velocity")
    result = neon.evaluate("buoyant_velocity")

    assert_close(result, expected, ROUND_OFF, f"{mesh}/{executor}")


def test_update_velocity_buoyant_matches_openfoam_on_a_split_mesh(
    ranks: list[dict[str, Any]],
) -> None:
    """Of the processor faces the kernel needs only the flux."""
    for rank, result in enumerate(ranks):
        velocity, expected = np.array(result["velocity"]), np.array(result["openfoam_velocity"])
        assert_close(velocity, expected, ROUND_OFF, f"rank {rank}")


# (field, tolerance): fvSchemes selects the scheme by the field's name
SN_GRADS = {
    "corrected": ("alpha.water", ROUND_OFF),
    "limited": ("T", ROUND_OFF),
    "uncorrected": ("TfixedGradient", 50 * ROUND_OFF),
}


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("field, tol", SN_GRADS.values(), ids=SN_GRADS)
def test_sn_grad_matches_openfoam(workers: Workers, field: str, tol: float, executor: str) -> None:
    openfoam, neon = workers(executor)

    expected = openfoam.evaluate("sn_grad", field=field)
    result = neon.evaluate("sn_grad", field=field)

    assert_close(result, expected, tol, f"{executor} {field}")


def test_sn_grad_matches_openfoam_on_a_split_mesh(ranks: list[dict[str, Any]]) -> None:
    for rank, result in enumerate(ranks):
        sn_grad, expected = np.array(result["sn_grad"]), np.array(result["openfoam_sn_grad"])
        assert_close(sn_grad, expected, ROUND_OFF, f"rank {rank}")


@pytest.mark.parametrize("executor", EXECUTORS)
def test_interface_curvature_matches_openfoam(workers: Workers, executor: str) -> None:
    """Of ``rhoPhi`` in place of nHatf, which keeps the round-off of nHatf out."""
    openfoam, neon = workers(executor)

    expected = openfoam.evaluate("curvature")
    result = neon.evaluate("curvature")

    assert_close(result, expected, ROUND_OFF, executor)


@pytest.mark.parametrize("executor", EXECUTORS)
def test_surface_tension_force_matches_openfoam(workers: Workers, executor: str) -> None:
    """The CSF force ``sigma*K*snGrad(alpha1)``, composed as a solver does."""
    openfoam, neon = workers(executor)

    expected = openfoam.evaluate("surface_tension_force")
    result = neon.evaluate("surface_tension_force")

    assert_close(result, expected, ROUND_OFF, executor)


@pytest.mark.parametrize(
    "field, message",
    [
        ("faceCorrectedScheme", r"the snGrad scheme faceCorrected is not supported"),
        ("leastSquaresGrad", r"needs grad\(leastSquaresGrad\) under Gauss linear"),
    ],
)
def test_sn_grad_refuses_other_schemes(workers: Workers, field: str, message: str) -> None:
    """Each scheme comes from a pattern key, which the NeoN dictionaries drop."""
    _, neon = workers("Serial")

    with pytest.raises(RuntimeError, match=message):
        neon.evaluate("sn_grad_of_scheme", name=field)


@pytest.mark.parametrize(
    "binding, operand",
    [
        ("sn_grad", "field"),
        ("update_velocity_buoyant", "numerator_flux"),
    ],
)
def test_operand_of_another_mesh_raises(workers: Workers, binding: str, operand: str) -> None:
    _, neon = workers("Serial")

    with pytest.raises(
        RuntimeError, match=f"ValueError: {binding}: {operand} lives on another mesh"
    ):
        neon.evaluate("foreign_mesh", binding=binding, operand=operand)
