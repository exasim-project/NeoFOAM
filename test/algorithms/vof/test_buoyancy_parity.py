# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's face forces, pressure constraint and velocity update against pybFoam.

Where ``gh``, ``ghf`` and the static pressure are exact, see ``assert_matches_openfoam``. The
other terms use NeoN's snGrad and surfaceIntegrate, which divide by the cell volume and the cell
distance in another order, and on CPU and GPU add a cell's faces in an order that changes from
run to run: within ``ROUNDING`` of the peak.

``nHatf`` and what is built on it use NeoN's gradient too. On two ranks the ulp at processor
faces is amplified by ``1/(h*|grad(alpha)|)``: 2.5e-13 (seen: 8e-14). On CPU and GPU
``gradAlphaf/(|gradAlphaf| + deltaN)`` with ``deltaN = 1e-8/h`` amplifies the round-off where
alpha is nearly flat: 1e-9 there (seen: 5e-15).

``sheared`` is non-orthogonal, so it tests the correction of snGrad. ``damBreak`` is graded
and 2-D: fixedFluxPressure walls next to a fixed-value atmosphere, which the pressure
constraint must leave alone, and an empty direction, which takes the 2-D branch of
reconstruct's tensor inverse. On two ranks its cells have another mean volume on each, which
deltaN must average over both.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from _parity import Worker
from _templates.meshes import PARITY_MESHES, TWO_RANKS

from ._assertions import assert_matches_openfoam
from .conftest import EXECUTORS, Workers

MESHES = [*PARITY_MESHES, "damBreak", "damBreak_np2"]
ROUNDING = 5e-15  # relative; seen: 6.3e-16 on Serial and CPU, 7e-16 on the GPU


def _peak(values: np.ndarray) -> float:
    return float(np.abs(values).max())


def _assert_matches_with_nhatf(
    result: np.ndarray, expected: np.ndarray, mesh: str, executor: str, scale: float
) -> None:
    """The rounding of the term, and the error of nHatf, which the term multiplies by *scale*."""
    on_serial = 2.5e-13 if mesh.endswith(TWO_RANKS) else ROUNDING
    nhatf_error = on_serial if executor == "Serial" else 1e-9
    atol = nhatf_error * scale + ROUNDING * _peak(expected)
    np.testing.assert_allclose(result, expected, rtol=0, atol=atol)


def _curvature_scale(openfoam: Worker) -> float:
    return _peak(openfoam.evaluate("curvature"))


def _surface_tension_scale(openfoam: Worker) -> float:
    sigma = 0.07  # constant/transportProperties
    sn_grad_alpha = openfoam.evaluate("sn_grad", field="alpha.water")
    return sigma * _curvature_scale(openfoam) * _peak(sn_grad_alpha)


@pytest.mark.parametrize("term", ["gh", "ghf", "static_pressure"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_hydrostatic_term_matches_openfoam(
    workers: Workers, mesh: str, executor: str, term: str
) -> None:
    openfoam, neon = workers(mesh, executor)

    expected = openfoam.evaluate(term)
    result = neon.evaluate(term)

    exact = executor != "GPU" and not mesh.endswith(TWO_RANKS)
    assert_matches_openfoam(result, expected, exact=exact)


# (term, its inputs, the scale of its error where the peak is too small: NeoN recovers the
# gradient of 50 of a fixedGradient wall from (wall value - cell value)*deltaCoeffs at T = 300);
# snGrad is corrected for p_rgh and alpha.water
ROUNDED_TERMS: list[tuple[str, dict[str, str], float | None]] = [
    ("constrained_pressure", {}, None),
    ("gravity_force", {}, None),
    ("phig", {}, None),
    ("curvature_of_rho_phi", {}, None),
    ("buoyant_velocity", {}, None),
    ("sn_grad", {"field": "p_rgh"}, None),
    ("sn_grad", {"field": "alpha.water"}, None),
    ("sn_grad", {"field": "T"}, None),
    ("sn_grad", {"field": "TfixedGradient"}, 2000.0),
]


@pytest.mark.parametrize(
    "term, inputs, scale",
    ROUNDED_TERMS,
    ids=["-".join([term, *inputs.values()]) for term, inputs, _ in ROUNDED_TERMS],
)
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_buoyancy_term_matches_openfoam(
    workers: Workers,
    mesh: str,
    executor: str,
    term: str,
    inputs: dict[str, str],
    scale: float | None,
) -> None:
    openfoam, neon = workers(mesh, executor)

    expected = openfoam.evaluate(term, **inputs)
    result = neon.evaluate(term, **inputs)

    np.testing.assert_allclose(result, expected, rtol=0, atol=ROUNDING * (scale or _peak(expected)))


@pytest.mark.parametrize("executor", EXECUTORS)
def test_velocity_update_on_flat_cells_matches_openfoam(workers: Workers, executor: str) -> None:
    """NeoN's own reconstruct is off by percents at this aspect ratio of 1e6."""
    openfoam, neon = workers("flat_cells", executor)

    expected = openfoam.evaluate("buoyant_velocity")
    result = neon.evaluate("buoyant_velocity")

    np.testing.assert_allclose(result, expected, rtol=0, atol=ROUNDING * _peak(expected))


@pytest.mark.parametrize("into", [False, True])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_interface_normal_matches_openfoam(
    workers: Workers, mesh: str, executor: str, into: bool
) -> None:
    openfoam, neon = workers(mesh, executor)

    expected = openfoam.evaluate("interface_normal")
    result = neon.evaluate("interface_normal", into=into)

    _assert_matches_with_nhatf(result, expected, mesh, executor, _peak(expected))


# term -> the scale of its error: K's peak, which the force multiplies by sigma*snGrad(alpha)
# and phig by the peak of rAUf*magSf too.
NHATF_TERMS: dict[str, Callable[[Worker], float]] = {
    "curvature": _curvature_scale,
    "surface_tension_force": _surface_tension_scale,
    "phig_with_surface_tension": lambda openfoam: (
        _surface_tension_scale(openfoam) * _peak(openfoam.evaluate("phig_scale"))
    ),
}


@pytest.mark.parametrize("term", NHATF_TERMS)
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_term_built_on_nhatf_matches_openfoam(
    workers: Workers, mesh: str, executor: str, term: str
) -> None:
    openfoam, neon = workers(mesh, executor)

    expected = openfoam.evaluate(term)
    result = neon.evaluate(term)

    _assert_matches_with_nhatf(result, expected, mesh, executor, NHATF_TERMS[term](openfoam))


@pytest.mark.parametrize(
    "field, message",
    [
        ("snGradLimited", r"snGrad\(snGradLimited\): only the corrected and uncorrected"),
        ("regexLimited", r"snGrad\(regexLimited\): only the corrected and uncorrected"),
        ("gradLeastSquares", r"needs grad\(gradLeastSquares\) under Gauss linear"),
        ("regexLeastSquares", r"needs grad\(regexLeastSquares\) under Gauss linear"),
    ],
)
def test_sn_grad_into_refuses_other_schemes(workers: Workers, field: str, message: str) -> None:
    _, neon = workers("cartesian_nx5", "Serial")

    with pytest.raises(RuntimeError, match=message):
        neon.evaluate("sn_grad_of_scheme", name=field)


@pytest.mark.parametrize(
    "binding, operand",
    [
        ("interface_curvature", "out"),
        ("sn_grad_into", "out"),
        ("update_velocity_buoyant", "numerator_flux"),
    ],
)
def test_operand_of_another_mesh_raises(workers: Workers, binding: str, operand: str) -> None:
    _, neon = workers("cartesian_nx5", "Serial")

    with pytest.raises(
        RuntimeError, match=f"ValueError: {binding}: {operand} lives on another mesh"
    ):
        neon.evaluate("foreign_mesh", binding=binding)
