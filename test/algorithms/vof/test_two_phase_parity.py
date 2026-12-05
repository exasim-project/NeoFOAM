# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend parity of interFoam's two-phase mixture and buoyancy terms.

pybFoam spells each term as interFoam's createFields.H, gh.H, UEqn.H and pEqn.H do (the
mixture properties from a real ``immiscibleIncompressibleTwoPhaseMixture``); neon calls the
NeoFOAM bindings. The interface terms (``nHatf``, the curvature ``K = -div(nHatf)`` and
``surfaceTensionForce``) come from that mixture's own interfaceProperties. The
``twoPhase`` case keeps these inputs apart from ``sharpSphere``, whose parity tests stay as
they are; its three operator meshes are the ``sharpSphere`` ones.

Setup (``system/setExprFieldsDict``, on disk for both backends): a smooth, tilted water/air
interface whose phase fraction over- and undershoots [0, 1] by 0.05 (and whose fixed-value
patches lie outside it), so the clamp of the mixture viscosity acts on cells and patches; a
solid-body rotation with drift for ``U`` and its ``phi``; a smooth positive ``rAU``. Each
buoyancy test sets a hydrostatic ``p_rgh`` with a horizontal ramp, which constrains its
fixedFluxPressure walls with that ``U`` and ``rAU`` (and undoes what the previous test's
pressure constraint left there). ``g`` is oblique and ``hRef`` set, so every term of gh.H
counts. Besides the three operator meshes (walls only, the sheared one non-orthogonal) the
``damBreak`` mesh is a small graded 2-D damBreak: fixedFluxPressure walls next to a
fixed-value atmosphere (``constrain_pressure`` must leave it alone) and an empty direction,
which takes the 2-D branch of reconstruct's tensor inverse.

The transport properties are read by a worker of their own on a copy of the staged case,
whose ``sigma`` entry each case rewrites.

Tolerances: the per-face and per-cell kernels (density, viscosity, products, interpolation,
gh, the pressure constraint, the static pressure) follow OpenFOAM's operation order with
OpenFOAM's weights and delta coefficients, so Serial and CPU are exact (``atol=0``); the GPU
may fuse multiply-adds, a few ulps of the peak. The snGrad terms (gravity face force,
buoyancy flux, momentum flux) add the non-orthogonal correction from a Gauss gradient whose
face sums are atomic on CPU and GPU, so only Serial is guaranteed exact (the GPU within 1e-14
of the peak). The buoyant velocity update inherits this through its buoyancy flux (seen on
the sheared mesh with threads: 6e-14 absolute). The other reconstructions gather each cell's
faces in OpenFOAM's order, exact off the GPU, which fuses the tensor algebra (seen: 1e-14 of
the peak at most). The interface normal and the curvature add the gradient's round-off up
atomically too, and the normalisation ``gradAlphaf/(|gradAlphaf| + deltaN)`` with
``deltaN = 1e-8/h`` amplifies it where alpha is nearly flat (see ``test_mules_parity``): off Serial
they may differ by 1e-9 of the peak (seen: 1e-11; the curvature gathers its faces itself but
inherits nHatf's error). The surface tension force carries K's error times snGrad(alpha), so
off Serial its tolerance is 1e-9*peak(sigma*K)*peak(snGrad(alpha)), and that times
peak(rAUf*magSf) for a ``phig`` with surface tension; never below the snGrad tolerance.

The scheme refusals, aliased ``out`` and operands of another mesh are checked on Serial.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from neofoam.io import DictFile

from ._parity_backends import _Field, _Simulation, _update_flux
from ._two_phase_backends import (
    _neon_refusal,
    _phases,
    _read_transport_properties,
    _transport_properties,
    nb,
    pyb,
)
from .conftest import EXECUTORS, MESH_NAMES

MESHES = [*MESH_NAMES, "damBreak"]

_SimulationFactory = Callable[[str, str], _Simulation]


def _seed(sim: _Simulation) -> None:
    """A hydrostatic ``p_rgh`` with a horizontal ramp, its fixedFluxPressure walls constrained."""
    centres = sim.mesh.cell_centres
    extent = np.ptp(centres, axis=0).max()
    x, y, _ = ((centres - centres.mean(axis=0)) / extent).T
    sim.field("p_rgh")[:] = 1000.0 * 9.81 * (0.5 - y) + 20.0 * x


def _exact_off_gpu(executor: str) -> tuple[float, float]:
    """(rtol, atol relative to the peak) of the kernels without sums."""
    return (1e-12, 1e-14) if executor == "GPU" else (0.0, 0.0)


def _atomic_sums(executor: str) -> tuple[float, float]:
    """(rtol, atol relative to the peak) of the snGrad terms: exact on Serial only."""
    return (0.0, 0.0) if executor == "Serial" else (1e-12, 1e-14)


def _normalised_gradient(executor: str) -> tuple[float, float]:
    """(rtol, atol relative to the peak) of nHatf and K: exact on Serial only."""
    return (0.0, 0.0) if executor == "Serial" else (0.0, 1e-9)


def _surface_tension_tolerance(
    alpha: _Field, expected: np.ndarray, executor: str, scale: float = 1.0
) -> tuple[float, float]:
    """K's tolerance carried through sigma*K*snGrad(alpha) (and ``scale``), off Serial."""
    if executor == "Serial":
        return (0.0, 0.0)
    sigma = _transport_properties(alpha)[4]
    sigma_k_atol = _normalised_gradient(executor)[1] * sigma * np.abs(pyb.curvature(alpha)).max()
    atol = sigma_k_atol * np.abs(pyb.sn_grad_alpha(alpha)).max() * scale
    rtol, peak_atol = _atomic_sums(executor)
    return (rtol, max(peak_atol, atol / np.abs(expected).max()))


def _assert_matches(
    result: np.ndarray, expected: np.ndarray, tol: tuple[float, float], msg: str
) -> None:
    rtol, atol = tol
    np.testing.assert_allclose(
        result, expected, rtol=rtol, atol=atol * np.abs(expected).max(), err_msg=msg
    )


@pytest.mark.parametrize(
    "sigma",
    [
        pytest.param(0.07, id="value"),
        # the constant surfaceTensionModel spelled out, as surfaceTensionModel::New reads it
        pytest.param({"type": "constant", "sigma": 0.07}, id="constantModel"),
    ],
)
def test_read_two_phase_transport_properties_reads_the_case(
    two_phase_simulation: _SimulationFactory, tmp_path: Path, sigma: Any
) -> None:
    """The values of cases/twoPhase/constant/transportProperties, with each sigma spelling."""
    sim = two_phase_simulation("cartesian_nx5", "Serial")
    case = shutil.copytree(
        sim.pool.case_dir(sim.case), tmp_path / "case", ignore=shutil.ignore_patterns("_results")
    )
    transport = DictFile(case / "constant" / "transportProperties")
    transport.remove("sigma")  # a value cannot become a sub-dictionary in place
    transport.set("sigma", sigma)
    transport.write()

    properties = _read_transport_properties(case)

    np.testing.assert_array_equal(
        properties,
        [1000.0, 1e-06, 1.0, 1.48e-05, 0.07],
        err_msg=f"cases/twoPhase transportProperties, sigma {sigma}",
    )


def test_read_two_phase_transport_properties_reads_the_phase_names(
    two_phase_simulation: _SimulationFactory,
) -> None:
    alpha = two_phase_simulation("cartesian_nx5", "Serial").field("alpha.water")

    phases = _phases(alpha)

    np.testing.assert_array_equal(phases, ["water", "air"], err_msg="cases/twoPhase phases")


@pytest.mark.parametrize(
    ("term", "tolerance"),
    [
        pytest.param("density", _exact_off_gpu, id="density"),
        pytest.param("viscosity", _exact_off_gpu, id="viscosity"),
        pytest.param("rho_phi", _exact_off_gpu, id="rho_phi"),
        pytest.param("gh", _exact_off_gpu, id="gh"),
        pytest.param("ghf", _exact_off_gpu, id="ghf"),
        pytest.param("static_pressure", _exact_off_gpu, id="static_pressure"),
        # the wall values P + gradient/deltaCoeffs; the atmosphere keeps its fixed value
        pytest.param("constrain_pressure", _exact_off_gpu, id="constrain_pressure"),
        pytest.param("buoyant_velocity", _atomic_sums, id="buoyant_velocity"),
        pytest.param("curvature", _normalised_gradient, id="curvature"),
    ],
)
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_two_phase_term_matches_openfoam(
    two_phase_simulation: _SimulationFactory,
    mesh: str,
    executor: str,
    term: str,
    tolerance: Callable[[str], tuple[float, float]],
) -> None:
    sim = two_phase_simulation(mesh, executor)
    _seed(sim)
    alpha = sim.field("alpha.water")

    expected = getattr(pyb, term)(alpha)
    result = getattr(nb, term)(alpha)

    _assert_matches(result, expected, tolerance(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize("into", [False, True], ids=["new", "out"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_linear_interpolate_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str, into: bool
) -> None:
    sim = two_phase_simulation(mesh, executor)
    rau = sim.field("rAU")

    expected = pyb.interpolate(rau)
    result = nb.interpolate(rau, into)

    _assert_matches(result, expected, _exact_off_gpu(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_multiply_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str
) -> None:
    sim = two_phase_simulation(mesh, executor)
    t, rau = sim.field("T"), sim.field("rAU")

    expected = pyb.multiply(t, rau)
    result = nb.multiply(t, rau)

    _assert_matches(result, expected, _exact_off_gpu(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize(
    ("term", "tolerance"),
    [
        pytest.param("gravity_face_force", _atomic_sums, id="gravity_face_force"),
        pytest.param("buoyancy_flux", _atomic_sums, id="buoyancy_flux"),
        pytest.param("momentum_flux", _atomic_sums, id="momentum_flux"),
        pytest.param("interface_normal", _normalised_gradient, id="interface_normal"),
    ],
)
@pytest.mark.parametrize("into", [False, True], ids=["new", "out"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_face_term_matches_openfoam(
    two_phase_simulation: _SimulationFactory,
    mesh: str,
    executor: str,
    into: bool,
    term: str,
    tolerance: Callable[[str], tuple[float, float]],
) -> None:
    sim = two_phase_simulation(mesh, executor)
    _seed(sim)
    alpha = sim.field("alpha.water")

    expected = getattr(pyb, term)(alpha)
    result = getattr(nb, term)(alpha, into)

    _assert_matches(result, expected, tolerance(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_reconstruct_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str
) -> None:
    sim = two_phase_simulation(mesh, executor)
    _seed(sim)
    phi = _update_flux(sim.field("U"))

    expected = pyb.reconstruct(phi)
    result = nb.reconstruct(phi)

    _assert_matches(result, expected, _exact_off_gpu(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize("into", [False, True], ids=["new", "out"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_surface_tension_force_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str, into: bool
) -> None:
    sim = two_phase_simulation(mesh, executor)
    _seed(sim)
    alpha = sim.field("alpha.water")

    expected = pyb.surface_tension_force(alpha)
    result = nb.surface_tension_force(alpha, into)

    tol = _surface_tension_tolerance(alpha, expected, executor)
    _assert_matches(result, expected, tol, f"{mesh}/{executor}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_buoyancy_flux_with_surface_tension_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str
) -> None:
    sim = two_phase_simulation(mesh, executor)
    _seed(sim)
    alpha = sim.field("alpha.water")

    expected = pyb.buoyancy_flux_with_surface_tension(alpha)
    result = nb.buoyancy_flux_with_surface_tension(alpha)

    scale = np.abs(pyb.flux_scale(alpha)).max()
    tol = _surface_tension_tolerance(alpha, expected, executor, scale)
    _assert_matches(result, expected, tol, f"{mesh}/{executor}")


@pytest.mark.parametrize("field", ["T", "TfixedGradient"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_momentum_flux_of_uncorrected_field_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str, field: str
) -> None:
    """snGrad's uncorrected branch; TfixedGradient's walls return their gradient, 50."""
    sim = two_phase_simulation(mesh, executor)
    _seed(sim)
    alpha = sim.field("alpha.water")

    expected = pyb.momentum_flux_of(alpha, field)
    result = nb.momentum_flux_of(alpha, field)

    _assert_matches(result, expected, _atomic_sums(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("snGradLimited", r"snGrad\(snGradLimited\): only the corrected and uncorrected"),
        ("gradLeastSquares", r"needs grad\(gradLeastSquares\) under Gauss linear"),
        ("interpolateUpwind", r"interpolate\(interpolateUpwind\): only the linear"),
    ],
)
def test_unsupported_scheme_raises(
    two_phase_simulation: _SimulationFactory, field: str, message: str
) -> None:
    alpha = two_phase_simulation("cartesian_nx5", "Serial").field("alpha.water")

    with pytest.raises(RuntimeError, match=message):
        _neon_refusal(alpha, "buoyancy.unsupportedScheme", field)


@pytest.mark.parametrize("entry", ["gravity_face_force", "buoyant_momentum_flux"])
def test_aliased_out_raises(two_phase_simulation: _SimulationFactory, entry: str) -> None:
    """snGrad is written into out before the face-field input is read."""
    alpha = two_phase_simulation("cartesian_nx5", "Serial").field("alpha.water")

    with pytest.raises(RuntimeError, match=f"ValueError: {entry}: out must not be an input"):
        _neon_refusal(alpha, "buoyancy.aliasedOut", entry)


@pytest.mark.parametrize(
    ("entry", "operand"),
    [
        ("interface_curvature", "out"),
        ("gravity_face_force", "ghf"),
        ("surface_tension_face_force", "sigma_k"),
        ("buoyancy_flux", "rAUf"),
        ("buoyant_momentum_flux", "force"),
        ("reconstruct", "out"),
        ("update_velocity_buoyant_split", "numerator_flux"),
        ("update_static_pressure", "gh"),
    ],
)
def test_operand_of_another_mesh_raises(
    two_phase_simulation: _SimulationFactory, entry: str, operand: str
) -> None:
    alpha = two_phase_simulation("cartesian_nx5", "Serial").field("alpha.water")

    with pytest.raises(RuntimeError, match=f"ValueError: {entry}: {operand} lives on another mesh"):
        _neon_refusal(alpha, "buoyancy.foreignMesh", entry)
