# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Boussinesq helpers of the NeoFOAM bindings against OpenFOAM's own steps.

incompressibleFluidNeoN's buoyancy builds buoyantBoussinesqPimpleFoam's pEqn.H from
``nfb.sn_grad`` (``fvc::snGrad`` with the case's scheme), ``nfb.mag_sf``,
``nfb.create_gh``/``create_ghf`` (gh.H), ``nfb.constrain_pressure`` (constrainPressure)
and ``nfb.update_velocity_buoyant`` (``U = HbyA + rAU*reconstruct(phi/rAUf)``). Each is
compared with the OpenFOAM operation on the orthogonal and the sheared mesh, the latter
the one where ``corrected`` and ``uncorrected`` snGrad differ (by ~30% of the peak there,
so a scheme selection that falls back to one of them is caught by a 5% bound).

``g = (0 -9.81 -2)`` and ``hRef = 0.5`` (``cases/common/constant``) are off-axis, so the
gh.H reference ``ghRef = g & (cmptMag(g)/|g|) * hRef`` is not just ``g_y * hRef``; the
expected ``gh`` is written out from them. The constrainPressure flux ``flux(U) +
flux(U)*interpolate(T)`` stands in for the buoyancy flux; with a seeded ``U`` that crosses
every wall it differs from ``Sf & U`` there, so the gradient it sets is nonzero on every
wall face.

``p_rgh_equation`` is solved in a closed box without a flux, with T as the unknown: the
solution is uniform, at the value its reference cell started with. Unpinned, the level would
be the linear solver's choice.

``nfb.FrameGravity`` is the same head for g - a(t), with a(t) the ``table`` of
``cases/common/constant/frameAcceleration``. The worker moves one object through the times,
so a value kept from an earlier one fails. The effective g and ghRef per time are written
out: constant/g, half of it, zero (no ghRef either) and ``(-2 0 0)``. ``box2D_emptyFirst``
checks that the boundary values skip its leading empty patch.

The tolerances are those of the other operator parities: a few ULP per face for the purely
geometric results, ``1e-9`` relative for results through a gradient reconstruction
(``rtol 1e-8`` on the GPU, whose reductions reorder the sums).
"""

from __future__ import annotations

import numpy as np
import pytest
from backends import nb, pyb
from case_setup import Field, Simulation, simulation
from conftest import EXECUTORS, MESH_NAMES

G = np.array([0.0, -9.81, -2.0])
H_REF = 0.5
GH_REF = G @ (np.abs(G) / np.linalg.norm(G)) * H_REF

SCHEMES = ["corrected", "uncorrected"]

# t -> (g - a(t), its ghRef with hRef = 0.5), from the frameAcceleration table.
FRAME_GRAVITY = {
    0.0: ((0.0, -9.81, -2.0), -5.00589902015612),
    0.5: ((0.0, -4.905, -1.0), -2.50294951007806),
    1.0: ((0.0, 0.0, 0.0), 0.0),
    2.0: ((-2.0, 0.0, 0.0), -1.0),
}


def _rtol(executor: str) -> float:
    """The relative tolerance of a comparison on ``executor``."""
    return 1e-9 if executor == "Serial" else 1e-8


def _seed(sim: Simulation) -> tuple[Field, Field, Field, Field]:
    """Smooth analytic ``T``, ``U``, ``rAU``, ``p_rgh`` on the cell centres."""
    x, y, z = sim.mesh.cell_centres.T

    T = sim.field("T")
    T[:] = 2.0 + np.sin(np.pi * x) * np.cos(np.pi * y) + 0.3 * z

    U = sim.field("U")
    # positive components: U crosses every wall face (zeroGradient walls)
    U[:] = np.stack(
        [1.0 + 0.5 * np.cos(np.pi * y), 1.0 + 0.5 * np.sin(np.pi * x), 0.5 + 0.2 * x * z], axis=1
    )

    rAU = sim.field("rAU")
    rAU[:] = 0.4 + 0.1 * np.sin(np.pi * x) * np.sin(np.pi * y)

    p_rgh = sim.field("p_rgh")
    p_rgh[:] = 1.0 + x * y - 0.5 * z

    return T, U, rAU, p_rgh


SN_GRAD_FORMS = ["runtime", "schemes"]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("form", SN_GRAD_FORMS)
def test_sn_grad_matches_openfoam(mesh: str, scheme: str, executor: str, form: str) -> None:
    T, _, _, _ = _seed(simulation(mesh, executor))
    sn_grad = nb.buoyancy.sn_grad if form == "runtime" else nb.buoyancy.sn_grad_from_schemes

    expected = pyb.fvc.sn_grad(T, scheme)
    result = sn_grad(T, scheme)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=_rtol(executor),
        atol=1e-12 * np.abs(expected).max(),
        err_msg=f"{mesh}: snGrad(T) {scheme}",
    )


@pytest.mark.parametrize("executor", EXECUTORS)
def test_sn_grad_scheme_selection_is_not_vacuous(executor: str) -> None:
    T, _, _, _ = _seed(simulation("sheared", executor))

    corrected = nb.buoyancy.sn_grad(T, "corrected")
    uncorrected = nb.buoyancy.sn_grad(T, "uncorrected")

    assert np.abs(corrected - uncorrected).max() > 0.05 * np.abs(uncorrected).max()


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_mag_sf_matches_openfoam(mesh: str, executor: str) -> None:
    simulation(mesh, executor)

    result = nb.buoyancy.mag_sf(mesh, executor)

    np.testing.assert_allclose(result, pyb.buoyancy.mag_sf(mesh), rtol=1e-14, err_msg=mesh)


# (mesh, time of the frame head); None is the static nfb.create_gh/create_ghf
HEADS = [
    *((mesh, t) for mesh in MESH_NAMES for t in (None, *FRAME_GRAVITY)),
    *(("box2D_emptyFirst", t) for t in FRAME_GRAVITY),
]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh, t", HEADS)
@pytest.mark.parametrize("head", ["gh", "ghf"])
def test_head_is_the_geopotential_of_the_centres(
    head: str, mesh: str, t: float | None, executor: str
) -> None:
    sim = simulation(mesh, executor)

    if t is None:
        g_eff, gh_ref = G, GH_REF
        result = getattr(nb.buoyancy, head)(mesh, executor)
    else:
        g_eff, gh_ref = FRAME_GRAVITY[t]
        result = nb.buoyancy.frame_head(head, mesh, executor, t)

    centres = pyb.buoyancy.face_centres(mesh)
    if head == "gh":
        # the boundary values sit on the wall faces, the tail of the face centres
        n_boundary = len(result) - len(sim.mesh.cell_centres)
        centres = np.concatenate([sim.mesh.cell_centres, centres[-n_boundary:]])
    np.testing.assert_allclose(
        result, centres @ g_eff - gh_ref, rtol=1e-13, atol=1e-13, err_msg=f"{head} {mesh} t={t}"
    )


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_constrain_pressure_matches_openfoam(mesh: str, executor: str) -> None:
    T, U, rAU, p_rgh = _seed(simulation(mesh, executor))

    expected = pyb.buoyancy.constrain_pressure(p_rgh, U, rAU, T)
    result = nb.buoyancy.constrain_pressure(p_rgh, U, rAU, T)

    assert np.abs(expected).min() > 0.0, "the flux must leave every wall face open"
    np.testing.assert_allclose(
        result,
        expected,
        rtol=_rtol(executor),
        atol=1e-12 * np.abs(expected).max(),
        err_msg=f"{mesh}: fixedFluxPressure gradient",
    )


def test_constrain_pressure_rejects_a_flux_of_another_mesh() -> None:
    _, U, rAU, p_rgh = _seed(simulation("cartesian_nx5", "Serial"))

    with pytest.raises(RuntimeError, match="phiHbyA lives on another mesh"):
        nb.buoyancy.constrain_pressure_with_foreign_flux(p_rgh, U, rAU)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_update_velocity_buoyant_matches_openfoam(mesh: str, executor: str) -> None:
    T, U, rAU, _ = _seed(simulation(mesh, executor))

    expected = pyb.buoyancy.update_velocity_buoyant(U, rAU, T)
    result = nb.buoyancy.update_velocity_buoyant(U, rAU, T)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=_rtol(executor),
        atol=1e-12 * np.abs(expected).max(),
        err_msg=f"{mesh}: U + rAU*reconstruct(phi/rAUf)",
    )


@pytest.mark.parametrize("executor", EXECUTORS)
def test_p_rgh_equation_keeps_the_value_of_the_reference_cell(executor: str) -> None:
    T = simulation("cartesian_nx5", executor).field("T")
    start = 1.0 + np.arange(len(np.asarray(T)))
    T[:] = start

    result = nb.buoyancy.p_rgh_equation(T, reference_cell=3)

    np.testing.assert_allclose(result, np.full_like(start, start[3]), rtol=1e-9)
