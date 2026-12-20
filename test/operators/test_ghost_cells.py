# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The fields NeoN holds on a decomposed mesh: processor faces, ghost cells and their state.

A surface field keeps the processor faces behind the internal faces, a volume field the
neighbour rank's cells, its ghost cells, behind its own. A field computed from others has
exchanged ghost cells only if all of them have; a write of the own cells leaves the ghost
cells behind, and an interpolation then raises on a decomposed mesh.
"""

from __future__ import annotations

import numpy as np
import pytest
from backends import nb, pyb
from case_setup import Simulation, flux, simulation
from conftest import EXECUTORS, MESH_NAMES

TWO_RANKS = "sheared_np2"


def _seed_velocity(sim: Simulation) -> None:
    x, y, z = sim.mesh.cell_centres.T
    sim.field("U")[:] = np.column_stack([1.0 + np.sin(y + z), 0.5 + np.cos(x), 0.1 + x * z])


@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_flux_read_and_written_back_is_openfoams(mesh: str) -> None:
    sim = simulation(mesh, "Serial")
    _seed_velocity(sim)
    phi = flux(sim.field("U"))
    expected = pyb.phi(phi)

    nb.write_flux(phi)

    np.testing.assert_array_equal(nb.phi(phi), expected, err_msg="read")
    np.testing.assert_array_equal(pyb.written_flux(phi), expected, err_msg="written back")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_bound_matches_openfoam(mesh: str, executor: str) -> None:
    """T is negative left of the two ranks' split only: rank 1 has nothing to bound itself."""
    sim = simulation(mesh, executor)
    x, y, z = sim.mesh.cell_centres.T
    x = (x - x.min()) / np.ptp(x)
    T = sim.field("T")
    T[:] = np.where((x > 0.2) & (x < 0.5) & (y < 0.5), -1.0, 1.0 + x + 2.0 * y + 3.0 * z)

    expected = pyb.bound(T, 1e-3)
    result = nb.bound(T, 1e-3)

    assert expected.min() >= 1e-3
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12 * expected.max(), err_msg=mesh)


# the ghost cells of T and U are exchanged, stale's are not
GHOSTS_EXCHANGED = {
    "x = T": True,
    "x = stale": False,
    "x = T * T": True,
    "x = T + stale": False,
    "x = stale * T": False,
    "x = T; x += T": True,
    "x = T; x += stale": False,
    "x = T; x -= stale": False,
    "x = T; x *= stale": False,
    "x = T; x /= stale": False,
    "x = T; x[:] = stale": False,
    "x = T; x.assign(stale)": False,
    "x = stale; x[:] = T": True,
    "x = stale; x.assign(T)": True,
    "x = T; nfb.linear_combination(1.0, T, 1.0, stale, x)": False,
    "x = stale; nfb.linear_combination(1.0, T, 1.0, T, x)": True,
    "x = T; nfb.update_mixture_density(stale, 1000.0, 1.0, x)": False,
    "x = stale; nfb.update_mixture_density(T, 1000.0, 1.0, x)": True,
    "x = T; nfb.evaluate_explicit(nn.exp.div(phi), gauss_linear, x.internal_vector())": False,
    "x = T; np.asarray(x.internal_vector())[0] = 0.0": False,
    "x = U; nfb.update_velocity(U, T, T, x, rt)": False,
    "x = U; nfb.update_velocity_buoyant(U, T, phi, one, x)": False,
    "x = T; nfb.mules_correct(x, phi, phi * 1.0, nfb.MulesControls(0.02))": False,
}


@pytest.mark.parametrize("statement, exchanged", GHOSTS_EXCHANGED.items())
def test_ghost_cells_count_as_exchanged_only_if_every_input_has_them(
    statement: str, exchanged: bool
) -> None:
    simulation(TWO_RANKS, "Serial")

    assert nb.ghosts_exchanged(statement, TWO_RANKS).tolist() == [exchanged, exchanged]


def test_interpolation_raises_until_the_ghost_cells_are_exchanged() -> None:
    simulation(TWO_RANKS, "Serial")

    exchanged = "x = stale; x.correct_boundary_conditions()"

    assert nb.interpolation_raises("x = stale", TWO_RANKS).tolist() == [True, True]
    assert nb.interpolation_raises(exchanged, TWO_RANKS).tolist() == [False, False]


@pytest.mark.parametrize("executor", EXECUTORS)
def test_assigned_and_summed_ghost_cells_hold_the_neighbour_values(executor: str) -> None:
    sim = simulation(TWO_RANKS, executor)
    T = sim.field("T")
    T[:] = 1.0 + np.arange(len(sim.mesh.cell_centres))

    result = nb.interpolate_after("x = stale; x[:] = T; x += T", T)

    np.testing.assert_allclose(result, 2.0 * nb.interpolate_after("x = T", T), rtol=1e-14)
    assert np.ptp(result) > 0.0
