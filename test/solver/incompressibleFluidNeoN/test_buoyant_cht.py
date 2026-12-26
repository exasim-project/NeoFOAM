# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Buoyant conjugate heat transfer: the NeoN Boussinesq fluid over a NeoN plate (``multiRun``).

``BUOYANT_CHT`` (``test/_templates/neon_fluid.py``): air (``incompressibleFluidNeoN`` with
the Boussinesq model, laminar) in a 1 x 0.5 m box, 20 x 10 cells, over a 1 x 0.1 m plate
(``heatConductionNeoN``, 20 x 4 cells) whose left half starts at, and is held from below at,
320 K; the rest is at 300 K. Dirichlet-Neumann at y = 0 (the fluid's ``coupledTemperature``,
the plate's ``coupledHeatFlux``) through 20 matching faces, serial, five steps of 0.1 s.

What must hold, and why the bounds:

* each step's coupling loop converges (``relative`` 1e-10 on ``T`` and ``q``) before
  ``maxIterations``;
* the two sides agree at the interface: the converged change of ``T`` (``q``) between the
  last two iterations is below 1e-10 of its norm, about 1.4e-7 K (and 1e-10 of the heat),
  so 1e-6 K and 1e-8 of the heat leave margin for the 1e-12 linear solves: ``WALL_T_TOL``
  = 3e-9 of the wall temperature's peak (just above 300 K, so under 1e-6 K) and
  ``HEAT_TOL`` = 1e-8; the matching faces make nearest-neighbor mapping the identity, so
  no mapping error enters: their face centres agree to ``POINT_TOL`` = 1e-12 of the
  largest coordinate (under 1 m);
* both regions end at 0.5 s, to ``TIME_TOL`` = 1e-12 of it;
* heat flows out of the hot half into the air, and the interface there lies between the
  air's 300 K and the plate's 320 K;
* the warmed air rises: above the hot half the mean vertical velocity is upward, above
  the cold half downward (the box is closed, so each horizontal section carries no net
  flux); no speed exceeds ``U_MAX``, what buoyancy alone gives the hottest air, 20 K above
  ``TRef``, without friction in 0.5 s: ``g beta 20 K t``;
* every repeated coupling pass of a step starts from the fluid's state at the step's
  first pass: the fluid declares the fields its PIMPLE passes change as its iteration
  state, restored by a copy, so exactly (``run_cht`` records the change at each pass
  start); without it a pass would continue from the previous one, an extra outer
  corrector. Not ``T``: each pass solves it again from the previous pass's, which its
  equation relaxation relaxes against (``test_buoyant_cht_relaxed``).

The run is a process of its own (``_helpers.run``): Kokkos and ``Foam::Time`` are per process.
"""

from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run

from neofoam.solver.incompressibleFluidNeoN.coupled_patches import PATCH_TYPES
from neofoam.solver.regions import coupled_entries
from neofoam.tooling.casebuild import CaseDir
from solver.incompressibleFluidNeoN._buoyant_cht import meshed, run_cht

END_TIME, STEPS, MAX_ITERATIONS = 0.5, 5, 30
#: Fractions of the peak of the expected values (see the module docstring).
WALL_T_TOL = 3e-9
HEAT_TOL = 1e-8
POINT_TOL = 1e-12
TIME_TOL = 1e-12
T_AIR, T_HOT = 300.0, 320.0
U_MAX = 9.81 * 3.3333333e-3 * (T_HOT - T_AIR) * END_TIME


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """The meshed case."""
    return meshed(tmp_path_factory.mktemp("buoyantCht") / "case")


@pytest.fixture(scope="module")
def cht(case: CaseDir) -> dict[str, Any]:
    """What the run computed."""
    return run(case, run_cht, timeout=900)


def _interface(cht: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The fluid's and the solid's side of the interface."""
    return cht["fluid"]["patches"]["interface"], cht["solid"]["top"]


def test_buoyant_cht_regions_reach_the_end_time(cht: dict[str, Any]) -> None:
    times = np.array(list(cht["time"].values()))

    assert_close(times, np.full(2, END_TIME), TIME_TOL, "buoyantCht: end time")


def test_buoyant_cht_converges_every_step(cht: dict[str, Any]) -> None:
    # the leader: the last region
    (iterations,) = cht["iterations"].values()

    assert len(iterations) == STEPS
    assert max(iterations) < MAX_ITERATIONS


def test_buoyant_cht_sides_are_the_dirichlet_neumann_pair(cht: dict[str, Any]) -> None:
    fluid, solid = _interface(cht)

    assert (fluid["type"], solid["type"]) == ("CoupledTemperature", "CoupledHeatFlux")
    # matching faces, both in x order: nearest-neighbor is the identity
    assert_close(fluid["points"], solid["points"], POINT_TOL, "buoyantCht: interface faces")


def test_buoyant_cht_sides_agree_on_the_wall_temperature(cht: dict[str, Any]) -> None:
    fluid, solid = _interface(cht)

    assert_close(fluid["wall_T"], solid["wall_T"], WALL_T_TOL, "buoyantCht: wall T")


def test_buoyant_cht_heat_leaving_the_plate_enters_the_fluid(cht: dict[str, Any]) -> None:
    fluid, solid = _interface(cht)
    into_fluid = float(np.dot(fluid["q"], fluid["areas"]))
    out_of_plate = float(np.dot(solid["q_out"], solid["areas"]))

    assert into_fluid > 0
    assert_close(np.array(into_fluid), np.array(out_of_plate), HEAT_TOL, "buoyantCht: heat")


def test_buoyant_cht_hot_half_heats_the_air(cht: dict[str, Any]) -> None:
    fluid, _ = _interface(cht)
    x = np.asarray(fluid["points"])[:, 0]
    hot = x < 0.5

    assert np.all(np.asarray(fluid["q"])[hot] > 0)


def test_buoyant_cht_hot_half_s_wall_is_between_the_air_and_the_plate(
    cht: dict[str, Any],
) -> None:
    fluid, _ = _interface(cht)
    hot = np.asarray(fluid["points"])[:, 0] < 0.5

    assert np.all(
        (T_AIR < np.asarray(fluid["wall_T"])[hot]) & (np.asarray(fluid["wall_T"])[hot] < T_HOT)
    )


def test_buoyant_cht_warm_air_rises_over_the_hot_half(cht: dict[str, Any]) -> None:
    cells = cht["fluid"]["cells"]
    x = np.asarray(cells["centres"])[:, 0]
    U = np.asarray(cells["U"])

    assert U[x < 0.5, 1].mean() > 0


def test_buoyant_cht_air_sinks_over_the_cold_half(cht: dict[str, Any]) -> None:
    cells = cht["fluid"]["cells"]
    x = np.asarray(cells["centres"])[:, 0]

    assert np.asarray(cells["U"])[x > 0.5, 1].mean() < 0


def test_buoyant_cht_air_stays_slower_than_free_buoyant_acceleration(cht: dict[str, Any]) -> None:
    U = np.asarray(cht["fluid"]["cells"]["U"])

    assert float(np.linalg.norm(U, axis=1).max()) < U_MAX


def test_buoyant_cht_written_temperature_restarts_coupled(
    case: CaseDir, cht: dict[str, Any]
) -> None:
    written = case.path / str(END_TIME) / "fluid" / "T"

    assert coupled_entries(written, PATCH_TYPES) == {"interface": "coupledTemperature"}


@pytest.mark.parametrize("field", ["U", "p", "p_rgh", "phi", "rhok"])
def test_buoyant_cht_repeated_passes_start_where_the_step_s_first_did(
    cht: dict[str, Any], field: str
) -> None:
    assert cht["fluid"]["pass_start_change"][field] == 0.0
