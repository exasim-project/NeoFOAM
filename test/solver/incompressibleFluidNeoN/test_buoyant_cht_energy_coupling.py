# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A coupling loop around the fluid's energy equation alone (``wraps: {fluid: [solve_T]}``).

``ENERGY_ONLY`` (``_buoyant_cht.py``) lays a ``system/coupling.yaml`` over ``BUOYANT_CHT``
(see ``test_buoyant_cht``) that wraps the fluid's ``solve_T`` instead of its PIMPLE loop:
each step solves momentum and pressure once, then the loop repeats the energy equations
of the air and the plate. Both modes run (``_helpers.run``: one process each, one
``Foam::Time`` per process) and the tests compare them.

What must hold, and why the bounds:

* momentum and pressure run once per step in the energy mode, the energy equation once
  per coupling pass; with the PIMPLE loop wrapped all three run every pass (which shows
  the counts see the repeated passes);
* the loop converges every step and its sides agree on the wall temperature to 1e-6 K
  (as in ``test_buoyant_cht``, the 1e-10 relative limit is ~1e-7 K): ``WALL_T_TOL`` = 3e-9
  of the wall's peak, just above 300 K;
* the result matches the wrapped PIMPLE loop. The two differ by the lag of the buoyancy:
  the energy mode's step takes the ``rhok`` of the step before (the PIMPLE loop's, that
  of its own energy solve). At this coarse step (0.1 s, five steps from rest) the flow is
  still accelerating, so the lag shows in the velocity (measured 2.2e-3 m/s of a 7.9e-3
  m/s peak, 0.28 of it). The flow accelerates from rest over the five steps, so one step of
  lagged buoyancy holds it back by about a fifth of its peak: ``U_TOL`` = 0.5 of the peak
  (4e-3 m/s; the earlier bound, the buoyant acceleration of one step of lag,
  ``g beta 20 K dt`` = 6.5e-2 m/s, was 8 peaks). The air barely moves in 0.5 s, so the heat
  is conducted: the interface heat (measured 4e-6 relative), its wall temperature
  (3.4e-6 K) and the air's cells (3.3e-4 K of a 7.3 K rise) hardly see the lag; the bounds
  leave a factor ~25: ``HEAT_TOL`` = 1e-4, ``LAG_WALL_T_TOL`` = 3e-7 and ``LAG_AIR_T_TOL``
  = 3e-5 of the peak (just above 300 K; 1e-4 K and 1e-2 K).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run

from solver.incompressibleFluidNeoN._buoyant_cht import ENERGY_ONLY, meshed, run_cht

STEPS, MAX_ITERATIONS = 5, 30
#: Fractions of the peak of the expected values (see the module docstring).
WALL_T_TOL = 3e-9
HEAT_TOL = 1e-4
LAG_WALL_T_TOL = 3e-7
LAG_AIR_T_TOL = 3e-5
U_TOL = 0.5


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """What the case computed with the PIMPLE loop wrapped and with the energy alone."""
    root: Path = tmp_path_factory.mktemp("buoyantChtEnergy")
    return {
        "pimple": run(meshed(root / "pimple"), run_cht, timeout=900),
        "energy": run(meshed(root / "energy", ENERGY_ONLY), run_cht, timeout=900),
    }


def _passes(run: dict[str, Any]) -> int:
    """The coupling passes of all steps (the leader's, the solid's, iterations)."""
    (iterations,) = run["iterations"].values()
    return int(sum(iterations))


def test_energy_coupling_solves_the_flow_once_per_step(runs: dict[str, Any]) -> None:
    energy = runs["energy"]

    assert energy["fluid"]["runs"] == {
        "momentum": STEPS,
        "continuity": STEPS,
        "solve_energy": 0,
        "solve_T": _passes(energy),
    }


def test_pimple_coupling_solves_the_flow_every_pass(runs: dict[str, Any]) -> None:
    pimple = runs["pimple"]
    passes = _passes(pimple)

    assert pimple["fluid"]["runs"] == {
        "momentum": passes,
        "continuity": passes,
        "solve_energy": passes,
        "solve_T": 0,
    }


def test_energy_coupling_converges_every_step(runs: dict[str, Any]) -> None:
    (iterations,) = runs["energy"]["iterations"].values()

    assert len(iterations) == STEPS
    assert max(iterations) < MAX_ITERATIONS


def test_energy_coupling_sides_agree_on_the_wall_temperature(runs: dict[str, Any]) -> None:
    energy = runs["energy"]

    assert_close(
        energy["fluid"]["patches"]["interface"]["wall_T"],
        energy["solid"]["top"]["wall_T"],
        WALL_T_TOL,
        "buoyantChtEnergyOnly: wall T of fluid and plate",
    )


def test_energy_coupling_matches_the_pimple_coupling_s_interface_heat(
    runs: dict[str, Any],
) -> None:
    interfaces = {mode: run["fluid"]["patches"]["interface"] for mode, run in runs.items()}
    heat = {mode: float(np.dot(side["q"], side["areas"])) for mode, side in interfaces.items()}

    assert_close(
        np.array(heat["energy"]), np.array(heat["pimple"]), HEAT_TOL, "buoyantCht: interface heat"
    )


@pytest.mark.parametrize(
    ("where", "field", "tol"),
    [
        ("patch", "wall_T", LAG_WALL_T_TOL),
        ("cells", "T", LAG_AIR_T_TOL),
        ("cells", "U", U_TOL),
    ],
)
def test_energy_coupling_matches_the_pimple_coupling(
    runs: dict[str, Any], where: str, field: str, tol: float
) -> None:
    def values(run: dict[str, Any]) -> Any:
        fluid = run["fluid"]
        return fluid["patches"]["interface"][field] if where == "patch" else fluid["cells"][field]

    assert_close(
        values(runs["energy"]),
        values(runs["pimple"]),
        tol,
        f"buoyantCht: fluid {field} with the energy alone against the PIMPLE loop wrapped",
    )
