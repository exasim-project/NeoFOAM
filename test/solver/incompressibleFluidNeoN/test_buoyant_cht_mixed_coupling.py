# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A Robin (mixed) fluid-solid interface against Dirichlet-Neumann, the energy alone coupled.

``MIXED`` (``_buoyant_cht.py``) lays the coupled patches ``coupledMixed`` (fluid and plate)
and a loop around both energy equations over ``BUOYANT_CHT`` (see ``test_buoyant_cht``);
``ENERGY_ONLY`` is the same loop with the Dirichlet-Neumann pair (fluid
``coupledTemperature``, plate ``coupledHeatFlux``). Both run unrelaxed, one process each
(``_helpers.run``).

What must hold, and why the bounds:

* each side takes the partner's near-wall temperature and ``kDelta``, so at convergence
  the two sides agree on the wall temperature (1e-6 K, as in ``test_buoyant_cht``: the
  relative limit 1e-10 is ~3e-8 K; ``T_TOL`` = 3e-9 of the peak, just above 300 K) and the
  heat into the fluid is the heat out of the plate (``HEAT_TOL`` 1e-6: the same 3e-8 K
  against the 20 K that drives the heat is ~1e-9);
* the converged step is the Dirichlet-Neumann one: the air's cells and wall to
  ``T_TOL``, the interface heat to ``HEAT_TOL`` (measured 1e-11 K and 5e-13);
* on the 20 faces of this interface the Robin iteration needs fewer passes per step
  (measured 5 against 7, the final pass included). Dirichlet-Neumann's loop also checks
  the change of ``q``, which ``coupledMixed`` does not send.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run

from solver.incompressibleFluidNeoN._buoyant_cht import ENERGY_ONLY, MIXED, meshed, run_cht

STEPS = 5
#: Fractions of the peak of the expected values (see the module docstring).
T_TOL = 3e-9
HEAT_TOL = 1e-6


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """What the Dirichlet-Neumann and the mixed interface computed."""
    root: Path = tmp_path_factory.mktemp("buoyantChtMixed")
    return {
        "dirichletNeumann": run(
            meshed(root / "dirichletNeumann", ENERGY_ONLY), run_cht, timeout=900
        ),
        "mixed": run(meshed(root / "mixed", MIXED), run_cht, timeout=900),
    }


def _heat(side: dict[str, Any], flux: str) -> np.ndarray:
    """The heat through a side of the interface, in W (per unit depth of the 2D case)."""
    return np.array(np.dot(side[flux], side["areas"]))


def test_mixed_coupling_sides_are_mixed(runs: dict[str, Any]) -> None:
    mixed = runs["mixed"]

    assert mixed["fluid"]["patches"]["interface"]["type"] == "CoupledMixed"
    assert mixed["solid"]["top"]["type"] == "CoupledMixed"


@pytest.mark.parametrize(
    ("run", "iterations"),
    [("dirichletNeumann", [7] * STEPS), ("mixed", [5] * STEPS)],
)
def test_mixed_coupling_converges_in_iterations(
    runs: dict[str, Any], run: str, iterations: list[int]
) -> None:
    assert list(runs[run]["iterations"].values()) == [iterations]


def test_mixed_coupling_sides_agree_on_the_wall_temperature(runs: dict[str, Any]) -> None:
    mixed = runs["mixed"]

    assert_close(
        mixed["fluid"]["patches"]["interface"]["wall_T"],
        mixed["solid"]["top"]["wall_T"],
        T_TOL,
        "buoyantChtMixed: wall T of fluid and plate",
    )


def test_mixed_coupling_conserves_the_interface_heat(runs: dict[str, Any]) -> None:
    mixed = runs["mixed"]

    assert_close(
        _heat(mixed["fluid"]["patches"]["interface"], "q"),
        _heat(mixed["solid"]["top"], "q_out"),
        HEAT_TOL,
        "buoyantChtMixed: heat into the fluid vs out of the plate",
    )


def test_mixed_coupling_matches_dirichlet_neumann_s_interface_heat(runs: dict[str, Any]) -> None:
    heat = {mode: _heat(run["fluid"]["patches"]["interface"], "q") for mode, run in runs.items()}

    assert_close(heat["mixed"], heat["dirichletNeumann"], HEAT_TOL, "buoyantCht: heat")


@pytest.mark.parametrize(
    ("where", "field"), [("patch", "wall_T"), ("cells", "T")], ids=["wall", "air"]
)
def test_mixed_coupling_matches_dirichlet_neumann_s_temperature(
    runs: dict[str, Any], where: str, field: str
) -> None:
    def values(run: dict[str, Any]) -> Any:
        fluid = run["fluid"]
        return fluid["patches"]["interface"][field] if where == "patch" else fluid["cells"][field]

    assert_close(
        values(runs["mixed"]),
        values(runs["dirichletNeumann"]),
        T_TOL,
        f"buoyantCht: {where} T, mixed vs Dirichlet-Neumann",
    )
