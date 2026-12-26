# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A coupling loop around the fluid's energy equation alone (``wraps: {fluid: [solve_T]}``).

``ENERGY_ONLY`` writes over the heated plate case (see ``test_heated_plate``) the tutorial's
``system/coupling.yaml`` with the fluid's ``solve_T`` wrapped instead of its PIMPLE loop: each
step solves momentum and pressure once, then the loop repeats the energy equations of the
fluid and the plate. Both modes run (``_helpers.run``, a process each) and the tests compare.

The bounds, as fractions of the expected peak: in the forced flow over the plate the
buoyancy hardly matters, so the modes differ by what the coupling leaves unconverged: its
relative limit 1e-5 on ``T`` bounds the wall temperature, ``WALL_T_TOL`` 9.9e-6 of the
301.35 K peak (3e-3 K; measured 3.7e-6 K), and its 1e-5 on ``q`` the heat through the
interface, ``HEAT_TOL`` (measured 3e-8).

The energy alone is solved on the final iteration, as on NeoN: ``TFinal``'s solver and
relaxation, whatever the PIMPLE loop left the mesh's flag at. ``ENERGY_FINAL_T`` gives
``T`` (not ``TFinal``) one relaxed (0.5) solver sweep; the run must be the energy
run, with the same iterations and its wall temperature to the 1e-12 of the ``T`` solves
(``FINAL_T_TOL`` 3e-12 of the peak = 9e-10 K, measured 6e-12 K).
"""

from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run

from neofoam.tooling.casebuild import empty, patch, write
from solver.incompressibleFluid._heated_plate import CASE, meshed, run_cht

STEPS, MAX_ITERATIONS = 3, 30

#: the coupling loop around the energy equations alone
ENERGY_ONLY = empty() | write(
    "system/coupling.yaml",
    {
        "exchanges": [
            {
                "name": "interface",
                "ports": {"fluid": "interface", "solid": "top"},
                "mapping": "nearest-neighbor",
            }
        ],
        "couplings": [
            {
                "name": "cht",
                "scheme": "serial",
                "maxIterations": 30,
                "exchanges": [
                    {"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.1}}
                ],
                "convergence": [
                    {"type": "relative", "data": "T", "limit": 1.0e-5},
                    {"type": "relative", "data": "q", "limit": 1.0e-5},
                ],
                "wraps": {
                    "fluid": {"operations": ["solve_T"]},
                    "solid": {"operations": ["solve_T"]},
                },
            }
        ],
    },
)
#: the tutorial's fluid solvers, with a T that is not TFinal: one relaxed solver sweep
ENERGY_FINAL_T = ENERGY_ONLY | patch(
    "system/fluid/fvSolution",
    {
        "solvers.T": {
            "solver": "PBiCGStab",
            "preconditioner": "DILU",
            "tolerance": 1e-12,
            "relTol": 0,
            "maxIter": 1,
        },
        "solvers.TFinal": {
            "solver": "PBiCGStab",
            "preconditioner": "DILU",
            "tolerance": 1e-12,
            "relTol": 0,
            "maxIter": 1000,
        },
        "relaxationFactors": {"equations": {"T": 0.5, "TFinal": 1}},
    },
    remove=['solvers."(T|TFinal)"'],
)
#: Fractions of the expected peak (see the module docstring).
WALL_T_TOL = 9.9e-6
HEAT_TOL = 1e-5
FINAL_T_TOL = 3e-12


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """The coupled run with the PIMPLE loop wrapped, with the energy alone, and with a relaxed T."""
    root = tmp_path_factory.mktemp("heatedPlateEnergy")
    return {
        mode: run(meshed(CASE | overlay, root / mode), run_cht)
        for mode, overlay in (
            ("pimple", empty()),
            ("energy", ENERGY_ONLY),
            ("energy_final_T", ENERGY_FINAL_T),
        )
    }


def _passes(run: dict[str, Any]) -> int:
    """The coupling passes of all steps (the leader's, the solid's, iterations)."""
    (iterations,) = run["iterations"].values()
    return int(sum(iterations))


def test_energy_coupling_solves_the_flow_once_per_step(runs: dict[str, Any]) -> None:
    energy = runs["energy"]

    assert energy["runs"] == {
        "momentum": STEPS,
        "continuity": STEPS,
        "solve_energy": 0,
        "solve_T": _passes(energy),
    }


def test_pimple_coupling_solves_the_flow_every_pass(runs: dict[str, Any]) -> None:
    pimple = runs["pimple"]
    passes = _passes(pimple)

    assert pimple["runs"] == {
        "momentum": passes,
        "continuity": passes,
        "solve_energy": passes,
        "solve_T": 0,
    }


def test_energy_coupling_converges_every_step(runs: dict[str, Any]) -> None:
    (iterations,) = runs["energy"]["iterations"].values()

    assert len(iterations) == STEPS
    assert max(iterations) < MAX_ITERATIONS


def test_energy_coupling_matches_the_pimple_coupling_s_wall_temperature(
    runs: dict[str, Any],
) -> None:
    assert_close(
        runs["energy"]["fluid"]["interface"]["wall_T"],
        runs["pimple"]["fluid"]["interface"]["wall_T"],
        WALL_T_TOL,
        "heatedPlate: wall T with the energy alone against the PIMPLE loop wrapped",
    )


def test_energy_coupling_matches_the_pimple_coupling_s_interface_heat(
    runs: dict[str, Any],
) -> None:
    interfaces = {mode: runs[mode]["fluid"]["interface"] for mode in ("energy", "pimple")}
    heat = {mode: float(np.dot(side["q"], side["areas"])) for mode, side in interfaces.items()}

    assert_close(heat["energy"], heat["pimple"], HEAT_TOL, "heatedPlate: interface heat")


def test_energy_coupling_solves_T_with_the_final_settings(runs: dict[str, Any]) -> None:
    final_T, energy = runs["energy_final_T"], runs["energy"]

    assert final_T["iterations"] == energy["iterations"]
    assert_close(
        final_T["fluid"]["interface"]["wall_T"],
        energy["fluid"]["interface"]["wall_T"],
        FINAL_T_TOL,
        "heatedPlate: wall T with a relaxed T entry against the energy run",
    )
