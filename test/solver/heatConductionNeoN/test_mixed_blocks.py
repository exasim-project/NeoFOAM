# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Two solid blocks coupled through a Robin (mixed) interface, against Dirichlet-Neumann.

The coupledBlocks tutorial (see ``test_coupled_blocks``) with the right block in 3 rows
of cells like the left (``MATCHING_FACES``), so the 3 interface faces match one to one.
The steady profile is the same: linear in each block, the interface at 325 K, the heat
flux ``k_l (400 - 325) / 1 = 75 W/m^2`` from left to right. Three runs, each a process
of its own (``_helpers.run``):

* ``dirichletNeumann``: coupledBlocks' Dirichlet-Neumann pair, serial with Aitken;
* ``mixed``: both sides ``coupledMixed`` (each takes the partner's near-wall temperature
  and ``kDelta``: OpenFOAM's ``turbulentTemperatureCoupledBaffleMixed``), serial with
  Aitken around each region's ``solve_T``, converged on ``T`` alone;
* ``mixedUnrelaxed``: the same without relaxation.

At convergence the mixed condition makes wall temperature and heat flux agree on both
sides, so every run reaches the same profile, to ``test_coupled_blocks``' ``T_TOL``
(2.5e-9 of the peak, under 1e-6 K): FV is exact on a linear profile, the coupling
converges to a relative 1e-10. The heat flux follows to ``kDelta`` times 1e-6 K
(``kDelta`` at most ``2 k_r / dx = 36 W/m^2/K``), 1e-4 W/m^2: ``FLUX_TOL`` = 1.3e-6 of
the 75 W/m^2.

The iteration counts are this case's, measured: on a one-dimensional interface Aitken
fits the one error mode exactly, so the Robin interface needs as many iterations as
Dirichlet-Neumann (steady steps: the partner's ``kDelta``, a half cell's conductance,
is far stiffer than the partner block's). Without relaxation the Robin iteration still
converges, where this Dirichlet-Neumann pair diverges.
"""

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import COUPLED_BLOCKS, coupled

from neofoam.solver.regions import coupled_entries
from neofoam.tooling.casebuild import CaseDir, empty, field, patch
from solver.heatConductionNeoN._runs import Coupled, build_meshed, solve_coupled
from solver.heatConductionNeoN.test_coupled_blocks import T_TOL

# the right block in 3 rows of cells, as the left
MATCHING_FACES = COUPLED_BLOCKS | patch(
    "system/right/blockMeshDict", blocks="( hex (0 1 2 3 4 5 6 7) (6 3 1) simpleGrading (1 1 1) )"
)
# the tutorial's coupling converged on T alone
MIXED_COUPLING = {
    "name": "coupling",
    "scheme": "serial",
    "maxIterations": 100,
    "exchanges": [{"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.5}}],
    "convergence": [{"type": "relative", "data": "T", "limit": 1.0e-10}],
    "wraps": {"left": {"operations": ["solve_T"]}, "right": {"operations": ["solve_T"]}},
}
MIXED_SIDES = (
    empty()
    | field("left/T", bc={"interface": coupled("coupledMixed", 350.0)})
    | field("right/T", bc={"interface": coupled("coupledMixed", 350.0)})
)
RUNS = {
    "dirichletNeumann": MATCHING_FACES,
    "mixed": MATCHING_FACES
    | MIXED_SIDES
    | patch("system/coupling.yaml", couplings=[MIXED_COUPLING]),
    "mixedUnrelaxed": MATCHING_FACES
    | MIXED_SIDES
    | patch(
        "system/coupling.yaml", couplings=[MIXED_COUPLING | {"exchanges": [{"name": "interface"}]}]
    ),
}
MIXED_RUNS = ["mixed", "mixedUnrelaxed"]
T_INTERFACE = 325.0
# per cell in blockMesh order (x fastest): 400 - 75 x on left, 325 - 25 (x - 1) on right
STEADY_T = {
    "left": np.array([390.625, 371.875, 353.125, 334.375] * 3),
    "right": np.array(
        [
            322.916666666667,
            318.75,
            314.583333333333,
            310.416666666667,
            306.25,
            302.083333333333,
        ]
        * 3
    ),
}
# into each region, per face area
HEAT_FLUX = {"left": -75.0, "right": 75.0}
#: A fraction of the 75 W/m^2 (see the module docstring).
FLUX_TOL = 1.3e-6


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[CaseDir, Coupled]]:
    root = tmp_path_factory.mktemp("mixedBlocks")
    done = {}
    for name, pipeline in RUNS.items():
        case = build_meshed(pipeline, root / name, "left", "right")
        done[name] = (case, run(case, solve_coupled))
    return done


@pytest.mark.parametrize("region", ["left", "right"])
@pytest.mark.parametrize("run_name", list(RUNS))
def test_mixed_blocks_reach_the_steady_profile(
    runs: dict[str, tuple[CaseDir, Coupled]], run_name: str, region: str
) -> None:
    T = runs[run_name][1].regions[region].T

    assert_close(T, STEADY_T[region], T_TOL, f"{run_name}/{region} T")


@pytest.mark.parametrize("region", ["left", "right"])
@pytest.mark.parametrize("run_name", MIXED_RUNS)
def test_mixed_blocks_match_dirichlet_neumann(
    runs: dict[str, tuple[CaseDir, Coupled]], run_name: str, region: str
) -> None:
    mixed = runs[run_name][1].regions[region].T
    reference = runs["dirichletNeumann"][1].regions[region].T

    assert_close(mixed, reference, T_TOL, f"{run_name}/{region} T vs Dirichlet-Neumann")


@pytest.mark.parametrize("run_name", MIXED_RUNS)
def test_mixed_blocks_sides_are_mixed(
    runs: dict[str, tuple[CaseDir, Coupled]], run_name: str
) -> None:
    regions = runs[run_name][1].regions

    assert {region: data.patches["interface"].type for region, data in regions.items()} == {
        "left": "CoupledMixed",
        "right": "CoupledMixed",
    }


@pytest.mark.parametrize("region", ["left", "right"])
@pytest.mark.parametrize("run_name", MIXED_RUNS)
def test_mixed_blocks_conserve_the_heat_flux(
    runs: dict[str, tuple[CaseDir, Coupled]], run_name: str, region: str
) -> None:
    heat_flux = runs[run_name][1].regions[region].patches["interface"].heat_flux

    assert_close(
        heat_flux,
        np.full_like(heat_flux, HEAT_FLUX[region]),
        FLUX_TOL,
        f"{run_name}/{region} interface heat flux",
    )


@pytest.mark.parametrize("region", ["left", "right"])
@pytest.mark.parametrize("run_name", MIXED_RUNS)
def test_mixed_blocks_write_the_interface_temperature(
    runs: dict[str, tuple[CaseDir, Coupled]], run_name: str, region: str
) -> None:
    written = runs[run_name][1].regions[region].patches["interface"].written_T

    # the face values refreshed after the last solve, not the reference value received
    assert_close(
        written, np.full_like(written, T_INTERFACE), T_TOL, f"{run_name}/{region} written T"
    )


@pytest.mark.parametrize("region", ["left", "right"])
def test_mixed_blocks_written_temperature_restarts_coupled(
    runs: dict[str, tuple[CaseDir, Coupled]], region: str
) -> None:
    written = runs["mixed"][0].path / "2e+06" / region / "T"

    assert coupled_entries(written, {"coupledMixed": "calculated"}) == {"interface": "coupledMixed"}


@pytest.mark.parametrize(
    ("run_name", "iterations"),
    [("dirichletNeumann", [5, 5]), ("mixed", [5, 5]), ("mixedUnrelaxed", [38, 9])],
)
def test_mixed_blocks_converge_in_iterations(
    runs: dict[str, tuple[CaseDir, Coupled]], run_name: str, iterations: list[int]
) -> None:
    # right steps last and leads; the final iteration included
    assert runs[run_name][1].iterations == {"right": iterations}
