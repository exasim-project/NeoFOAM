# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Three solid blocks in a row, two Robin interfaces: one IQN-ILS over both against the rest.

``THREE_BLOCKS`` over the coupledBlocks tutorial: its left block, its right block's
``blockMeshDict`` in 5 x 3 cells as the middle block (its ``interface`` faces left, its
``outer`` right) and shifted by 1 in 6 x 3 cells as the right block. Left (k 1), middle
(k 3) and right (k 0.5) at x = 0..1, 1..2, 2..3, 3 rows of cells each, 400 K at x = 0 and
300 K at x = 3, both interfaces ``coupledMixed`` on both sides, serial over ``solve_T``,
two steady steps (1e6 s).
The steady profile is linear in each block: the resistances 1 + 1/3 + 2 carry
``q = 100 / (10/3) = 30 W/m^2``, the interfaces sit at 370 K and 360 K. Four runs,
each ``_runs.solve_coupled`` under ``_helpers.run``:

* ``none``: no acceleration;
* ``aitken``: Aitken per exchange;
* ``iqnPerExchange``: an IQN-ILS per exchange;
* ``iqnJoint``: one IQN-ILS over both exchanges.

The middle block sits between both interfaces, so each interface's temperature
moves with the other's: only the joint IQN-ILS sees that, and it converges in the
fewest iterations. IQN-ILS accelerates ``T`` only (``data: [T]``): a solid's
``kDelta`` does not change between iterations. Every run reaches the same profile:
``T_TOL`` 1e-6 K of the peak (400 K) as in ``test_mixed_blocks`` (FV is exact on a linear
profile, the loop converges to a relative 1e-10), the heat flux to ``kDelta`` times that
(``kDelta`` at most ``2 k / dx = 30 W/m^2/K``), 1e-4 W/m^2 of the peak 30 W/m^2:
``FLUX_TOL``. The iteration counts are
this case's, measured, the final iteration included.
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.fluid import LAPLACIAN_SCHEMES
from _templates.heat import COUPLED_BLOCKS, coupled, thermal_properties
from _templates.regions import CONDUCTION_SOLUTION

from neofoam.fields.bc import EmptyBC, ZeroGradientBC
from neofoam.tooling.casebuild import Dim, copy, field, patch, write
from solver.heatConductionNeoN._runs import Coupled, build_meshed, solve_coupled

# the runs share one module fixture, and two of them name iqn-ils
pytest.importorskip(
    "neofoam.precice_algorithms", reason="NeoFOAM built without NEOFOAM_WITH_PRECICE_ALGORITHMS"
)

#: the coupledBlocks tutorial's right block, x = 1..2: the middle block's mesh
RIGHT_BLOCK = (
    Path(__file__).parents[3]
    / "tutorials"
    / "heatConductionNeoN"
    / "coupledBlocks"
    / "system"
    / "right"
    / "blockMeshDict"
)
EXCHANGES = ["left-middle", "middle-right"]
# serial around each region's solve_T; no acceleration
COUPLING = {
    "name": "coupling",
    "scheme": "serial",
    "maxIterations": 200,
    "exchanges": EXCHANGES,
    "convergence": [{"type": "relative", "data": "T", "limit": 1.0e-10}],
    "wraps": {region: {"operations": ["solve_T"]} for region in ("left", "middle", "right")},
}
THREE_BLOCKS = (
    COUPLED_BLOCKS
    | copy(RIGHT_BLOCK, "system/middle/blockMeshDict")
    | patch(
        "system/middle/blockMeshDict",
        blocks="(hex (0 1 2 3 4 5 6 7) (5 3 1) simpleGrading (1 1 1))",
    )
    | patch(
        "system/right/blockMeshDict",
        vertices="((2 0 0) (3 0 0) (3 1 0) (2 1 0) (2 0 0.1) (3 0 0.1) (3 1 0.1) (2 1 0.1))",
        blocks="(hex (0 1 2 3 4 5 6 7) (6 3 1) simpleGrading (1 1 1))",
    )
    | write("system/middle/fvSchemes", LAPLACIAN_SCHEMES)
    | write("system/middle/fvSolution", CONDUCTION_SOLUTION)
    | write("constant/middle/thermalProperties", thermal_properties(k=3))
    | patch("constant/right/thermalProperties", k=0.5)
    | field("left/T", bc={"interface": coupled("coupledMixed", 350.0)})
    | field(
        "middle/T",
        dimensions=Dim.TEMPERATURE,
        internal=350.0,
        bc={
            "interface": coupled("coupledMixed", 350.0),
            "outer": coupled("coupledMixed", 350.0),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field("right/T", bc={"interface": coupled("coupledMixed", 350.0)})
    | patch(
        "system/controlDict.yaml",
        participants=dict.fromkeys(("left", "middle", "right"), "heatConductionNeoN"),
    )
    | write(
        "system/coupling.yaml",
        {
            "exchanges": [
                {
                    "name": "left-middle",
                    "ports": {"left": "interface", "middle": "interface"},
                    "mapping": "nearest-neighbor",
                },
                {
                    "name": "middle-right",
                    "ports": {"middle": "outer", "right": "interface"},
                    "mapping": "nearest-neighbor",
                },
            ],
            "couplings": [COUPLING],
        },
    )
)
AITKEN = {"type": "aitken", "relaxation": 0.5}
# accelerates the temperatures; kDelta, constant in a solid, follows as secondary data
IQN_ILS = {"type": "iqn-ils", "initial-relaxation": 1.0, "data": ["T"]}
RUNS = {
    "none": COUPLING,
    "aitken": COUPLING
    | {"exchanges": [{"name": name, "acceleration": AITKEN} for name in EXCHANGES]},
    "iqnPerExchange": COUPLING
    | {"exchanges": [{"name": name, "acceleration": IQN_ILS} for name in EXCHANGES]},
    "iqnJoint": COUPLING | {"acceleration": IQN_ILS},
}
# per cell in blockMesh order (x fastest): 400 - 30 x, 370 - 10 (x - 1), 360 - 60 (x - 2)
STEADY_T = {
    "left": [396.25, 388.75, 381.25, 373.75] * 3,
    "middle": [369.0, 367.0, 365.0, 363.0, 361.0] * 3,
    "right": [355.0, 345.0, 335.0, 325.0, 315.0, 305.0] * 3,
}
# into each region through each interface patch, per face area
HEAT_FLUX = {
    ("left", "interface"): -30.0,
    ("middle", "interface"): 30.0,
    ("middle", "outer"): -30.0,
    ("right", "interface"): 30.0,
}
T_TOL = 1e-6 / 400
FLUX_TOL = 1e-4 / 30


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Coupled]:
    root = tmp_path_factory.mktemp("threeBlocks")
    cases = {
        name: build_meshed(
            THREE_BLOCKS | patch("system/coupling.yaml", couplings=[coupling]),
            root / name,
            *STEADY_T,
        )
        for name, coupling in RUNS.items()
    }
    return {name: run(case, solve_coupled) for name, case in cases.items()}


@pytest.mark.parametrize("region", list(STEADY_T))
@pytest.mark.parametrize("run_name", list(RUNS))
def test_three_blocks_reach_the_steady_profile(
    runs: dict[str, Coupled], run_name: str, region: str
) -> None:
    T = runs[run_name].regions[region].T

    assert_close(T, np.array(STEADY_T[region]), T_TOL, f"{run_name}/{region} T")


@pytest.mark.parametrize(("region", "patch_name"), list(HEAT_FLUX))
@pytest.mark.parametrize("run_name", list(RUNS))
def test_three_blocks_conserve_the_heat_flux(
    runs: dict[str, Coupled], run_name: str, region: str, patch_name: str
) -> None:
    interface = runs[run_name].regions[region].patches[patch_name]

    assert_close(
        interface.heat_flux,
        np.full(3, HEAT_FLUX[(region, patch_name)]),
        FLUX_TOL,
        f"{run_name}/{region}.{patch_name} heat flux",
    )


@pytest.mark.parametrize(
    ("run_name", "iterations"),
    [
        ("none", [131, 36]),
        ("aitken", [122, 39]),
        ("iqnPerExchange", [126, 38]),
        ("iqnJoint", [6, 4]),
    ],
)
def test_three_blocks_converge_in_iterations(
    runs: dict[str, Coupled], run_name: str, iterations: list[int]
) -> None:
    # right steps last and leads
    assert runs[run_name].iterations == {"right": iterations}
