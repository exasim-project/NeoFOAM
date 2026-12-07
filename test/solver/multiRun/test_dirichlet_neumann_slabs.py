# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The slabs of ``COUPLED_SLABS``, coupled Dirichlet-Neumann, reach the same profile.

Serial with Aitken around each ``solve_T``; tolerance as in ``test_coupled_slabs``
(``SLAB_TOL``: 1e-8 K of ~400 K, in units of the expected peak).
"""

import numpy as np
import pytest
from _compare import assert_close
from framework.coupling.regions import Outcomes, couple

from neofoam.framework.context import Context
from neofoam.framework.execution_observer import observe
from neofoam.solver.multiRun import run
from neofoam.tooling.casebuild import patch
from solver.multiRun.cases import COUPLED_SLABS, COUPLED_SLABS_PROFILE, loop
from solver.multiRun.slab_solver import CoupledHeatFlux, CoupledTemperature

SLAB_TOL = 2.5e-11
# left sends its wall temperature, right its wall heat flux; the loop wraps each region's
# solve_T, so the time step stays outside it
DIRICHLET_NEUMANN = (
    loop(
        "coupled_slabs",
        scheme="serial",
        convergence=[
            {"type": "relative", "data": "T", "limit": 1.0e-12},
            {"type": "relative", "data": "q", "limit": 1.0e-12},
        ],
        wraps={"left": {"operations": ["solve_T"]}, "right": {"operations": ["solve_T"]}},
    )
    # Neumann: the heat flux the right slab takes in leaves this one
    | patch("0/left/T.yaml", {"right.type": "coupledHeatFlux"})
    # Dirichlet: the wall temperature the left slab sends
    | patch("0/right/T.yaml", {"left.type": "coupledTemperature"})
)


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Context], Outcomes]:
    run_dir = (COUPLED_SLABS | DIRICHLET_NEUMANN).build_at(
        tmp_path_factory.mktemp("slabs") / "case"
    )
    outcomes = Outcomes()
    with pytest.MonkeyPatch.context() as monkeypatch, observe(outcomes):
        monkeypatch.chdir(run_dir.path)
        return run(), outcomes


@pytest.fixture(scope="module")
def regions(case: tuple[dict[str, Context], Outcomes]) -> dict[str, Context]:
    return case[0]


@pytest.mark.parametrize("region", ["left", "right"])
def test_dirichlet_neumann_slabs_reach_the_steady_profile(
    regions: dict[str, Context], region: str
) -> None:
    assert_close(
        regions[region].fields["T"],
        np.array(COUPLED_SLABS_PROFILE[region]),
        SLAB_TOL,
        f"dirichlet_neumann_slabs region {region}",
    )


def test_dirichlet_neumann_slabs_couple_a_heat_flux_with_a_temperature_port(
    regions: dict[str, Context],
) -> None:
    assert isinstance(regions["left"].models["patches"][1], CoupledHeatFlux)
    assert isinstance(regions["right"].models["patches"][0], CoupledTemperature)


def test_dirichlet_neumann_slabs_converge_in_a_few_aitken_iterations(
    case: tuple[dict[str, Context], Outcomes],
) -> None:
    regions, outcomes = case
    leader = couple(regions["right"]).controller
    assert leader is not None

    assert [(o.iterations, o.converged) for o in outcomes.of(leader.label)] == [
        (5, True),
        (5, True),
    ]
