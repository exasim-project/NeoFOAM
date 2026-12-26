# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Two steady regions couple in every pass of the outer loop, without a time or a time step.

``STEADY_PAIR`` is ``AFFINE_PAIR`` in the ``steady`` solver: the outer loop's first pass
takes the 21 iterations of ``test_affine_pair``, the others start converged. The limit
1e-6 is relative: the fixed point (2, 1) holds to 1e-5 at b's 1, ``FIXED_POINT`` of the
peak 2.
"""

import numpy as np
import pytest
from _compare import assert_close
from framework.coupling.regions import Outcomes, couple

from neofoam.framework.context import Context
from neofoam.framework.execution_observer import observe
from neofoam.solver.multiRun import run
from solver.multiRun.cases import STEADY_PAIR

FIXED_POINT = 5e-6


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Context], Outcomes]:
    run_dir = STEADY_PAIR.build_at(tmp_path_factory.mktemp("steady") / "case").path
    outcomes = Outcomes()
    with pytest.MonkeyPatch.context() as monkeypatch, observe(outcomes):
        monkeypatch.chdir(run_dir)
        return run(), outcomes


@pytest.fixture(scope="module")
def regions(case: tuple[dict[str, Context], Outcomes]) -> dict[str, Context]:
    return case[0]


def _solves(regions: dict[str, Context], region: str) -> list[int]:
    """The solves of ``region`` in each pass of the outer loop."""
    outer = [index for index, _x in regions[region].models["history"]]
    return [outer.count(index) for index in sorted(set(outer))]


def test_steady_pair_reaches_the_fixed_point(regions: dict[str, Context]) -> None:
    final = [regions[region].fields["x"][0] for region in ("a", "b")]

    assert_close(np.array(final), np.array([2.0, 1.0]), FIXED_POINT, "steady_pair")


@pytest.mark.parametrize("region", ["a", "b"])
def test_steady_pair_regions_run_without_a_time(regions: dict[str, Context], region: str) -> None:
    assert regions[region].time is None
    assert "solution_loop" not in regions[region].models


@pytest.mark.parametrize("region", ["a", "b"])
def test_steady_pair_couples_in_every_pass_of_the_outer_loop(
    regions: dict[str, Context], region: str
) -> None:
    assert _solves(regions, region) == [21, 2, 2]


def test_steady_pair_leader_records_an_outcome_per_pass_of_the_outer_loop(
    case: tuple[dict[str, Context], Outcomes],
) -> None:
    regions, outcomes = case
    leader = couple(regions["b"]).controller
    assert leader is not None

    assert [(o.iterations, o.converged) for o in outcomes.of(leader.label)] == [
        (21, True),
        (2, True),
        (2, True),
    ]
