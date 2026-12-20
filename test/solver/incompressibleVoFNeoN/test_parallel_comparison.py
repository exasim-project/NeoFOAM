# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN on 2 and 4 ranks against ``interFoam -parallel`` on the same decomposition.

The cases are those of the serial comparisons: the adaptive damBreak, open and with the Courant
reductions, and both closed tanks, whose ``pRefPoint`` lies on one rank only. The kernels are
checked one by one in ``test/algorithms/vof``; here they run together over many steps.

Every decomposition puts the interface on every rank at some write time. On 2 ranks damBreak is
cut in y through the column, the tanks in z along the free surface; on 4 ranks the tanks are cut
in x, damBreak along x - y, as axis-aligned quarters would leave one without water.

The tanks keep their serial ceilings. damBreak's are 3x the largest relL2 measured: its
alpha.water is 4x the serial one on the diagonal cut, on which ``interFoam -parallel`` itself
differs from serial interFoam by 1.1e-5.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _helpers import Run
from _templates.meshes import simple_decomposition

from neofoam.tooling.casebuild import Pipeline, empty, patch

from ..incompressibleFluid.comparison_helpers import get_time_directories, read_internal_fields
from ..incompressibleVoF.parallel_helpers import rank_case
from .dam_break import (
    ADAPTIVE_DAM_BREAK,
    assert_adaptive_time_steps_match,
    assert_fields_match_per_write_time,
)
from .vof_neon_cases import (
    TANK_CEILINGS,
    TANKS,
    TILTED_G,
    solve_on_ranks,
)

# Measured: 4.4e-3 (CoNum) and 7.1e-4 (interface CoNum) at most, relative, over the 26 steps.
_COURANT_RTOL = 1.5e-2

#: x - y as the first axis of a ``simple`` decomposition
_DIAGONAL = {
    "origin": "(0 0 0)",
    "rotation": {"type": "axisAngle", "axis": "(0 0 1)", "angle": -45},
}


@dataclass(frozen=True)
class _Case:
    pipeline: Pipeline
    ceilings: dict[str, float]
    end_time: float
    #: the coeffs of the ``simple`` decomposition by the number of ranks
    decompositions: dict[int, dict[str, object]]
    #: what interFoam needs on top
    native_inputs: Pipeline = empty()


_CASES = {
    "damBreak": _Case(
        ADAPTIVE_DAM_BREAK,
        # measured 8.5e-6, 4.4e-6, 7.2e-6, 2.2e-3
        {"alpha.water": 2.6e-5, "p_rgh": 1.3e-5, "p": 2.2e-5, "U": 6.6e-3},
        0.1,
        {2: {"n": "(1 2 1)"}, 4: {"n": "(4 1 1)", "transform": _DIAGONAL}},
    ),
    **{
        f"{name}Tank": _Case(
            tank, TANK_CEILINGS[name], 0.2, {2: {"n": "(1 1 2)"}, 4: {"n": "(4 1 1)"}}, TILTED_G
        )
        for name, tank in TANKS.items()
    },
}

#: case, ranks, executor: all of them on Serial, damBreak also on CPU and GPU, and on GPU the
#: tank with non-orthogonal correctors
_RUNS = [
    ("damBreak", 2, "Serial"),
    ("damBreak", 2, "GPU"),
    ("damBreak", 4, "Serial"),
    ("damBreak", 4, "CPU"),
    ("boxTank", 2, "Serial"),
    ("boxTank", 4, "Serial"),
    ("skewedTank", 2, "Serial"),
    ("skewedTank", 2, "GPU"),
    ("skewedTank", 4, "Serial"),
]

_Solve = Callable[[str, int, str], Run]


@pytest.fixture(scope="module")
def solve(tmp_path_factory: pytest.TempPathFactory) -> _Solve:
    """``solve(case, ranks, executor)``: the reconstructed run, interFoam's for ``native``."""

    def run(name: str, ranks: int, executor: str) -> Run:
        case, native = _CASES[name], executor == "native"
        pipeline = case.native_inputs if native else patch("system/controlDict", executor=executor)
        built = (
            case.pipeline | pipeline | simple_decomposition(ranks, case.decompositions[ranks])
        ).build_at(tmp_path_factory.mktemp(f"{name}_{ranks}_{executor}") / "case")
        log = solve_on_ranks("interFoam" if native else "incompressibleVoFNeoN", built, ranks)
        return Run(built, log, "", 0, case.end_time)

    return functools.cache(run)


def _ranks_with_interface(case: Path, ranks: int, dest: Path) -> int:
    """The most ranks that hold cells with 0.01 <= alpha <= 0.99 at one write time after 0."""
    parts = [rank_case(case, rank, dest / f"rank{rank}") for rank in range(ranks)]
    holding = []
    for time in (directory.name for directory in get_time_directories(case)):
        alphas = [read_internal_fields(p, p / time, ["alpha.water"])["alpha.water"] for p in parts]
        holding.append(sum(bool(np.any((a >= 0.01) & (a <= 0.99))) for a in alphas))
    return max(holding[1:])


@pytest.mark.parametrize("name, ranks, executor", _RUNS)
def test_parallel_run_matches_interFoam_parallel(
    name: str, ranks: int, executor: str, solve: _Solve, tmp_path: Path
) -> None:
    case, label = _CASES[name], f"{name}/{ranks} ranks/{executor}"
    native, neon = solve(name, ranks, "native"), solve(name, ranks, executor)

    assert_fields_match_per_write_time(neon, native, case.ceilings, case.end_time, label)
    assert _ranks_with_interface(neon.case.path, ranks, tmp_path) == ranks, label


@pytest.mark.parametrize(
    "ranks, executor", [(ranks, executor) for name, ranks, executor in _RUNS if name == "damBreak"]
)
def test_parallel_time_steps_match_interFoam_parallel(
    ranks: int, executor: str, solve: _Solve
) -> None:
    """Equal sequence lengths also prove that the solver prints once, not once per rank."""
    native, neon = (solve("damBreak", ranks, solver) for solver in ("native", executor))

    assert_adaptive_time_steps_match(neon, native, _COURANT_RTOL, f"{ranks} ranks/{executor}")
