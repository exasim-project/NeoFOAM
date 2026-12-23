# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""heatConductionNeoN evaluates a region's ``system/<region>/postProcess.yaml`` tables.

``BLOCKS`` writes a table file into each region of the coupledBlocks tutorial
(``multiRun``, two steps of 1e6 s, each the steady profile of ``test_coupled_blocks``):
the maximum of ``T`` in each region, and in ``left`` also the maximum inside a box, the
half next to the interface (x >= 0.5: the cells at x = 0.625 and 0.875). A named region
writes its CSVs to ``postProcessing/<region>/``. ``BAR_TABLES`` writes one into ``BAR``
(default region, 50 steps of the decaying sine mode of ``test_bar_decay``), which writes
to ``postProcessing/`` itself. Each row is the maximum of the cell values at that step,
so the last row's values are the end cell values of those tests, to their tolerances
(``T_TOL``, 2.5e-9 of the peak, for the coupled blocks' coupling convergence,
``SOLVER_TOL``, 2.5e-11 of the peak, for the bar's linear solves). The times are written
to round-off: ``TIME_TOL`` = 5e-13 of the last, 2e6 s (the former relative 1e-12 of the
first). Each run is a process of its own (``_helpers.run``).
"""

import csv
from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import BAR, COUPLED_BLOCKS

from neofoam.tooling.casebuild import write
from solver.heatConductionNeoN._runs import build_meshed, run_multi_run, solve
from solver.heatConductionNeoN.test_bar_decay import SOLVER_TOL
from solver.heatConductionNeoN.test_coupled_blocks import T_TOL

# the hottest cell of the region
T_MAX = {
    "name": "T_max",
    "source": {"type": "internal", "field": "T"},
    "pipeline": [{"type": "max", "name": "T_max"}],
}
# the hottest cell of left's half next to the interface
T_MAX_INTERFACE_HALF = {
    "name": "T_max_interface_half",
    "source": {"type": "internal", "field": "T"},
    "pipeline": [
        {"type": "box", "min": [0.5, 0, 0], "max": [1, 1, 0.1]},
        {"type": "max", "name": "T_max_interface_half"},
    ],
}
BLOCKS = (
    COUPLED_BLOCKS
    | write("system/left/postProcess.yaml", {"tables": [T_MAX, T_MAX_INTERFACE_HALF]})
    | write("system/right/postProcess.yaml", {"tables": [T_MAX]})
)
BAR_TABLES = BAR | write("system/postProcess.yaml", {"tables": [T_MAX]})

# per table: the maximum of the steady profile (test_coupled_blocks.STEADY_T) in it
BLOCKS_T_MAX = {
    ("left", "T_max"): 390.625,
    ("left", "T_max_interface_half"): 353.125,
    ("right", "T_max"): 322.916666666667,
}
BLOCKS_TIMES = np.array([1.0e6, 2.0e6])
#: A fraction of the last time (see the module docstring).
TIME_TOL = 5e-13
# the hottest cell of the bar at 0.05 s (test_bar_decay.DISCRETE_T[0])
BAR_T_MAX = 399.75695177
BAR_STEPS = 50


def _table(directory: Path, name: str) -> tuple[list[str], list[list[float]]]:
    """``<directory>/<name>.csv`` as its header and its rows of numbers."""
    with (directory / f"{name}.csv").open(newline="") as handle:
        header, *rows = csv.reader(handle)
    return header, [[float(value) for value in row] for row in rows]


@pytest.fixture(scope="module")
def blocks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case = build_meshed(BLOCKS, tmp_path_factory.mktemp("tables") / "case", "left", "right")
    run(case, run_multi_run)
    return case.path


@pytest.fixture(scope="module")
def bar(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case = build_meshed(BAR_TABLES, tmp_path_factory.mktemp("tables") / "bar")
    run(case, solve)
    return case.path


@pytest.mark.parametrize(("region", "name"), list(BLOCKS_T_MAX))
def test_region_table_is_written_to_its_region_directory(
    blocks: Path, region: str, name: str
) -> None:
    header, rows = _table(blocks / "postProcessing" / region, name)

    assert header == ["time", name]
    assert_close(np.array([row[0] for row in rows]), BLOCKS_TIMES, TIME_TOL, f"{region} {name}")


@pytest.mark.parametrize(("region", "name"), list(BLOCKS_T_MAX))
def test_region_table_holds_the_maximum_of_the_steady_profile(
    blocks: Path, region: str, name: str
) -> None:
    _, rows = _table(blocks / "postProcessing" / region, name)

    assert_close(
        np.array(rows[-1][1]),
        np.array(BLOCKS_T_MAX[region, name]),
        T_TOL,
        f"coupledBlocks/{region} {name}",
    )


def test_default_region_table_is_written_to_post_processing(bar: Path) -> None:
    header, rows = _table(bar / "postProcessing", "T_max")

    assert header == ["time", "T_max"]
    assert len(rows) == BAR_STEPS


def test_default_region_table_holds_the_hottest_cell(bar: Path) -> None:
    _, rows = _table(bar / "postProcessing", "T_max")

    assert_close(np.array(rows[-1][1]), np.array(BAR_T_MAX), SOLVER_TOL, "bar")
