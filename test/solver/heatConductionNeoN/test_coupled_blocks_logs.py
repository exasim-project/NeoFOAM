# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's logs of the coupledBlocks tutorial: a log per region, multiRun's own, CSV and JSON.

multiRun as ``python -m neofoam.solver.multiRun`` runs it, in a process of its own
(``_helpers.run``: Kokkos and ``Foam::Time`` are per process), its stdout and stderr in
``log.run_multi_run`` (a tutorial's ``log.multiRun``). Both regions run on
threads of one process and write through the same std::cout, so each line of a
region log must be its region's: ``left`` and ``right`` print the same lines, but
their linear solves take different iterations (Serial, deterministic), so a region
log holds exactly its region's sequence of them. The coupling converges in 5
iterations each time step (``test_coupled_blocks``), each a solve of ``T`` per region; the
steady profiles give the field ranges, to ``T_TOL`` as there (2.5e-9 of the peak).
"""

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import COUPLED_BLOCKS

from solver.heatConductionNeoN._runs import build_meshed, run_multi_run
from solver.heatConductionNeoN.test_coupled_blocks import T_TOL

REGIONS = ("left", "right")
# multiRun's own log: the stdout and stderr of the process
MULTI_RUN_LOG = "log.run_multi_run"
# a coupling line of the log, its relative changes as "<name> <value>" pairs
COUPLING_LINE = re.compile(
    r"coupling (\S+): time (\S*), iteration (\d+), relative change (.*), converged (yes|no)"
)
# per region: the iterations of each linear solve of T, in order
SOLVE_ITERATIONS = {
    "left": [9, 9, 9, 0, 0, 6, 5, 5, 0, 0],
    "right": [14, 14, 14, 0, 0, 7, 7, 7, 0, 0],
}
# per region: T min and max of the steady profile (test_coupled_blocks.STEADY_T)
T_RANGE = {
    "left": np.array([334.375, 390.625]),
    "right": np.array([302.083333333333, 322.916666666667]),
}


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case = build_meshed(COUPLED_BLOCKS, tmp_path_factory.mktemp("logs") / "case", "left", "right")
    run(case, run_multi_run)
    return case.path


def _lines(case: Path, name: str) -> list[str]:
    return (case / name).read_text().splitlines()


def _coupling_rows(case: Path) -> list[dict[str, str]]:
    """The coupling lines of multiRun's log, as the columns of coupling.csv."""
    rows = []
    for line in _lines(case, MULTI_RUN_LOG):
        match = COUPLING_LINE.fullmatch(line)
        if match:
            coupling, time, iteration, changes, converged = match.groups()
            pairs = dict(change.split(" ") for change in changes.split(", "))
            rows.append(
                {
                    "coupling": coupling,
                    "time": time,
                    "iteration": iteration,
                    **pairs,
                    "converged": converged,
                }
            )
    return rows


@pytest.mark.parametrize("region", REGIONS)
def test_coupled_blocks_region_log_holds_its_region_s_solves(case: Path, region: str) -> None:
    text = (case / f"log.{region}").read_text()

    # its own banner and every solve of its own, none of the other region's
    assert text.count("Build  : ") == 1
    assert [int(n) for n in re.findall(r"Solving for T, .*No Iterations (\d+)", text)] == (
        SOLVE_ITERATIONS[region]
    )


def test_coupled_blocks_multirun_log_holds_no_solver_output(case: Path) -> None:
    text = (case / MULTI_RUN_LOG).read_text()

    assert "Solving for" not in text
    assert "Build  : " not in text
    assert "Time = " not in text


def test_coupled_blocks_multirun_log_has_a_line_per_coupling_iteration(case: Path) -> None:
    rows = _coupling_rows(case)

    # 5 iterations in each time step; each step ends converged
    assert [(row["time"], row["iteration"]) for row in rows] == [
        *(("1000000", str(n)) for n in range(1, 6)),
        *(("2000000", str(n)) for n in range(1, 6)),
    ]
    assert [row["converged"] for row in rows if row["iteration"] == "5"] == [
        "yes",
        "yes",
    ]


def test_coupled_blocks_coupling_csv_holds_the_logged_rows(case: Path) -> None:
    with (case / "postProcessing" / "multiRun" / "coupling.csv").open(newline="") as file:
        written = list(csv.DictReader(file))

    assert written == _coupling_rows(case)


def test_coupled_blocks_multirun_log_has_the_summary_after_the_coupling(case: Path) -> None:
    lines = _lines(case, MULTI_RUN_LOG)
    start = next(n for n, line in enumerate(lines) if line.startswith("multiRun summary: "))

    assert lines[start].startswith("multiRun summary: 2 regions in ")
    assert not any(COUPLING_LINE.fullmatch(line) for line in lines[start:])
    # region, wall time, solves, linear iterations, coupling iterations min / mean / max
    rows = [line.split() for line in lines[start + 2 : start + 4]]
    assert [row[:1] + row[2:9] for row in rows] == [
        ["left", "10", "43", "5", "/", "5.0", "/", "5"],
        ["right", "10", "63", "5", "/", "5.0", "/", "5"],
    ]


@pytest.mark.parametrize("region", REGIONS)
def test_coupled_blocks_summary_json_reports_the_region(case: Path, region: str) -> None:
    summary: dict[str, Any] = json.loads(
        (case / "postProcessing" / "multiRun" / "summary.json").read_text()
    )
    report = summary["regions"][region]

    assert sorted(report) == [
        "coupling_iterations",
        "fields",
        "linear_iterations",
        "solver",
        "solves",
        "wall_time_s",
    ]
    assert report["solver"] == "heatConductionNeoN"
    assert report["solves"] == 10
    assert report["linear_iterations"] == sum(SOLVE_ITERATIONS[region])
    assert report["coupling_iterations"] == {"steps": 2, "min": 5, "mean": 5.0, "max": 5}
    assert_close(
        np.array([report["fields"]["T"]["min"], report["fields"]["T"]["max"]]),
        T_RANGE[region],
        T_TOL,
        f"coupledBlocks/{region} T range",
    )


@pytest.mark.parametrize("log", [MULTI_RUN_LOG, "log.left", "log.right"])
def test_coupled_blocks_logs_have_no_job_info_warning(case: Path, log: str) -> None:
    assert "JobInfo" not in (case / log).read_text()
