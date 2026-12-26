# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Region threads' output: each region's C++ and Python lines into its own log.

Two region threads, ``left`` and ``right``, each run in :func:`region_output` under
:func:`threaded_output`, as multiRun runs its regions. Both write while both are inside
their logs (a barrier), an OpenFOAM ``Info`` line (C++, through ``std::cout`` and the
bindings' ``RegionLog``) and a Python ``print``; a log must hold its region's lines and
none of the other's. A log on ``/dev/full`` takes no byte: the region's output is lost and
reported, while the process's own ``Info`` still prints (a failed write used to put
``std::cout`` in a bad state, and OpenFOAM exits on its next line). Each region's argList
joins the process's one JobInfo without the "already exists in dictionary JobInfo"
warning per entry a second plain argList gives. Each scenario runs in a process of its own
(``_helpers.run``, its output in ``log.<scenario>``): ``std::cout``'s buffer and the
JobInfo are the process's.
"""

import threading
import warnings
from collections.abc import Callable
from pathlib import Path

import pybFoam as pyf
import pytest
from _helpers import run

from neofoam.foam.initialization import arg_list
from neofoam.solver.multiRun._output import region_output, threaded_output
from neofoam.tooling.casebuild import CaseDir, empty

REGIONS = ("left", "right")
LINES = {"left": "Info of left\nprint of left\n", "right": "Info of right\nprint of right\n"}


def _on_threads(task: Callable[[str], None]) -> None:
    """``task(region)`` on a thread per region, each region in its own output."""
    with threaded_output():
        threads = [threading.Thread(target=task, args=(region,)) for region in REGIONS]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()


def logs() -> dict[str, str]:
    """Each region writes an OpenFOAM ``Info`` and a Python line, both regions at once."""
    both_inside = threading.Barrier(len(REGIONS))

    def write(region: str) -> None:
        with region_output(Path(f"log.{region}")):
            both_inside.wait()
            pyf.Info(f"Info of {region}")
            print(f"print of {region}", flush=True)
            both_inside.wait()

    _on_threads(write)
    return {region: Path(f"log.{region}").read_text() for region in REGIONS}


def full_log() -> list[str]:
    """A region writes into a log that takes nothing (``/dev/full``); then the process writes."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with region_output(Path("/dev/full")):
            pyf.Info("Info into the full log")
    pyf.Info("Info after the full log")
    return [str(warning.message) for warning in caught]


def job_info() -> int:
    """Each region builds its argList, as each region's solver does; how many it built."""
    arg_lists: list[object] = []
    _on_threads(lambda region: arg_lists.append(arg_list([region])))
    return len(arg_lists)


@pytest.fixture
def case(tmp_path: Path) -> CaseDir:
    return empty().build_at(tmp_path / "case")


@pytest.mark.parametrize("region", ["left", "right"])
def test_region_output_keeps_each_region_s_lines_in_its_log(case: CaseDir, region: str) -> None:
    region_logs = run(case, logs)

    assert region_logs[region] == LINES[region]


def test_region_output_reports_a_log_that_lost_output(case: CaseDir) -> None:
    caught = run(case, full_log)

    assert caught == ["the region log /dev/full lost output: a write into it failed"]


def test_region_output_leaves_the_process_s_output_working_after_a_failed_write(
    case: CaseDir,
) -> None:
    run(case, full_log)

    assert "Info after the full log" in (case.path / "log.full_log").read_text()


def test_region_arg_lists_keep_the_process_s_job_info(case: CaseDir) -> None:
    arg_lists = run(case, job_info)

    assert arg_lists == 2
    assert "already exists in dictionary JobInfo" not in (case.path / "log.job_info").read_text()
