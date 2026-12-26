# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's coupling of a case and its comm channel timeout.

``CHAIN_LOOPS`` couples the chain a - b - c in two loops, outer to inner; ``PAIR`` is two
coupled probes.
"""

import importlib
from pathlib import Path
from typing import Any

import pytest
from _templates.regions import participants

from neofoam.framework.coupling import (
    AitkenRelaxation,
    InProcessCommChannel,
    RelativeConvergence,
)
from neofoam.framework.coupling import config as config_module
from neofoam.framework.coupling import exchanges as exchanges_module
from neofoam.framework.types import Placement
from neofoam.solver.multiRun._launch import SIZE_VARIABLES, MpiSetupError
from neofoam.tooling.casebuild import patch
from solver.multiRun.cases import CHAIN_LOOPS, PAIR

MULTI_RUN = importlib.import_module("neofoam.solver.multiRun.multiRun")
REGIONS = ["a", "b", "c"]


@pytest.fixture
def chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``CHAIN_LOOPS``, the working directory."""
    case = CHAIN_LOOPS.build_at(tmp_path / "case").path
    monkeypatch.chdir(case)
    return case


def test_couplings_gives_each_region_the_loops_of_its_exchanges(chain: Path) -> None:
    couplings = MULTI_RUN.couplings(REGIONS, InProcessCommChannel())

    assert [loop.name for loop in couplings["b"].loops] == ["outer", "inner"]
    assert [loop.name for loop in couplings["a"].loops] == ["inner"]
    assert [loop.name for loop in couplings["c"].loops] == ["outer"]


def test_couplings_builds_a_loop_per_entry(chain: Path) -> None:
    couplings = MULTI_RUN.couplings(REGIONS, InProcessCommChannel())

    outer, inner = couplings["b"].loops
    assert (outer.exchanges, outer.max_iterations, outer.scheme) == (("b-c",), 7, "parallel")
    assert (inner.exchanges, inner.max_iterations) == (("a-b",), 100)


def test_couplings_builds_the_acceleration_of_a_loop_s_exchange(chain: Path) -> None:
    couplings = MULTI_RUN.couplings(REGIONS, InProcessCommChannel())

    outer, inner = couplings["b"].loops
    assert isinstance(outer.acceleration["b-c"], AitkenRelaxation)
    assert inner.acceleration == {}


def test_couplings_builds_the_convergence_of_a_loop(chain: Path) -> None:
    couplings = MULTI_RUN.couplings(REGIONS, InProcessCommChannel())

    outer, _inner = couplings["b"].loops
    assert [(type(c), c.data, c.limit) for c in outer.convergence] == [
        (RelativeConvergence, "x", 1e-6),
        (RelativeConvergence, "y", 1e-3),
    ]


def test_couplings_places_a_loop_where_its_wraps_say(chain: Path) -> None:
    couplings = MULTI_RUN.couplings(REGIONS, InProcessCommChannel())

    outer, inner = couplings["b"].loops
    assert inner.placement == {"b": Placement(("solve_x",))}
    assert inner.placement_of("a") == Placement()
    assert outer.placement_of("b") == Placement()


def test_couplings_of_a_region_the_case_does_not_run_raises(chain: Path) -> None:
    with pytest.raises(ValueError, match=r"couple the regions \['c'\], which are not in"):
        MULTI_RUN.couplings(["a", "b"], InProcessCommChannel())


def test_couplings_check_the_case_s_coupling_once(
    chain: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks: list[list[str]] = []
    check = exchanges_module.check_exchanges

    def counted(regions: list[str], *args: Any) -> None:
        checks.append(list(regions))
        check(regions, *args)

    monkeypatch.setattr(exchanges_module, "check_exchanges", counted)
    monkeypatch.setattr(config_module, "check_exchanges", counted)

    MULTI_RUN.couplings(REGIONS, InProcessCommChannel())

    # once, as the file loads; its regions only are checked against the case's
    assert checks == [["a", "b", "c"]]


# in one process a deadlock is found exactly: without the entry no timeout
@pytest.mark.parametrize(("seconds", "timeout"), [(3, 3.0), (None, None)], ids=["set", "unset"])
def test_run_hands_the_comm_channel_timeout_to_the_comm_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: Any, timeout: Any
) -> None:
    timeouts: list[Any] = []

    class _Stop(Exception):
        pass

    def comm_channel(timeout: Any) -> None:
        timeouts.append(timeout)
        raise _Stop

    case = (
        PAIR
        if seconds is None
        else PAIR | patch("system/coupling.yaml", commChannelTimeout=seconds)
    )
    monkeypatch.chdir(case.build_at(tmp_path / "case").path)
    monkeypatch.setattr(MULTI_RUN, "InProcessCommChannel", comm_channel)

    with pytest.raises(_Stop):
        MULTI_RUN.run()

    assert timeouts == [timeout]


def _launched_on(monkeypatch: pytest.MonkeyPatch, size: str) -> None:
    """The run's launcher is Open MPI's mpirun on ``size`` processes."""
    for variable in SIZE_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", size)


@pytest.mark.parametrize(("size", "path"), [("1", "threads"), ("2", "mpi")])
def test_run_takes_the_mpi_path_under_mpirun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: str, path: str
) -> None:
    taken: list[str] = []
    # every region on one process: on threads too
    case = participants({"left": {"solver": "a"}}).build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)
    monkeypatch.setattr(MULTI_RUN, "run_mpi", lambda config: taken.append("mpi") or {})
    monkeypatch.setattr(MULTI_RUN, "run_threads", lambda config: taken.append("threads") or {})
    _launched_on(monkeypatch, size)

    MULTI_RUN.run()

    assert taken == [path]


def test_run_refuses_a_region_on_several_processes_without_a_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # an unknown launcher would start every process as the whole run, on threads
    case = participants({"left": "a", "right": {"solver": "b", "processes": 3}})
    monkeypatch.chdir(case.build_at(tmp_path / "case").path)
    monkeypatch.setattr(MULTI_RUN, "run_threads", lambda config: {})
    _launched_on(monkeypatch, "1")

    with pytest.raises(MpiSetupError, match=r"the regions \['right'\] run on more than one"):
        MULTI_RUN.run()
