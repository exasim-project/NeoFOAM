# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Integration: OpenTelemetry tracing on the hotRoom incompressibleFluid[NeoN] case.

Runs the bundled ``tutorials/hotRoom`` for two time steps with the
``telemetry`` controlDict dict enabled and asserts the per-rank span file
and timing summary describe the whole run: init steps, the time loop, the
PIMPLE inner loop, and per-processor (rank) tagging. The serial single-run tests
cover both solvers; the in-process rerun and the MPI run stay incompressibleFluid
only (NeoN runs once per process, out of process).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("opentelemetry")

import sys

from _helpers import FPE_TRAP_OFF, run_solver, run_utility  # noqa: E402

from neofoam.solver.incompressibleFluid import run  # noqa: E402
from neofoam.tooling.casebuild import CaseDir  # noqa: E402

from .comparison_helpers import (  # noqa: E402
    DECOMPOSE_IN_TWO,
    NEON_PRESSURE_AMG,
    SOLVERS,
    setup_case,
    use_linear_solver,
)

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_HOTROOM = _REPO_ROOT / "tutorials" / "hotRoom"

_TELEMETRY_DICT = """
telemetry
{
    enabled     yes;
}
"""


def _prepare_case(target: Path, end_time: float = 4.0) -> Path:
    setup_case(_HOTROOM, target, end_time, write_interval=2.0, run_setfields=True)
    control_dict = target / "system" / "controlDict"
    control_dict.write_text(control_dict.read_text() + _TELEMETRY_DICT)
    return target


def _run_case(solver: str, case: Path) -> Path:
    """Run *solver* on a copy of *case* and return the solved copy.

    The trap is off, as in the hotRoom comparison test: intermediate deltas
    legitimately underflow on the first iteration.
    """
    use_linear_solver(solver, case, NEON_PRESSURE_AMG)
    return run_solver(solver, CaseDir(case), env=FPE_TRAP_OFF).case.path


def _span_records(case: Path, rank: int = 0) -> list[dict[str, Any]]:
    path = case / "telemetry" / f"rank{rank}.spans.jsonl"
    assert path.is_file(), f"missing span file {path}"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _parent_chain(record: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> list[str]:
    names = []
    parent = record["parent_id"]
    while parent is not None:
        names.append(by_id[parent]["name"])
        parent = by_id[parent]["parent_id"]
    return names


@pytest.fixture(scope="module")
def telemetry_run(tmp_path_factory: pytest.TempPathFactory, solver: str) -> Path:
    """The hotRoom run of ``solver`` with telemetry, shared by the tests that only read it."""
    return _run_case(
        solver, _prepare_case(tmp_path_factory.mktemp("hotRoom_telemetry") / "hotRoom")
    )


@pytest.mark.parametrize("solver", SOLVERS, scope="module")
def test_hotRoom_telemetry_end_to_end(telemetry_run: Path, solver: str) -> None:
    records = _span_records(telemetry_run)
    names = {r["name"] for r in records}
    by_id = {r["context"]["span_id"]: r for r in records}

    # the whole hierarchy is present: root, init phase, loop, inner loop ops
    assert "solver.run" in names
    assert "initialization" in names
    assert any(name.startswith("init.") for name in names)
    for op_name in (
        "time_loop",
        "set_time_step",
        "increment_time",
        "inner_loop",
        "momentum",
        "continuity",
        "write_output",
    ):
        assert op_name in names, f"operation span '{op_name}' missing"

    # the root span has no parent; init steps sit under initialization < solver.run
    (root,) = (r for r in records if r["name"] == "solver.run")
    assert root["parent_id"] is None
    init_step = next(r for r in records if r["name"].startswith("init."))
    assert _parent_chain(init_step, by_id) == ["initialization", "solver.run"]

    # momentum spans nest inner_loop < time_loop < solver.run, one per iteration
    momentum = [r for r in records if r["name"] == "momentum"]
    assert len(momentum) >= 2  # at least one inner iteration per time step
    assert _parent_chain(momentum[0], by_id) == [
        "inner_loop",
        "time_loop",
        "solver.run",
    ]

    # per-processor tagging: serial run is rank 0 of 1
    resource_attrs = root["resource"]["attributes"]
    assert resource_attrs["mpi.rank"] == 0
    assert resource_attrs["mpi.size"] == 1
    assert resource_attrs["mpi.par_run"] is False
    assert resource_attrs["service.name"] == solver


@pytest.mark.parametrize("solver", SOLVERS, scope="module")
def test_hotRoom_telemetry_summary_counts_match_spans(telemetry_run: Path) -> None:
    summary_path = telemetry_run / "telemetry" / "rank0.summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text())
    assert summary["mpi"]["rank"] == 0

    records = _span_records(telemetry_run)
    momentum_count = sum(1 for r in records if r["name"] == "momentum")
    stats = summary["spans"]["momentum"]
    assert stats["count"] == momentum_count
    assert stats["total_s"] > 0.0
    assert stats["mean_s"] == pytest.approx(stats["total_s"] / stats["count"])
    assert summary["spans"]["solver.run"]["count"] == 1


@pytest.mark.parametrize("solver", SOLVERS)
def test_hotRoom_without_telemetry_dict_writes_nothing(tmp_path: Path, solver: str) -> None:
    case = tmp_path / "hotRoom_no_telemetry"
    setup_case(_HOTROOM, case, 4.0, write_interval=2.0, run_setfields=True)
    solved = _run_case(solver, case)

    assert not (solved / "telemetry").exists()


def test_second_in_process_run_reconfigures_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _prepare_case(tmp_path / "hotRoom_first")
    second = _prepare_case(tmp_path / "hotRoom_second")

    # In the pytest process on purpose: the second run must reconfigure the telemetry
    # the first one set up. The trap is off for both, as in _run_case.
    monkeypatch.setenv("FOAM_SIGFPE", FPE_TRAP_OFF["FOAM_SIGFPE"])
    for case in (first, second):
        monkeypatch.chdir(case)
        run(["incompressibleFluid"], log_file=case / "solver.log")

    for case in (first, second):
        names = {r["name"] for r in _span_records(case)}
        assert "solver.run" in names
        assert "momentum" in names


# --- MPI ------------------------------------------------------------------------

# The ``-parallel`` driver lives in a real file (shared with test_post_process_parallel)
# rather than an inline string; the two-subdomain decomposeParDict is DECOMPOSE_IN_TWO.
_PARALLEL_DRIVER = Path(__file__).parent / "_parallel_driver.py"


def _mpi_available() -> bool:
    return shutil.which("mpirun") is not None and shutil.which("decomposePar") is not None


@pytest.mark.skipif(not _mpi_available(), reason="mpirun/decomposePar not available")
def test_hotRoom_telemetry_parallel_writes_one_file_per_rank(tmp_path: Path) -> None:
    case = _prepare_case(tmp_path / "hotRoom_parallel")
    DECOMPOSE_IN_TWO(CaseDir(case))

    run_utility("decomposePar", case)

    result = subprocess.run(
        ["mpirun", "-np", "2", sys.executable, str(_PARALLEL_DRIVER)],
        cwd=case,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT / "src")},
    )
    assert result.returncode == 0, (
        f"parallel run failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    for rank in (0, 1):
        records = _span_records(case, rank=rank)
        (root,) = (r for r in records if r["name"] == "solver.run")
        resource_attrs = root["resource"]["attributes"]
        assert resource_attrs["mpi.rank"] == rank
        assert resource_attrs["mpi.size"] == 2
        assert resource_attrs["mpi.par_run"] is True
        assert any(r["name"] == "momentum" for r in records)
