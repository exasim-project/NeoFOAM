# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for ``_helpers``: the runners ``run``, ``call``, ``run_solver``, ``run_python``,
``run_utility``, ``run_worker``, and ``prepare_case``.

The solver runs use the incompressibleFluid ``preprocess_case`` cavity, written at
every one of its two time steps, so a run takes about a second. (``incompressibleFluid``
also runs the case's ``preprocess.yaml``, so its mesh differs from ``pimpleFoam``'s.) Both kinds
of solver are covered: an OpenFOAM executable (``pimpleFoam``) and a NeoFOAM solver
package (``incompressibleFluid``), whose ``run`` the helper calls. The runners set
``FOAM_SIGFPE`` themselves, so a test checks it against a pytest environment that holds
the opposite value.
"""

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import _helpers
import numpy as np
import pybFoam as pyf
import pytest
from _helpers import FPE_TRAP_OFF, call, run, run_python, run_solver, run_utility, run_worker
from _templates import LAMINAR_BOX
from _worker import RESULT

from neofoam.framework.context import Context
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, copy, empty, patch, write

#: The incompressibleFluid ``preprocess_case``: the template plus its snappyHexMeshDict and
#: preprocess.yaml.
CAVITY = LAMINAR_BOX | copy(
    Path(__file__).parent / "solver" / "incompressibleFluid" / "preprocess_case", "."
)
ECHO_WORKER = Path(__file__).parent / "_echo_worker.py"
MUTE_WORKER = Path(__file__).parent / "_worker.py"  # defines emit, never calls it

END_TIME = 0.0002


def _copy_initial_fields_to_time_one(case: CaseDir) -> None:
    """Give the case a ``1/`` that holds its ``0/`` fields."""
    shutil.copytree(case.path / "0", case.path / "1")


@pytest.fixture
def pipeline() -> Pipeline:
    return CAVITY | block_mesh() | patch("system/controlDict", writeInterval=1)


@pytest.mark.parametrize("solver", ["pimpleFoam", "incompressibleFluid"])
def test_run_solver_reads_fields_at_the_last_time_step(case: CaseDir, solver: str) -> None:
    run = run_solver(solver, case)

    assert run.time == END_TIME
    assert run.U.shape == (len(run.p), 3)
    assert run.U.any()  # the lid has driven the flow


def test_run_solver_reads_an_earlier_time_with_at(case: CaseDir) -> None:
    run = run_solver("pimpleFoam", case)

    assert not run.at(0).U.any()  # the cavity starts at rest


def test_run_solver_at_matches_a_time_to_rounding(case: CaseDir) -> None:
    run = run_solver("pimpleFoam", case)

    assert run.at(0.00003 + 0.00007).time == 0.0001  # the sum is 9.999999999999999e-05


def test_run_solver_time_ignores_a_later_time_the_case_held(tmp_path: Path) -> None:
    pipeline = (
        CAVITY
        | block_mesh()
        | patch("system/controlDict", writeInterval=1)
        | _copy_initial_fields_to_time_one
    )
    case = pipeline.build_at(tmp_path / "case")

    run = run_solver("pimpleFoam", case)

    assert run.time == END_TIME


def test_run_solver_runs_on_a_copy_of_the_case(case: CaseDir) -> None:
    run = run_solver("pimpleFoam", case)

    assert run.case.path == case.path.with_name("case-pimpleFoam")
    assert not (case.path / "0.0001").exists()


def test_run_table_returns_the_columns_by_header(tmp_path: Path) -> None:
    (tmp_path / "postProcessing").mkdir()
    (tmp_path / "postProcessing" / "residuals.csv").write_text(
        "time,field,value\n0.1,p,1e-3\n0.2,U,2e-3\n"
    )
    run = _helpers.Run(CaseDir(tmp_path), stdout="", stderr="", returncode=0, time=0.0)

    table = run.table("residuals")

    assert list(table) == ["time", "field", "value"]
    assert table["time"].tolist() == [0.1, 0.2]
    assert table["field"].tolist() == ["p", "U"]
    assert table["value"].tolist() == [1e-3, 2e-3]


def test_run_solver_reads_a_field_by_key(case: CaseDir) -> None:
    run = run_solver("pimpleFoam", case)

    assert np.array_equal(run["U"], run.U)


def test_run_solver_missing_field_raises_attribute_error(case: CaseDir) -> None:
    run = run_solver("pimpleFoam", case)

    with pytest.raises(AttributeError, match="no field 'T'"):
        run.T


def test_run_solver_fails_with_the_log_tail_on_a_nonzero_exit(tmp_path: Path) -> None:
    unmeshed = CAVITY.build_at(tmp_path / "case")

    with pytest.raises(pytest.fail.Exception, match=r"(?s)pimpleFoam failed .*FOAM FATAL"):
        run_solver("pimpleFoam", unmeshed)


def test_run_solver_writes_the_log_when_the_solver_fails(tmp_path: Path) -> None:
    unmeshed = CAVITY.build_at(tmp_path / "case")

    with pytest.raises(pytest.fail.Exception):
        run_solver("pimpleFoam", unmeshed)

    assert "FOAM FATAL" in (tmp_path / "case-pimpleFoam" / "log.pimpleFoam").read_text()


def test_run_solver_refuses_a_second_run_of_a_solver_on_one_case(tmp_path: Path) -> None:
    unmeshed = CAVITY.build_at(tmp_path / "case")
    run_solver("pimpleFoam", unmeshed, check=False)

    with pytest.raises(pytest.fail.Exception, match="pimpleFoam already ran"):
        run_solver("pimpleFoam", unmeshed, check=False)


def test_run_solver_runs_a_solver_module_without_run_as_an_executable(tmp_path: Path) -> None:
    unmeshed = CAVITY.build_at(tmp_path / "case")

    # neofoam.solver.pisoControl exists but has no run, and no such executable exists.
    with pytest.raises(FileNotFoundError, match="pisoControl"):
        run_solver("pisoControl", unmeshed)


def test_run_solver_without_check_returns_the_failed_run(tmp_path: Path) -> None:
    unmeshed = CAVITY.build_at(tmp_path / "case")

    run = run_solver("pimpleFoam", unmeshed, check=False)

    assert run.returncode != 0
    assert "FOAM FATAL" in run.stderr


@dataclass(frozen=True)
class Echo:
    """What :func:`echo` was called with and where."""

    values: np.ndarray
    cwd: Path
    pid: int
    trap: str


def echo(*, scale: float) -> Echo:
    print("echoed")
    return Echo(scale * np.array([0.1, np.pi]), Path.cwd(), os.getpid(), os.environ["FOAM_SIGFPE"])


@dataclass(frozen=True)
class Values:
    values: np.ndarray


def return_a_view() -> Values:
    return Values(np.array(pyf.scalarField([1.0, 2.0]))[:1])


def raise_error() -> None:
    raise ValueError("last words")


def end_the_process() -> None:
    print("last words", flush=True)
    os._exit(0)


def test_run_calls_the_function_in_the_case_in_a_process_of_its_own(tmp_path: Path) -> None:
    case = CONTROL_ONLY.build_at(tmp_path / "case")

    result = run(case, echo, scale=2.0)

    assert result.values.tolist() == [0.2, 2 * np.pi]  # every digit survives
    assert result.cwd == case.path
    assert result.pid != os.getpid()
    assert result.trap == "true"
    assert (case.path / "log.echo").read_text() == "echoed\n"


def test_run_env_sets_variables_over_the_trap(tmp_path: Path) -> None:
    case = CONTROL_ONLY.build_at(tmp_path / "case")

    assert run(case, echo, env=FPE_TRAP_OFF, scale=1.0).trap == "false"


@pytest.mark.parametrize("function", [raise_error, end_the_process])
def test_run_fails_with_the_log_tail_when_the_function_does_not_return(
    function: Callable[[], None], tmp_path: Path
) -> None:
    case = CONTROL_ONLY.build_at(tmp_path / "case")

    with pytest.raises(pytest.fail.Exception, match=rf"(?s){function.__name__} .*last words"):
        run(case, function)


def test_run_fails_when_the_function_returns_a_view_of_openfoam_memory(tmp_path: Path) -> None:
    case = CONTROL_ONLY.build_at(tmp_path / "case")

    with pytest.raises(pytest.fail.Exception, match="values is a view, return a copy"):
        run(case, return_a_view)


def test_call_injects_from_the_context_and_lets_given_arguments_win() -> None:
    def step(
        U: Annotated[Any, "fields"], rho: Annotated[Any, "fields"], UEqn: Any
    ) -> tuple[Any, Any, Any]:
        return U, rho, UEqn

    ctx = Context(fields={"U": "context U", "rho": "context rho"}, models={})

    assert call(step, ctx, rho="given rho", UEqn="given UEqn") == (
        "context U",
        "given rho",
        "given UEqn",
    )


def test_run_python_fails_with_the_log_tail_on_a_nonzero_exit(tmp_path: Path) -> None:
    with pytest.raises(pytest.fail.Exception, match=r"(?s)exit 3.*last words"):
        run_python("import sys; print('last words'); sys.exit(3)", tmp_path)


def test_run_python_fails_with_the_log_tail_on_a_timeout(tmp_path: Path) -> None:
    with pytest.raises(pytest.fail.Exception, match=r"(?s)timed out after 1 s.*started"):
        run_python("import time; print('started', flush=True); time.sleep(60)", tmp_path, timeout=1)


def test_run_utility_returns_the_utility_log(tmp_path: Path) -> None:
    case = CONTROL_ONLY.build_at(tmp_path / "case")

    log = run_utility("foamDictionary", case, "system/controlDict", "-entry", "endTime", "-value")

    assert log.strip() == "1"


def test_run_utility_fails_with_the_log_tail_on_a_nonzero_exit(tmp_path: Path) -> None:
    unmeshed = CONTROL_ONLY.build_at(tmp_path / "case")

    with pytest.raises(pytest.fail.Exception, match=r"(?s)checkMesh failed .*FOAM FATAL"):
        run_utility("checkMesh", unmeshed)


def test_run_worker_returns_what_the_worker_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOAM_SIGFPE", "false")  # as a module that sets it at import would

    result = run_worker(ECHO_WORKER, tmp_path, "mesh")

    assert result == {"args": ["mesh"], "cwd": str(tmp_path), "FOAM_SIGFPE": "true"}


def test_run_worker_env_sets_variables_over_the_trap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOAM_SIGFPE", "true")

    result = run_worker(ECHO_WORKER, tmp_path, env=FPE_TRAP_OFF)

    assert result["FOAM_SIGFPE"] == "false"


def test_run_worker_fails_when_the_worker_emits_nothing(tmp_path: Path) -> None:
    (tmp_path / RESULT).write_text('{"stale": true}')  # left by an earlier worker

    with pytest.raises(pytest.fail.Exception, match="_worker.py exited 0 without emitting"):
        run_worker(MUTE_WORKER, tmp_path)


#: The smallest case: a controlDict, nothing to mesh or run.
CONTROL_ONLY = empty() | write("system/controlDict", {"application": "pimpleFoam", "endTime": 1})


def test_prepare_case_builds_next_to_the_test_and_deletes_it_after_the_block(
    prepare_case, request: pytest.FixtureRequest
) -> None:
    expected = Path(__file__).parent / ".cases" / request.node.name
    with prepare_case(CONTROL_ONLY) as case:
        assert case.path == expected
        assert (case.path / "system" / "controlDict").is_file()
    assert not expected.exists()


def test_prepare_case_keeps_the_case_of_a_failed_block(tmp_path: Path) -> None:
    path = tmp_path / "case"
    with pytest.raises(AssertionError, match="boom"):
        with _helpers.prepare_case(CONTROL_ONLY, path):
            raise AssertionError("boom")
    assert (path / "system" / "controlDict").is_file()


def test_prepare_case_keeps_the_case_with_keep(tmp_path: Path) -> None:
    path = tmp_path / "case"
    with _helpers.prepare_case(CONTROL_ONLY, path, keep=True):
        pass
    assert (path / "system" / "controlDict").is_file()


def test_prepare_case_replaces_a_case_an_earlier_run_kept(tmp_path: Path) -> None:
    path = tmp_path / "case"
    (path / "constant").mkdir(parents=True)
    (path / "constant" / "stale").write_text("left by an earlier run")
    with _helpers.prepare_case(CONTROL_ONLY, path, keep=True):
        pass
    assert not (path / "constant" / "stale").exists()
