# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for ``_helpers``: the runners ``run_solver``, ``run_python``, ``run_utility``,
``run_worker``, ``prepare_case`` and ``assert_fields_match``.

The solver runs use the incompressibleFluid ``preprocess_case`` cavity, written at
every one of its two time steps, so a run takes about a second. (``incompressibleFluid``
also runs the case's ``preprocess.yaml``, so its mesh differs from ``pimpleFoam``'s.) Both kinds
of solver are covered: an OpenFOAM executable (``pimpleFoam``) and a NeoFOAM solver
package (``incompressibleFluid``), whose ``run`` the helper calls. The runners set
``FOAM_SIGFPE`` themselves, so a test checks it against a pytest environment that holds
the opposite value.
"""

import shutil
from pathlib import Path

import _helpers
import pytest
from _helpers import (
    FPE_TRAP_OFF,
    assert_fields_match,
    run_python,
    run_solver,
    run_utility,
    run_worker,
)
from _templates import LAMINAR_BOX
from _worker import RESULT

from neofoam.fields.bc import FixedValueBC
from neofoam.tooling.casebuild import (
    CaseDir,
    Pipeline,
    block_mesh,
    copy,
    empty,
    field,
    patch,
    write,
)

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


def test_assert_fields_match_passes_for_two_runs_of_one_case(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    run = run_solver("pimpleFoam", pipeline.build_at(tmp_path / "a"))
    reference = run_solver("pimpleFoam", pipeline.build_at(tmp_path / "b"))

    assert_fields_match(run, reference, ("U", "p"), rel=0.0, label="cavity")


def test_assert_fields_match_fails_naming_the_field_that_differs(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    run = run_solver("pimpleFoam", pipeline.build_at(tmp_path / "a"))
    faster_inflow = field("U", bc={"inlet": FixedValueBC(value=(2.0, 0.0, 0.0))})
    reference = run_solver("pimpleFoam", (pipeline | faster_inflow).build_at(tmp_path / "b"))

    with pytest.raises(AssertionError, match="cavity: U"):
        assert_fields_match(run, reference, ("U", "p"), rel=1e-10, label="cavity")


def test_assert_fields_match_fails_on_different_written_times(case: CaseDir) -> None:
    run = run_solver("pimpleFoam", case)

    with pytest.raises(AssertionError, match="cavity: times"):
        assert_fields_match(run, run.at(0.0001), ("U",), rel=1e-10, label="cavity")
