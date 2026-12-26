# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""CLI surface: ``--no-preprocess`` gating, ``preprocess``, ``study setup``, plugin loading
and ``multiRun``.

Plugin entry points are replaced by an on-disk test solver that records its argv, so
no case runs; a fresh Typer group keeps the real ``solver`` group untouched.
``multiRun`` hands over to ``neofoam.solver.multiRun.run``, which reads the case from
the working directory; that run is replaced by a recorder of its calls, so no case
solves either.
"""

import os
import runpy
import shutil
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path

import pytest
import typer
from _templates import LAMINAR_BOX
from typer.testing import CliRunner

import neofoam.cli.app as app_module
import neofoam.tools.run as run_mod
from neofoam.cli.app import _add_plugin_commands, _add_plugin_solvers, app
from neofoam.core.entry_points import CLI_GROUP, PLUGIN_GROUP, SOLVER_GROUP
from neofoam.io import DictFile
from neofoam.solver.incompressibleFluid.create_fields import create_init
from neofoam.tooling.casebuild import copy
from neofoam.tools.run import run_preprocess

#: The preprocess_case files the template lacks: snappyHexMeshDict and preprocess.yaml.
PREPROCESS_INPUTS = Path(__file__).parents[1] / "solver" / "incompressibleFluid" / "preprocess_case"
CASE = LAMINAR_BOX | copy(PREPROCESS_INPUTS, ".")
PLUGIN_MODULES = Path(__file__).parent / "cases" / "plugin_modules"
MESH_STUDY = Path(__file__).parents[1] / "tooling" / "study" / "cases" / "mesh_study"


@pytest.fixture
def plugin_modules(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Put the test solver module on the path and forget it afterwards."""
    monkeypatch.syspath_prepend(str(PLUGIN_MODULES))
    yield
    sys.modules.pop("entry_point_test_solver", None)


def _install_solvers(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Make the test solver the only ``neofoam.solvers`` entry point, under each of ``names``."""
    installed = [
        metadata.EntryPoint(name=name, value="entry_point_test_solver:run", group=SOLVER_GROUP)
        for name in names
    ]
    monkeypatch.setattr(
        metadata, "entry_points", lambda group: installed if group == SOLVER_GROUP else []
    )


def _install_commands(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    """Make ``value`` the only ``neofoam.cli`` entry point, under ``name``."""
    installed = [metadata.EntryPoint(name=name, value=value, group=CLI_GROUP)]
    monkeypatch.setattr(
        metadata, "entry_points", lambda group: installed if group == CLI_GROUP else []
    )


def _cli(*builtin: str) -> typer.Typer:
    """A top-level CLI holding commands named ``builtin``."""
    cli = typer.Typer()
    for name in builtin:
        cli.command(name=name)(lambda: None)
    return cli


def _solver_group(*builtin: str) -> typer.Typer:
    """A ``solver`` group holding commands named ``builtin``."""
    solvers = typer.Typer()
    for name in builtin:
        solvers.command(name=name)(lambda: None)
    return solvers


def test_pipeline_detected_without_flag(tmp_path: Path) -> None:
    case = CASE.build_at(tmp_path / "case").path
    cwd = Path.cwd()
    os.chdir(case)
    try:
        runner = create_init(case)
        runner.argv = ["incompressibleFluid"]
        runner.run_load()
    finally:
        os.chdir(cwd)
    assert [rt.name for rt in runner.preprocess_tools] == [
        "preprocess.blockMesh",
        "preprocess.snappyHexMesh",
        "preprocess.checkMesh",
    ]


def test_no_preprocess_flag_skips_detection(tmp_path: Path) -> None:
    case = CASE.build_at(tmp_path / "case").path
    cwd = Path.cwd()
    os.chdir(case)
    try:
        runner = create_init(case)
        runner.argv = ["incompressibleFluid", "--no-preprocess"]
        runner.run_load()
    finally:
        os.chdir(cwd)
    assert runner.preprocess_tools == []


def test_preprocess_command_wires_case_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run_preprocess(argv: "list[str] | None" = None) -> object:
        captured["argv"] = list(argv or [])
        return object()

    # The CLI does ``from neofoam.tools.run import run_preprocess`` at call time,
    # so patching the module attribute takes effect.
    monkeypatch.setattr(run_mod, "run_preprocess", fake_run_preprocess)
    result = CliRunner().invoke(app, ["preprocess", "/some/case"])
    assert result.exit_code == 0
    assert captured["argv"][1:] == ["-case", "/some/case"]


def test_solver_command_rejects_postprocess_with_a_clear_error() -> None:
    """No neofoam solver implements OpenFOAM's ``-postProcess`` mode (running
    the case's registered function objects without solving) — pybFoam exposes
    no functionObject-execution binding to build it on. The CLI must fail fast
    with a one-line message instead of falling through to pybFoam's
    ``argList``, which prints a confusing raw usage dump for an unknown flag.
    """
    result = CliRunner().invoke(app, ["solver", "incompressiblevof", "-postProcess", "-time", "0"])

    assert result.exit_code == 1
    assert "solver -postProcess mode not implemented" in result.output


def test_solver_multirun_starts_the_multirun_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[None] = []
    monkeypatch.setattr(app_module, "run_multi_run", lambda: runs.append(None))

    result = CliRunner().invoke(app, ["solver", "multiRun"])

    assert result.exit_code == 0, result.output
    assert len(runs) == 1


def test_preprocess_command_runs_pipeline_only(tmp_path: Path) -> None:
    case = CASE.build_at(tmp_path / "case").path
    cwd = Path.cwd()
    os.chdir(case)
    try:
        ctx = run_preprocess(["preprocess", "-case", str(case)])
        assert ctx.mesh.nCells() > 0
        # No solver operations ran: no fields were built onto the Context.
        assert "U" not in ctx.fields
    finally:
        os.chdir(cwd)


@pytest.fixture
def exported_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The mesh study exported to ``<copy>/work`` (the cwd), its tet run ``coarse`` meshed.

    The tet run's outputs are its template's shape and kind, as its ``cp`` steps copy them.
    """
    study = shutil.copytree(MESH_STUDY, tmp_path / "mesh_study")
    runpy.run_path(str(study / "study.py"), run_name="study")["study"].export(study / "work")
    coarse = study / "work" / "runs" / "tet" / "coarse"
    shutil.copytree(study / "mesh" / "tet" / "shape", coarse / "mesh")
    shutil.copy(coarse / "mesh" / "kind", coarse / "kind")
    monkeypatch.chdir(study / "work")
    return study / "work"


def test_study_setup_command_sets_up_a_run_from_its_row_and_takes(exported_study: Path) -> None:
    result = CliRunner().invoke(app, ["study", "setup", "study.json", "solve", "r2"])
    assert result.exit_code == 0, result.output
    run = exported_study / "runs" / "solve" / "r2"
    settings = DictFile(run / "system" / "settings")
    assert (settings.get[float]("endTime"), (run / "kind").read_text()) == (1.0, "tet mesh\n")


def test_study_setup_command_rejects_an_id_of_no_row_before_writing(exported_study: Path) -> None:
    result = CliRunner().invoke(app, ["study", "setup", "study.json", "solve", "r9"])
    assert (result.exit_code, (exported_study / "runs" / "solve").exists()) == (1, False)


@pytest.mark.usefixtures("plugin_modules")
def test_cli_callback_loads_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = metadata.EntryPoint(name="test", value="entry_point_test_solver", group=PLUGIN_GROUP)
    monkeypatch.setattr(
        metadata, "entry_points", lambda group: [plugin] if group == PLUGIN_GROUP else []
    )

    result = CliRunner().invoke(app, ["solver", "--help"])

    assert result.exit_code == 0, result.output
    assert "entry_point_test_solver" in sys.modules


@pytest.mark.usefixtures("plugin_modules")
def test_plugin_solver_runs_with_the_passed_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_solvers(monkeypatch, "addonesolver")
    solvers = _solver_group("icofoam")
    _add_plugin_solvers(solvers)

    result = CliRunner().invoke(solvers, ["addonesolver", "-case", "my_case"])

    import entry_point_test_solver  # noqa: PLC0415  (on sys.path only inside the test)

    assert result.exit_code == 0, result.output
    assert entry_point_test_solver.calls[-1] == [sys.argv[0], "-case", "my_case"]


@pytest.mark.usefixtures("plugin_modules")
def test_plugin_solver_is_registered_under_its_lower_cased_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_solvers(monkeypatch, "addOneSolver")
    solvers = _solver_group("icofoam")
    _add_plugin_solvers(solvers)

    result = CliRunner().invoke(solvers, ["addonesolver"])

    assert result.exit_code == 0, result.output


def test_plugin_solver_that_fails_to_import_names_its_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = metadata.EntryPoint(name="broken", value="no_such_module:run", group=SOLVER_GROUP)
    monkeypatch.setattr(
        metadata, "entry_points", lambda group: [broken] if group == SOLVER_GROUP else []
    )
    solvers = _solver_group("icofoam")
    _add_plugin_solvers(solvers)

    result = CliRunner().invoke(solvers, ["broken"])

    assert isinstance(result.exception, RuntimeError)
    assert "'broken' (no_such_module:run) failed to load" in str(result.exception)


@pytest.mark.parametrize("name", ["icofoam", "icoFoam"])
def test_plugin_solver_may_not_shadow_a_builtin_solver(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _install_solvers(monkeypatch, name)

    with pytest.raises(ValueError, match="'icofoam'"):
        _add_plugin_solvers(_solver_group("icofoam"))


def test_plugin_solvers_may_not_differ_only_by_case(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_solvers(monkeypatch, "addOneSolver", "addonesolver")

    with pytest.raises(ValueError, match="'addonesolver'"):
        _add_plugin_solvers(_solver_group())


@pytest.mark.usefixtures("plugin_modules")
def test_plugin_command_group_runs_with_the_passed_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_commands(monkeypatch, "greet", "entry_point_test_commands:app")
    cli = _cli("preprocess")
    _add_plugin_commands(cli)

    result = CliRunner().invoke(cli, ["greet", "hello", "world"])

    import entry_point_test_commands  # noqa: PLC0415  (on sys.path only inside the test)

    assert result.exit_code == 0, result.output
    assert entry_point_test_commands.calls[-1] == "world"


@pytest.mark.parametrize("builtin", ["preprocess", "solver"])
@pytest.mark.usefixtures("plugin_modules")
def test_plugin_command_group_may_not_shadow_a_builtin_command(
    monkeypatch: pytest.MonkeyPatch, builtin: str
) -> None:
    _install_commands(monkeypatch, builtin, "entry_point_test_commands:app")
    cli = _cli("preprocess")
    cli.add_typer(typer.Typer(), name="solver")

    with pytest.raises(ValueError, match=f"'{builtin}'"):
        _add_plugin_commands(cli)


def test_plugin_command_group_that_fails_to_import_names_its_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_commands(monkeypatch, "broken", "no_such_module:app")

    with pytest.raises(RuntimeError, match=r"'broken' \(no_such_module:app\) failed to load"):
        _add_plugin_commands(_cli())


@pytest.mark.usefixtures("plugin_modules")
def test_plugin_command_must_be_a_typer_group(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_commands(monkeypatch, "greet", "entry_point_test_commands:not_a_group")

    with pytest.raises(TypeError, match="not a typer.Typer"):
        _add_plugin_commands(_cli())
