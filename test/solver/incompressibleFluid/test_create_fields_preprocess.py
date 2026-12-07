# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Default-mesh replacement wiring (pure-Python — built steps inspected only).

The BUILD stage of ``create_fields`` emits a default disk-read ``mesh`` step plus
the detected pipeline steps. When the pipeline is non-empty its terminal alias
(``replaces=["mesh"]``) supersedes the default; an empty pipeline leaves the
default untouched. Both directions are driven through the *real* ``create_init``
wiring rather than a hand-built stand-in — the alias mechanism itself is pinned
in ``test/framework`` — and no lazy step is executed, so no mesh is created.
"""

from pathlib import Path

import pytest
from _templates import LAMINAR_BOX

from neofoam.framework.solver import configurations
from neofoam.solver.incompressibleFluid import incompressibleFluid
from neofoam.solver.incompressibleFluid.create_fields import create_init
from neofoam.tooling.casebuild import CaseDir, copy, write
from neofoam.tools.run import detect_tools

#: The preprocess_case files the template lacks: snappyHexMeshDict and preprocess.yaml.
CASE = LAMINAR_BOX | copy(Path(__file__).parent / "preprocess_case", ".")
# A full case with NO ``system/preprocess.yaml`` (the opt-in/OCP boundary): the
# default disk-read mesh must survive the real create_fields wiring untouched.
DISK_MESH_CASE = Path(__file__).parent / "val_pitzDaily"
# ``system/preprocess.yaml`` with restore0Dir alone, laid over DISK_MESH_CASE.
FILES_ONLY = write("system/preprocess.yaml", {"tools": [{"tool": "restore0Dir"}]})


def test_absent_enable_file_keeps_default_disk_mesh_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCP / opt-in guard: no ``preprocess.yaml`` → default disk-read mesh runs.

    Drives the *real* create_fields wiring (not a hand-built stand-in): detection
    yields no preprocess runtimes and the built init-step list still carries the
    original ``lazy("mesh", create_mesh, depends_on=["_foam_time",
    "_foam_arglist"])`` — not a pipeline alias — so an on-disk mesh case is read
    unchanged. No lazy step is executed, so no mesh/pybFoam object is created.
    """
    # detect_and_create reads dictionaries by relative path, so run from the case.
    monkeypatch.chdir(DISK_MESH_CASE)

    assert detect_tools(DISK_MESH_CASE) == []

    runner = create_init(case_dir=DISK_MESH_CASE)
    runner.run_load()
    steps = runner.run_build()

    mesh_steps = [s for s in steps if s.name == "mesh"]
    assert len(mesh_steps) == 1
    # the surviving mesh step is the disk-read default, not a pipeline alias
    assert mesh_steps[0].replaces == []
    # ``_foam_arglist`` is the argList ``dynamicFvMesh::New`` selects through.
    assert mesh_steps[0].depends_on == ["_foam_time", "_foam_arglist"]
    assert not any(s.name.startswith("preprocess.") for s in steps)


def test_pipeline_replaces_default_mesh_through_create_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case = CASE.build_at(tmp_path / "case").path
    # detect/build read dicts by relative path, so run from the case directory.
    monkeypatch.chdir(case)
    runner = create_init(case_dir=case)
    runner.argv = ["incompressibleFluid"]
    runner.run_load()
    steps = runner.run_build()  # builds InitSteps; no lazy initializer is executed

    mesh_steps = [s for s in steps if s.name == "mesh"]
    assert len(mesh_steps) == 1
    assert mesh_steps[0].replaces == ["mesh"]  # surviving mesh is the pipeline alias
    assert any(s.name.startswith("preprocess.") for s in steps)


def test_files_only_pipeline_runs_before_the_disk_read_mesh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # restore0Dir alone builds no mesh: the solver's disk-read mesh must wait for 0/
    # a copy of the case, its 0.orig unrestored, with the preprocess.yaml over it
    case = (CaseDir(DISK_MESH_CASE) | FILES_ONLY).build_at(tmp_path / "case").path
    monkeypatch.chdir(case)
    runner = create_init(case_dir=case)
    runner.run_load()
    steps = runner.run_build()  # builds InitSteps; no lazy initializer is executed

    (mesh_step,) = [s for s in steps if s.name == "mesh"]
    assert "preprocess.restore0Dir" in mesh_step.depends_on


def test_configurations_includes_preprocess_config() -> None:
    assert "PreprocessConfig" in configurations(incompressibleFluid).names
