# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-case clone + config apply behind the generated Snakefile's setup rule."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from neofoam.framework.tools import PreprocessConfig, tool_graph_steps
from neofoam.io import BaseConfig, DictFile, write_configs
from neofoam.mcp import tools
from neofoam.mcp.registry import resolve_solver
from neofoam.solver.incompressibleFluid.models.boussinesq import BoussinesqConfig
from neofoam.tooling.workflow import sweep_runner
from neofoam.tooling.workflow.mesh_inputs import block_mesh_dict, snappy_dict
from neofoam.tooling.workflow.patch_set import PatchSet
from neofoam.tooling.workflow.sweep_runner import (
    MeshSource,
    SweepBase,
    _load_payloads,
    apply_configs,
    clone_case,
    config_classes_by_name,
    main,
    run_tool_command,
    setup_case,
    setup_mesh_case,
)
from neofoam.tools.block_mesh import BlockMeshDictConfig
from neofoam.tools.run import detect_tools
from neofoam.viscosity.config import TransportPropertiesConfig

#: The OpenFOAM-convention ``Allrun`` that makes a saved case runnable.
_ALLRUN = Path(__file__).resolve().parents[3] / "scripts" / "Allrun"

_CONTROL = {
    "application": "pimpleFoam",
    "endTime": 1.0,
    "deltaT": 0.001,
    "writeControl": "timeStep",
    "writeInterval": 1,
}


def _make_base(tmp_path: Path, extra: dict[str, dict[str, object]] | None = None) -> Path:
    base = tmp_path / "base"
    solver = resolve_solver("incompressibleFluid")
    spec: dict[str, object] = {
        "transport_properties_config": {"transportModel": "Newtonian", "nu": 1e-5},
        "control_dict_config": dict(_CONTROL),
        **(extra or {}),
    }
    tools.save_case(solver, spec, str(base))
    shutil.copy2(_ALLRUN, base / "Allrun")
    return base


def test_config_classes_by_name_round_trips_snake_names() -> None:
    classes = config_classes_by_name(resolve_solver("incompressibleFluid"))
    assert classes["transport_properties_config"] is TransportPropertiesConfig
    assert "control_dict_config" in classes


def test_clone_case_drops_artifacts_keeps_allrun(tmp_path: Path) -> None:
    base = _make_base(tmp_path)
    (base / "log.solver").write_text("old log")
    (base / "case.foam").write_text("")
    (base / "0.5").mkdir()
    (base / "0.5" / "U").write_text("stale result")
    (base / "postProcessing").mkdir()

    dest = tmp_path / "cases" / "clone"
    clone_case(base, dest)

    assert (dest / "constant" / "transportProperties").is_file()
    assert os.access(dest / "Allrun", os.X_OK)
    assert not (dest / "log.solver").exists()
    assert not (dest / "case.foam").exists()
    assert not (dest / "0.5").exists()
    assert not (dest / "postProcessing").exists()


def test_setup_case_applies_swept_config(tmp_path: Path) -> None:
    base = _make_base(tmp_path)
    config_json = tmp_path / "setup.json"
    config_json.write_text(
        json.dumps({"transport_properties_config": {"transportModel": "Newtonian", "nu": 2e-5}})
    )
    case = tmp_path / "cases" / "nu2"
    stamp = case / ".applied.json"

    rc = main(
        [
            "setup",
            "--solver",
            "incompressibleFluid",
            "--base",
            str(base),
            "--case",
            str(case),
            "--config",
            str(config_json),
            "--stamp",
            str(stamp),
        ]
    )
    assert rc == 0
    assert TransportPropertiesConfig.load(case_dir=case).nu == pytest.approx(2e-5)
    # The unswept controlDict is untouched — byte-identical to the base.
    assert (case / "system" / "controlDict").read_bytes() == (
        base / "system" / "controlDict"
    ).read_bytes()
    assert json.loads(stamp.read_text())["transport_properties_config"]["nu"] == 2e-5
    # Base keeps its own value.
    assert TransportPropertiesConfig.load(case_dir=base).nu == pytest.approx(1e-5)


def test_apply_configs_preserves_co_owned_keys(tmp_path: Path) -> None:
    # transportProperties is co-owned: sweeping TransportPropertiesConfig must
    # not drop the Boussinesq keys the base case carries in the same file.
    base = _make_base(
        tmp_path,
        extra={"boussinesq_config": {"beta": 3e-3, "TRef": 300.0, "Pr": 0.7, "Prt": 0.85}},
    )
    case = tmp_path / "cases" / "sweep"
    written = setup_case(
        SweepBase("incompressibleFluid", base),
        case,
        _write_json(
            tmp_path,
            {
                "transport_properties_config": {
                    "transportModel": "Newtonian",
                    "nu": 2e-5,
                }
            },
        ),
    )
    assert "constant/transportProperties" in written
    assert TransportPropertiesConfig.load(case_dir=case).nu == pytest.approx(2e-5)
    survived = BoussinesqConfig.load(case_dir=case)
    assert survived.beta == pytest.approx(3e-3)
    assert survived.TRef == pytest.approx(300.0)


def test_apply_configs_rejects_unknown_or_invalid(tmp_path: Path) -> None:
    base = _make_base(tmp_path)
    solver = resolve_solver("incompressibleFluid")
    case = tmp_path / "cases" / "x"
    clone_case(base, case)

    with pytest.raises(ValueError, match="unknown config 'not_a_config'"):
        apply_configs(solver, case, {"not_a_config": {}})
    with pytest.raises(ValueError, match="failed validation"):
        apply_configs(solver, case, {"transport_properties_config": {"nu": "not-a-number"}})


def test_apply_configs_rejects_config_without_file_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A config class with no @IOStrategy binding (io_config is None) has no file
    # to write, so it cannot be swept.
    class _NoFile(BaseConfig):
        x: int = 1

    monkeypatch.setattr(sweep_runner, "config_classes_by_name", lambda solver: {"no_file": _NoFile})
    with pytest.raises(ValueError, match="cannot be swept"):
        apply_configs(None, tmp_path, {"no_file": {}})


def test_load_payloads_rejects_non_mapping_json(tmp_path: Path) -> None:
    config_json = tmp_path / "setup.json"
    config_json.write_text("[1, 2, 3]")
    with pytest.raises(ValueError, match="mapping of config payloads"):
        _load_payloads(config_json)


def test_clone_case_wipes_existing_dest(tmp_path: Path) -> None:
    base = _make_base(tmp_path)
    dest = tmp_path / "cases" / "clone"
    clone_case(base, dest)
    stray = dest / "stray.txt"
    stray.write_text("leftover from a previous run")

    clone_case(base, dest)
    assert not stray.exists()
    assert (dest / "constant" / "transportProperties").is_file()


def _write_json(tmp_path: Path, payload: dict[str, dict[str, object]]) -> Path:
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(payload))
    return path


# --- shared keyed mesh: mesh-setup / tool / setup --mesh-src ------------------

_MANIFEST = Path(__file__).parent / "cases" / "tube_bank_manifest.json"
_TRI = Path(__file__).parent / "cases" / "tube_bank" / "constant" / "triSurface"
# Minimal on-disk system dicts: constructing an fvMesh requires fvSchemes/fvSolution
# to exist; blockMesh itself only reads blockMeshDict (so divSchemes stays `none`).
_MESH_SYSTEM = Path(__file__).parent / "cases" / "mesh_base" / "system"


def _make_meshable_base(tmp_path: Path) -> Path:
    """A base case carrying everything the mesh mini-case stages."""
    base = _make_base(tmp_path)
    patch_set = PatchSet.load(_MANIFEST)
    write_configs([block_mesh_dict(patch_set), snappy_dict(patch_set)], base)
    PreprocessConfig(
        tools=[
            {"tool": "blockMesh", "verbose": False},
            {"tool": "snappyHexMesh", "depends_on": ["blockMesh"]},
            {"tool": "checkMesh", "depends_on": ["snappyHexMesh"]},
        ]
    ).save(case_dir=base)
    shutil.copy2(_MESH_SYSTEM / "fvSchemes", base / "system" / "fvSchemes")
    shutil.copy2(_MESH_SYSTEM / "fvSolution", base / "system" / "fvSolution")
    shutil.copytree(_TRI, base / "constant" / "triSurface")
    return base


def test_setup_mesh_case_stages_and_applies(tmp_path: Path) -> None:
    base = _make_meshable_base(tmp_path)
    mesh_dir = tmp_path / "meshes" / "coarse"
    # Stale mesh from a previous variant definition must be wiped on re-stage.
    (mesh_dir / "constant" / "polyMesh").mkdir(parents=True)
    (mesh_dir / "constant" / "polyMesh" / "points").write_text("stale")

    config = tmp_path / "coarse.json"
    config.write_text(json.dumps({"block_mesh_dict_config": {"scale": 0.5}}))
    stamp = mesh_dir / ".staged.json"
    rc = main(
        [
            "mesh-setup",
            "--solver",
            "incompressibleFluid",
            "--base",
            str(base),
            "--case",
            str(mesh_dir),
            "--config",
            str(config),
            "--stamp",
            str(stamp),
        ]
    )
    assert rc == 0
    for rel in (
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
        "system/blockMeshDict",
        "system/snappyHexMeshDict",
        "constant/triSurface/tubes.stl",
    ):
        assert (mesh_dir / rel).is_file(), f"missing {rel}"
    assert not (mesh_dir / "system" / "preprocess.yaml").exists()
    assert not (mesh_dir / "constant" / "polyMesh").exists()
    assert stamp.is_file()
    # The variant payload landed in the mini-case; the base is untouched.
    assert BlockMeshDictConfig.load(case_dir=mesh_dir).scale == pytest.approx(0.5)
    assert BlockMeshDictConfig.load(case_dir=base).scale != pytest.approx(0.5)


def test_setup_mesh_case_implicit_variant_applies_nothing(tmp_path: Path) -> None:
    base = _make_meshable_base(tmp_path)
    mesh_dir = tmp_path / "meshes" / "base"
    config = tmp_path / "base.json"
    config.write_text("{}\n")
    written = setup_mesh_case(SweepBase("incompressibleFluid", base), mesh_dir, config)
    assert written == []
    assert (mesh_dir / "system" / "blockMeshDict").read_bytes() == (
        base / "system" / "blockMeshDict"
    ).read_bytes()


def test_setup_mesh_case_requires_control_dict(tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    config = tmp_path / "c.json"
    config.write_text("{}")
    with pytest.raises(FileNotFoundError, match="no system/controlDict"):
        setup_mesh_case(SweepBase("incompressibleFluid", bare), tmp_path / "meshes" / "x", config)


def test_run_tool_unknown_tool_errors(tmp_path: Path) -> None:
    base = _make_meshable_base(tmp_path)
    with pytest.raises(ValueError, match="'fluxMagic' is not in the base case's"):
        run_tool_command("fluxMagic", base, tmp_path / "meshes" / "x")


def test_setup_case_with_mesh_src_copies_polymesh(tmp_path: Path) -> None:
    base = _make_meshable_base(tmp_path)
    mesh_src = tmp_path / "meshes" / "base"
    (mesh_src / "constant" / "polyMesh").mkdir(parents=True)
    (mesh_src / "constant" / "polyMesh" / "points").write_text("mesh points")

    case = tmp_path / "cases" / "nu2"
    written = setup_case(
        SweepBase("incompressibleFluid", base),
        case,
        _write_json(
            tmp_path,
            {
                "transport_properties_config": {
                    "transportModel": "Newtonian",
                    "nu": 2e-5,
                }
            },
        ),
        mesh=MeshSource(mesh_src, ("blockMesh", "snappyHexMesh", "checkMesh")),
    )
    assert written
    assert (case / "constant" / "polyMesh" / "points").read_text() == "mesh points"
    # The clone must never re-mesh itself with un-swept dicts.
    assert not (case / "system" / "preprocess.yaml").exists()


def test_setup_case_missing_mesh_src_errors(tmp_path: Path) -> None:
    base = _make_base(tmp_path)
    with pytest.raises(FileNotFoundError, match="run the mesh rules first"):
        setup_case(
            SweepBase("incompressibleFluid", base),
            tmp_path / "cases" / "x",
            _write_json(tmp_path, {}),
            mesh=MeshSource(tmp_path / "meshes" / "nope", ("blockMesh",)),
        )


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("WM_PROJECT_DIR"), reason="needs a sourced OpenFOAM")
def test_run_tool_blockmesh_persists_polymesh(tmp_path: Path) -> None:
    """blockMesh via the single-tool slice leaves constant/polyMesh on disk.

    Runs in a subprocess: in-process pybFoam meshing can crash at GC teardown
    (see test/tools/_blockmesh_probe.py), and each Snakemake job is its own
    process anyway — this mirrors production.
    """
    base = _make_meshable_base(tmp_path)
    mesh_dir = tmp_path / "meshes" / "base"
    setup_mesh_case(SweepBase("incompressibleFluid", base), mesh_dir, _write_json(tmp_path, {}))

    stamp = mesh_dir / ".blockMesh.done"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "neofoam.tooling.workflow.sweep_runner",
            "tool",
            "--tool",
            "blockMesh",
            "--base",
            str(base),
            "--case",
            str(mesh_dir),
            "--stamp",
            str(stamp),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert (mesh_dir / "constant" / "polyMesh" / "points").is_file()
    assert (mesh_dir / "system" / "preprocess.yaml").read_text().count("tool:") == 1
    assert json.loads(stamp.read_text())["tool"] == "blockMesh"


# --- merge-apply of partial payloads, case-level tools ------------------------

_CIRCLE = Path(__file__).parent / "cases" / "circle_base"
_INCLUDE = Path(__file__).parent / "cases" / "include_base"
# any NeoN solver: the sweep options only need its block_mesh and neo_n_control configs
_SOLVER = "incompressibleFluidNeoN"


def test_apply_configs_merge_keeps_what_a_cells_only_payload_omits(tmp_path: Path) -> None:
    case = tmp_path / "circle"
    shutil.copytree(_CIRCLE, case)
    payload = {"block_mesh_dict_config": {"blocks": [{"cells": [8, 1, 8]}]}}

    apply_configs(resolve_solver(_SOLVER), case, payload, merge=True)

    merged = BlockMeshDictConfig.load(case_dir=case)
    base = BlockMeshDictConfig.load(case_dir=_CIRCLE)
    assert merged.blocks[0].cells == (8, 1, 8)
    assert merged.blocks[0].vertices == base.blocks[0].vertices
    assert merged.blocks[0].grading == base.blocks[0].grading
    assert merged.vertices == base.vertices
    assert [p.name for p in merged.boundary] == ["rim", "front", "back"]


def test_apply_configs_replace_rejects_a_cells_only_payload(tmp_path: Path) -> None:
    case = tmp_path / "circle"
    shutil.copytree(_CIRCLE, case)
    payload = {"block_mesh_dict_config": {"blocks": [{"cells": [8, 1, 8]}]}}

    with pytest.raises(ValueError, match="failed validation"):
        apply_configs(resolve_solver(_SOLVER), case, payload)


def test_apply_configs_merge_writes_the_expanded_dict(tmp_path: Path) -> None:
    """pybFoam expands ``#include``/``$var`` on read, so the rewrite stores their values."""
    case = tmp_path / "included"
    shutil.copytree(_INCLUDE, case)

    apply_configs(
        resolve_solver(_SOLVER), case, {"neo_n_control_config": {"executor": "GPU"}}, merge=True
    )

    control = DictFile(case / "system" / "controlDict")
    assert control.get[str]("executor") == "GPU"
    assert control.get[float]("endTime") == 4.0
    assert control.get[str]("application") == "incompressibleFluidNeoN"
    # DictFile expands on read too, so check the text holds the values themselves
    text = (case / "system" / "controlDict").read_text()
    assert "#include" not in text
    assert "$endT" not in text
    assert re.search(r"^endTime\s+4;", text, re.MULTILINE)


def _stage_circle(dest: Path) -> Path:
    """``circle_base`` with the empty ``mesh_base`` fvSolution its fvMesh needs."""
    shutil.copytree(_CIRCLE, dest)
    shutil.copy2(_MESH_SYSTEM / "fvSolution", dest / "system" / "fvSolution")
    return dest


def _run_worker(*args: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "neofoam.tooling.workflow.sweep_runner", *args],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]


@pytest.fixture(scope="module")
def prepared_circle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``circle_base`` meshed and set up by the workers, as the Snakemake rules run them.

    Subprocesses, as in production: one ``Foam::Time`` per process.
    """
    tmp_path = tmp_path_factory.mktemp("sweep")
    base = _stage_circle(tmp_path / "base")
    mesh_dir = tmp_path / "meshes" / "base"
    setup_mesh_case(SweepBase(_SOLVER, base), mesh_dir, _write_json(tmp_path, {}))
    _run_worker("tool", "--tool", "blockMesh", "--base", str(base), "--case", str(mesh_dir))
    case = tmp_path / "cases" / "circle"
    _run_worker(
        "setup",
        "--solver",
        _SOLVER,
        "--base",
        str(base),
        "--case",
        str(case),
        "--config",
        str(_write_json(tmp_path, {})),
        "--mesh-src",
        str(mesh_dir),
        "--mesh-tool",
        "blockMesh",
    )
    return case


@pytest.mark.slow
def test_setup_case_runs_the_case_level_tools_on_the_copied_mesh(prepared_circle: Path) -> None:
    assert "nonuniform" in (prepared_circle / "0" / "alpha1").read_text()
    done = PreprocessConfig.load(case_dir=prepared_circle, file="system/preprocess.done.yaml")
    assert done.tools == [{"tool": "setFields"}]


@pytest.mark.slow
def test_setup_case_leaves_a_pipeline_the_solver_accepts(prepared_circle: Path) -> None:
    # The solver wires the case's active pipeline without a disk-mesh source, so a
    # leftover setFields-only pipeline would be rejected here.
    assert tool_graph_steps(detect_tools(prepared_circle)) == []
