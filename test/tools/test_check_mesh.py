# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""checkMesh tool: raise/pass/wrap/reraise (unit, faked binding) + valid mesh (OF).

The unit checks monkeypatch ``checkMesh`` so no mesh is built; the OF case drives the
real binding against the ``preprocess_case`` fixture.
"""

import types
from pathlib import Path
from typing import Any

import pybFoam as pyf
import pytest
from _templates import LAMINAR_BOX
from pybFoam.meshing import checkMesh as real_check
from pybFoam.meshing import generate_blockmesh

from neofoam.framework.initialization import InitStepExecutionError
from neofoam.framework.tools import ToolRuntime
from neofoam.tooling.casebuild import copy
from neofoam.tools import check_mesh
from neofoam.tools.check_mesh import CheckMeshStep, checkMeshTool
from neofoam.tools.split_mesh_regions import MeshRegions

#: The preprocess_case files the template lacks: snappyHexMeshDict and preprocess.yaml.
PREPROCESS_INPUTS = Path(__file__).parents[1] / "solver" / "incompressibleFluid" / "preprocess_case"
CASE = LAMINAR_BOX | copy(PREPROCESS_INPUTS, ".")


def _check_step(**cfg_kwargs: Any) -> Any:
    cfg = CheckMeshStep(tool="checkMesh", **cfg_kwargs)
    runtime = ToolRuntime(spec=checkMeshTool, name="preprocess.checkMesh", config=cfg)
    return runtime.run_build()[0]


def test_checkmesh_raises_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        check_mesh,
        "checkMesh",
        lambda *a, **k: {"passed": False, "total_errors": 3},
    )
    step = _check_step(fail_on_error=True)
    with pytest.raises(InitStepExecutionError) as excinfo:
        step.initializer({"_prev_mesh": object()})
    assert excinfo.value.step_name == "preprocess.checkMesh"


def test_checkmesh_passes_returns_prior_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    stats = {"passed": True, "total_errors": 0}
    monkeypatch.setattr(check_mesh, "checkMesh", lambda *a, **k: stats)
    step = _check_step(fail_on_error=True)
    prior = object()
    # checkMesh only validates; it passes the prior mesh straight through.
    assert step.initializer({"_prev_mesh": prior}) is prior


def test_checkmesh_does_not_raise_when_fail_on_error_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stats = {"passed": False, "total_errors": 5}
    monkeypatch.setattr(check_mesh, "checkMesh", lambda *a, **k: stats)
    step = _check_step(fail_on_error=False)
    prior = object()
    assert step.initializer({"_prev_mesh": prior}) is prior


def test_checkmesh_wraps_binding_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    boom = RuntimeError("binding boom")

    def raise_runtime(*a: Any, **k: Any) -> Any:
        raise boom

    monkeypatch.setattr(check_mesh, "checkMesh", raise_runtime)
    step = _check_step(fail_on_error=True)
    with pytest.raises(InitStepExecutionError) as excinfo:
        step.initializer({"_prev_mesh": object()})
    assert excinfo.value.step_name == "preprocess.checkMesh"
    assert excinfo.value.__cause__ is boom


@pytest.mark.parametrize("exc_type", [ValueError, TypeError])
def test_checkmesh_reraises_value_or_type_error(
    monkeypatch: pytest.MonkeyPatch, exc_type: type[Exception]
) -> None:
    boom = exc_type("bad checkMesh argument")

    def raise_it(*a: Any, **k: Any) -> Any:
        raise boom

    monkeypatch.setattr(check_mesh, "checkMesh", raise_it)
    step = _check_step(fail_on_error=True)
    with pytest.raises(exc_type) as excinfo:
        step.initializer({"_prev_mesh": object()})
    assert excinfo.value is boom


def test_checkmesh_propagates_check_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_check(m: Any, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"passed": True, "total_errors": 0}

    monkeypatch.setattr(check_mesh, "checkMesh", fake_check)
    step = _check_step(all_topology=True, all_geometry=True, check_quality=True)
    step.initializer({"_prev_mesh": object()})
    assert seen == {
        "all_topology": True,
        "all_geometry": True,
        "check_quality": True,
    }


def test_checkmesh_passes_on_valid_mesh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not (PREPROCESS_INPUTS / "constant" / "polyMesh").exists()
    case_dir = CASE.build_at(tmp_path / "case")
    monkeypatch.chdir(case_dir.path)
    arguments = pyf.argList(["preprocess"])
    time = pyf.Time(arguments)  # the Time refers to the arguments: keep both alive
    m = generate_blockmesh(time, pyf.dictionary.read("system/blockMeshDict"))
    stats = real_check(m)
    assert stats["passed"] is True


@pytest.fixture
def checked(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The meshes the faked ``checkMesh`` checks; ``createMesh`` gives a region's name."""
    meshes: list[Any] = []

    def fake_check(mesh: Any, **kwargs: Any) -> dict[str, Any]:
        meshes.append(mesh)
        return {"passed": True, "total_errors": 0}

    monkeypatch.setattr(check_mesh, "checkMesh", fake_check)
    monkeypatch.setattr(
        check_mesh,
        "pyf",
        types.SimpleNamespace(createMesh=lambda time, region: f"{time}:{region}"),
    )
    return meshes


def test_checkmesh_checks_every_split_region(checked: list[Any]) -> None:
    split = MeshRegions(names=("left", "right"))

    passed = _check_step().initializer({"_prev_mesh": split, "_foam_time": "TIME"})

    assert checked == ["TIME:left", "TIME:right"]
    assert passed is split


def test_checkmesh_checks_only_the_listed_regions(checked: list[Any]) -> None:
    split = MeshRegions(names=("left", "right"))

    _check_step(regions=["right"]).initializer({"_prev_mesh": split, "_foam_time": "TIME"})

    assert checked == ["TIME:right"]


def test_checkmesh_failure_names_the_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        check_mesh, "checkMesh", lambda *a, **k: {"passed": False, "total_errors": 2}
    )
    monkeypatch.setattr(
        check_mesh, "pyf", types.SimpleNamespace(createMesh=lambda time, region: object())
    )
    step = _check_step()

    with pytest.raises(InitStepExecutionError) as excinfo:
        step.initializer({"_prev_mesh": MeshRegions(names=("left",)), "_foam_time": "TIME"})

    assert "region left" in str(excinfo.value)
