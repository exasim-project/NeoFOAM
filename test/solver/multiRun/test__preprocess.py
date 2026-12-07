# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""When multiRun runs the case's system/preprocess.yaml: only while a region has no mesh.

``preprocess_case`` is faked (it records the case and, where a test needs it, writes
the region meshes as empty ``polyMesh`` directories), so no mesh is built; the meshing
itself is ``test_meshed_by_multirun.py``. ``SPLIT_BLOCKS`` is an unmeshed case
with the regions ``left`` and ``right``.
"""

import importlib
from pathlib import Path

import pytest
from _templates.regions import SPLIT_BLOCKS

PREPROCESS = importlib.import_module("neofoam.solver.multiRun._preprocess")
REGIONS = ["left", "right"]


def _write_meshes(case: Path, regions: list[str]) -> None:
    """Stand in for a mesh in ``constant/<region>/polyMesh`` of each of ``regions``."""
    for region in regions:
        (case / "constant" / region / "polyMesh").mkdir(parents=True, exist_ok=True)


@pytest.fixture
def case(tmp_path: Path) -> Path:
    return SPLIT_BLOCKS.build_at(tmp_path / "case").path


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The case of each faked ``preprocess_case``, which meshes every region."""
    calls: list[Path] = []

    def preprocess_case(case_dir: Path) -> None:
        calls.append(case_dir)
        _write_meshes(case_dir, REGIONS)

    monkeypatch.setattr(PREPROCESS, "preprocess_case", preprocess_case)
    return calls


@pytest.mark.parametrize("meshed", [[], ["left"]], ids=["no-region", "one-region"])
def test_mesh_unmeshed_runs_preprocess_once_on_the_case_root(
    case: Path, runs: list[Path], meshed: list[str]
) -> None:
    _write_meshes(case, meshed)

    PREPROCESS.mesh_unmeshed(REGIONS, case)

    assert runs == [case]


def test_mesh_unmeshed_raises_if_a_region_stays_unmeshed(
    case: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(PREPROCESS, "preprocess_case", lambda _case: _write_meshes(case, ["left"]))

    with pytest.raises(ValueError, match=r"no mesh for the regions \['right'\]"):
        PREPROCESS.mesh_unmeshed(REGIONS, case)


def test_mesh_unmeshed_keeps_the_mesh_of_a_meshed_case(case: Path, runs: list[Path]) -> None:
    _write_meshes(case, REGIONS)

    PREPROCESS.mesh_unmeshed(REGIONS, case)

    assert runs == []


def test_mesh_unmeshed_needs_preprocess_yaml(case: Path, runs: list[Path]) -> None:
    (case / "system" / "preprocess.yaml").unlink()

    PREPROCESS.mesh_unmeshed(REGIONS, case)

    assert runs == []


def test_unmeshed_leaves_out_regions_that_are_no_openfoam_case(case: Path) -> None:
    # an external solver's region (no system/<region>/fvSchemes) never has a polyMesh
    assert PREPROCESS.unmeshed(["left", "solid", "right"], case) == ["left", "right"]
