# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""restore0Dir tool: ``0.orig`` copied to ``0``, per region after splitMeshRegions.

Files only, no mesh: ``SPLIT_BLOCKS`` has ``0.orig/left/T`` and ``0.orig/right/T``.
As OpenFOAM's ``restore0Dir``, a ``0/<region>`` already there is replaced, not merged.
"""

import filecmp
from pathlib import Path
from typing import Any

import pytest
from _templates.regions import SPLIT_BLOCKS

from neofoam.framework.tools import ToolRuntime
from neofoam.tools.restore_0_dir import Restore0DirStep, restore0DirTool
from neofoam.tools.split_mesh_regions import MeshRegions

SPLIT = MeshRegions(names=("left", "right"))


def _restore_step(**entry: Any) -> Any:
    cfg = Restore0DirStep(tool="restore0Dir", **entry)
    runtime = ToolRuntime(spec=restore0DirTool, name="preprocess.restore0Dir", config=cfg)
    return runtime.run_build()[0]


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``SPLIT_BLOCKS`` built as the working directory, as the tools run."""
    case = SPLIT_BLOCKS.build_at(tmp_path / "case").path
    monkeypatch.chdir(case)
    return case


def test_restore_0_dir_copies_every_split_region(case: Path) -> None:
    _restore_step().initializer({"_prev_mesh": SPLIT})

    for region in SPLIT.names:
        assert filecmp.cmp(case / "0.orig" / region / "T", case / "0" / region / "T", shallow=False)


def test_restore_0_dir_copies_only_the_listed_regions(case: Path) -> None:
    _restore_step(regions=["right"]).initializer({"_prev_mesh": SPLIT})

    assert sorted(path.name for path in (case / "0").iterdir()) == ["right"]


def test_restore_0_dir_replaces_what_0_region_holds(case: Path) -> None:
    # splitMeshRegions writes the fields it split into 0/<region>
    split_field = case / "0" / "left" / "cellToRegion"
    split_field.parent.mkdir(parents=True)
    split_field.write_text("written by splitMeshRegions")

    _restore_step().initializer({"_prev_mesh": SPLIT})

    assert sorted(path.name for path in (case / "0" / "left").iterdir()) == ["T"]


def test_restore_0_dir_copies_the_whole_0_orig_without_regions(case: Path) -> None:
    _restore_step().initializer({})

    assert filecmp.dircmp(case / "0.orig", case / "0").diff_files == []
    assert sorted(path.name for path in (case / "0").iterdir()) == ["left", "right"]


def test_restore_0_dir_raises_without_0_orig_region(case: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no 0.orig/solid"):
        _restore_step(regions=["solid"]).initializer({})


def test_restore_0_dir_copies_0_orig_itself_for_region0(case: Path) -> None:
    # the default region keeps its fields in 0/, not 0/region0/
    _restore_step(regions=["region0"]).initializer({})

    assert sorted(path.name for path in (case / "0").iterdir()) == ["left", "right"]
