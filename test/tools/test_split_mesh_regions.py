# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""splitMeshRegions tool: one mesh region per cellZone, from the mesh in memory.

The real binding splits the blockMesh of ``SPLIT_BLOCKS`` (two 4 x 3 blocks, the
cellZones ``left`` and ``right``) as blockMesh left it in memory. The tools after it
get a ``MeshRegions``, which :func:`regions_of` turns into the regions they run on.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pybFoam as pyf
import pytest
from _templates.regions import SPLIT_BLOCKS
from pybFoam.meshing import generate_blockmesh

from neofoam.framework.tools import ToolRuntime
from neofoam.tools.split_mesh_regions import (
    MeshRegions,
    SplitMeshRegionsStep,
    regions_of,
    splitMeshRegionsTool,
)


def _split_step(**entry: Any) -> Any:
    cfg = SplitMeshRegionsStep(tool="splitMeshRegions", **entry)
    runtime = ToolRuntime(spec=splitMeshRegionsTool, name="preprocess.splitMeshRegions", config=cfg)
    return runtime.run_build()[0]


def _patch_types(time: Any, region: str) -> dict[str, str]:
    boundary = pyf.createMesh(time, region=region).boundaryMesh()
    # by index: iterating the boundaryMesh yields base-class polyPatch copies
    patches = [boundary[i] for i in range(len(boundary))]
    return {str(patch.name()): str(patch.type()) for patch in patches}


@pytest.fixture
def block_meshed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, Any, Any]]:
    """``SPLIT_BLOCKS`` built as the working directory, its Time and its blockMesh."""
    case = SPLIT_BLOCKS.build_at(tmp_path / "case").path
    monkeypatch.chdir(case)
    arguments = pyf.argList(["preprocess"])
    time = pyf.Time(arguments)  # the Time refers to the arguments: both live for the test
    yield case, time, generate_blockmesh(time, pyf.dictionary.read("system/blockMeshDict"))


def test_split_mesh_regions_writes_a_region_per_cell_zone(
    block_meshed: tuple[Path, Any, Any],
) -> None:
    case, _time, mesh = block_meshed

    regions = _split_step(interfaces="wall").initializer({"_prev_mesh": mesh})

    assert regions == MeshRegions(names=("left", "right"))
    for region in regions.names:
        assert (case / "constant" / region / "polyMesh" / "faces").is_file()


def test_split_mesh_regions_interfaces_are_walls(block_meshed: tuple[Path, Any, Any]) -> None:
    _case, time, mesh = block_meshed

    _split_step(interfaces="wall").initializer({"_prev_mesh": mesh})

    assert _patch_types(time, "left")["left_to_right"] == "wall"
    assert _patch_types(time, "right")["right_to_left"] == "wall"


@pytest.mark.parametrize(
    ("listed", "prior", "expected"),
    [
        (None, MeshRegions(names=("left", "right")), ["left", "right"]),
        (["right"], MeshRegions(names=("left", "right")), ["right"]),
        (["solid"], object(), ["solid"]),
        (None, object(), None),
    ],
    ids=["split", "listed", "listed-without-split", "single-mesh"],
)
def test_regions_of_picks_the_regions_of_a_per_region_tool(
    listed: Any, prior: Any, expected: Any
) -> None:
    assert regions_of(listed, prior) == expected
