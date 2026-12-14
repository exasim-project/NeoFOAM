# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for the meshing strategies: ``block_mesh`` (of a ``box``), ``snappy_hex_mesh``.

Each runs a real in-process mesh via the reused ``neofoam.tools`` mesh tools (pybFoam is
a hard dep — no skip). Point counts are exact for structured block meshes
(``(nx+1)(ny+1)(nz+1)``), so those are the assertions; snappy is proven by refinement
(more points than the background mesh). Committed cases are staged into ``tmp_path``; the
snappy case is the cavity's controlDict, fvSchemes and fvSolution with its own
``blockMeshDict`` and ``snappyHexMeshDict`` laid over them. A box's patches are read back
from the mesh through pybFoam, in the order OpenFOAM holds them.
"""

from pathlib import Path
from typing import Any

import pybFoam as pyf
import pytest

from neofoam.tooling.casebuild import (
    SIDES,
    BoxMesh,
    Patch,
    block_mesh,
    box,
    copy,
    empty,
    from_template,
    snappy_hex_mesh,
)

CASES = Path(__file__).parent / "cases"
CAVITY = CASES / "cavity"
SNAPPY = empty() | copy(CAVITY / "system", "system") | copy(CASES / "snappy", ".")


def _n_points(case_path: Path) -> int:
    """Read the point count from ``constant/polyMesh/points`` (first bare-integer line)."""
    for line in (case_path / "constant" / "polyMesh" / "points").read_text().splitlines():
        stripped = line.strip()
        if stripped.isdigit():
            return int(stripped)
    raise AssertionError("no point count in points file")


def _patches(case_path: Path) -> list[tuple[str, str]]:
    """The mesh's patches as ``(name, type)``, in the order of ``constant/polyMesh/boundary``."""
    run_time = pyf.Time(str(case_path.parent), case_path.name)
    patches = pyf.fvMesh(run_time).boundaryMesh()
    return [(str(patches[i].name()), str(patches[i].type())) for i in range(len(patches))]


def test_block_mesh_generates_polymesh_from_committed_dict(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh()).build_at(tmp_path / "c")
    assert (case.path / "constant" / "polyMesh" / "points").is_file()
    assert _n_points(case.path) == (3 + 1) * (3 + 1) * (1 + 1)  # committed 3x3x1 dict


def test_box_synthesizes_dict_at_requested_resolution(tmp_path: Path) -> None:
    # box overwrites the committed 3x3x1 blockMeshDict with a 5x5x1 one.
    case = (from_template(CAVITY) | block_mesh(box(n=(5, 5, 1), dims=(0.1, 0.1, 0.1)))).build_at(
        tmp_path / "c"
    )
    assert _n_points(case.path) == (5 + 1) * (5 + 1) * (1 + 1)  # 72, not the committed 32


def test_block_mesh_of_a_box_writes_the_dict_and_meshes_it(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh(box(n=(10, 1, 1), dims=(1, 0.1, 0.1)))).build_at(
        tmp_path / "c"
    )
    assert "(10 1 1)" in (case.path / "system" / "blockMeshDict").read_text()
    assert _n_points(case.path) == (10 + 1) * (1 + 1) * (1 + 1)


def test_block_mesh_of_a_box_replaces_the_templates_dict(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh(box(n=(4, 2, 1), dims=(0.1, 0.1, 0.1)))).build_at(
        tmp_path / "c"
    )
    written = (case.path / "system" / "blockMeshDict").read_text()
    assert written == box(n=(4, 2, 1), dims=(0.1, 0.1, 0.1)).render()
    assert written != (CAVITY / "system" / "blockMeshDict").read_text()


def test_box_is_a_value_not_a_step() -> None:
    # A value with no case to write to: only block_mesh or write writes its dict.
    mesh = box(n=(5, 5, 1), dims=(0.1, 0.1, 0.1))
    assert isinstance(mesh, BoxMesh)
    assert not callable(mesh)


def test_snappy_refines_the_background_mesh(tmp_path: Path) -> None:
    background = (SNAPPY | block_mesh()).build_at(tmp_path / "bg")
    refined = (SNAPPY | block_mesh() | snappy_hex_mesh()).build_at(tmp_path / "snap")
    assert _n_points(refined.path) > _n_points(background.path)


def test_box_default_patches_are_walls_and_front_and_back(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh(box(n=(4, 4, 1), dims=(0.1, 0.1, 0.1)))).build_at(
        tmp_path / "c"
    )
    assert _patches(case.path) == [("walls", "wall"), ("frontAndBack", "empty")]


@pytest.mark.parametrize(
    ("patches", "expected"),
    [
        (
            {
                "inlet": Patch("xMin"),
                "outlet": Patch("xMax"),
                "walls": Patch("yMin", "yMax", type="wall"),
                "frontAndBack": Patch("zMin", "zMax", type="empty"),
            },
            [("inlet", "patch"), ("outlet", "patch"), ("walls", "wall"), ("frontAndBack", "empty")],
        ),
        (
            {
                "frontAndBack": Patch("zMin", "zMax", type="empty"),
                "walls": Patch("yMin", "yMax", type="wall"),
                "outlet": Patch("xMax"),
                "inlet": Patch("xMin"),
            },
            [("frontAndBack", "empty"), ("walls", "wall"), ("outlet", "patch"), ("inlet", "patch")],
        ),
    ],
    ids=["inlet_first", "front_and_back_first"],
)
def test_box_patches_are_named_typed_and_ordered_as_given(
    tmp_path: Path, patches: dict[str, Any], expected: list[tuple[str, str]]
) -> None:
    mesh = box(n=(20, 4, 1), dims=(1.0, 0.2, 0.1), patches=patches)
    case = (from_template(CAVITY) | block_mesh(mesh)).build_at(tmp_path / "c")
    assert _patches(case.path) == expected


def test_box_sides_gives_each_side_its_own_patch(tmp_path: Path) -> None:
    case = (
        from_template(CAVITY) | block_mesh(box(n=(4, 4, 4), dims=(0.1, 0.1, 0.1), patches=SIDES))
    ).build_at(tmp_path / "c")
    expected = [(side, "patch") for side in ("xMin", "xMax", "yMin", "yMax", "zMin", "zMax")]
    assert _patches(case.path) == expected


@pytest.mark.parametrize(
    ("patches", "message"),
    [
        ({"sides": Patch("xMin", "xMax", "yMin", "yMax", "zMin")}, r"zMax.*no patch"),
        (
            {"a": Patch("xMin", "xMax", "yMin"), "b": Patch("yMin", "yMax", "zMin", "zMax")},
            r"yMin.*more than one patch",
        ),
    ],
    ids=["missing_side", "side_used_twice"],
)
def test_box_patches_must_use_every_side_once(patches: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        box(n=(4, 4, 4), dims=(0.1, 0.1, 0.1), patches=patches)
