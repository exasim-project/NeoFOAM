# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for the ``field`` step and its ``set_regions`` values.

Every case is the laminar box template meshed as ``box(n=(4, 2, 1), dims=(0.1, 0.1, 0.1))``:
8 cells of 0.025 x 0.05 x 0.1 (cell ``i + 4 j`` is centred at ``(0.0125 + 0.025 i, 0.025 + 0.05 j,
0.05)``), patches ``walls`` and the ``empty`` ``frontAndBack``. The template's ``0/U``
still names its duct patches (``inlet``, ``outlet``, ``walls``), which shows an update
leaving the patches it does not name alone.

Internal values are read back through ``CaseDir.read_field`` (OpenFOAM, in-process)
and boundary entries through ``DictFile`` (a pybFoam dictionary). Field files are written
at the case's ``writePrecision``, the template's 6 digits, so the values are exact in 6 digits
and compared with ``rtol=1e-6``; with ``writePrecision 17`` a double round-trips exactly.
A field of constants, an array or named patches needs no mesh, so those cases skip ``block_mesh``.
The mesh has 10 internal faces, which a surface field's ``internal`` has one value each of;
they are ordered by owner cell, then neighbour (cell 0's face to cell 1 at x = 0.025 comes
before its face to cell 4 at x = 0.0125). A BC value from ``set_regions`` is checked on
``FLOORED``, a row of 4 cells whose ``floor`` patch has its 4 faces centred at x = 0.125,
0.375, 0.625 and 0.875, in that order.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _templates import LAMINAR_BOX
from numpy.testing import assert_allclose, assert_array_equal

from neofoam.fields.bc import CalculatedBC, FixedValueBC, ZeroGradientBC
from neofoam.io import DictFile
from neofoam.postprocess import Box, Sphere
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    SURFACE,
    Dim,
    Patch,
    block_mesh,
    box,
    empty,
    field,
    patch,
    set_regions,
)

MESHED = LAMINAR_BOX | block_mesh(box(n=(4, 2, 1), dims=(0.1, 0.1, 0.1)))

FLOORED = LAMINAR_BOX | block_mesh(
    box(
        n=(4, 1, 1),
        dims=(1.0, 0.1, 0.1),
        patches={
            "floor": Patch("yMin", type="wall"),
            "walls": Patch("xMin", "xMax", "yMax", type="wall"),
            "frontAndBack": Patch("zMin", "zMax", type="empty"),
        },
    )
)


def _patch_type(path: Path, patch: str) -> str:
    return DictFile(path).get[str](("boundaryField", patch, "type"))


def _patch_values(path: Path, patch: str) -> "np.ndarray[Any, Any]":
    """The numbers of a patch's ``nonuniform List<scalar> n(...)`` value."""
    text = DictFile(path).get[str](("boundaryField", patch, "value"))
    return np.array(text[text.index("(") + 1 : text.rindex(")")].split(), dtype=float)


def test_field_defines_a_new_scalar_field_with_a_uniform_value(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "T", dimensions=Dim.TEMPERATURE, internal=300.0, bc={ALL_PATCHES: ZeroGradientBC()}
    )
    case = pipeline.build_at(tmp_path / "c")
    assert_allclose(case.read_field("T", time="0"), np.full(8, 300.0), rtol=1e-6, err_msg="T")


def test_field_expands_all_patches_to_every_patch_of_the_mesh(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "T", dimensions=Dim.TEMPERATURE, internal=300.0, bc={ALL_PATCHES: ZeroGradientBC()}
    )
    case = pipeline.build_at(tmp_path / "c")
    # frontAndBack is empty: like OpenFOAM's ".*" key, ALL_PATCHES gives it its empty condition.
    assert _patch_type(case.path / "0" / "T", "walls") == "zeroGradient"
    assert _patch_type(case.path / "0" / "T", "frontAndBack") == "empty"


def test_field_without_dimensions_for_a_new_field_raises(tmp_path: Path) -> None:
    pipeline = MESHED | field("T", internal=300.0, bc={ALL_PATCHES: ZeroGradientBC()})
    with pytest.raises(ValueError, match="dimensions"):
        pipeline.build_at(tmp_path / "c")


def test_field_update_keeps_the_patches_it_does_not_name(tmp_path: Path) -> None:
    pipeline = MESHED | field("U", bc={"walls": FixedValueBC(value=(0.0, 0.0, 1.0))})
    case = pipeline.build_at(tmp_path / "c")
    u_file = case.path / "0" / "U"
    assert _patch_type(u_file, "walls") == "fixedValue"
    assert _patch_type(u_file, "inlet") == "fixedValue"
    assert _patch_type(u_file, "outlet") == "zeroGradient"


def test_field_named_patch_wins_over_all_patches(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={"walls": FixedValueBC(value=350.0), ALL_PATCHES: ZeroGradientBC()},
    )
    case = pipeline.build_at(tmp_path / "c")
    assert _patch_type(case.path / "0" / "T", "walls") == "fixedValue"


def test_field_internal_from_a_callable_of_the_mesh(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=lambda mesh: 1000.0 * np.asarray(mesh.C().internalField())[:, 0],
        bc={ALL_PATCHES: ZeroGradientBC()},
    )
    case = pipeline.build_at(tmp_path / "c")
    expected = [12.5, 37.5, 62.5, 87.5, 12.5, 37.5, 62.5, 87.5]
    assert_allclose(case.read_field("T", time="0"), expected, rtol=1e-6, err_msg="T = 1000 x")


def test_field_internal_from_an_array(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "T", dimensions=Dim.TEMPERATURE, internal=np.arange(8.0), bc={ALL_PATCHES: ZeroGradientBC()}
    )
    case = pipeline.build_at(tmp_path / "c")
    assert_allclose(case.read_field("T", time="0"), np.arange(8.0), rtol=1e-6, err_msg="T")


def test_field_internal_of_the_wrong_length_raises(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "T", dimensions=Dim.TEMPERATURE, internal=np.zeros(5), bc={ALL_PATCHES: ZeroGradientBC()}
    )
    with pytest.raises(ValueError, match=r"5 values.*8 cells"):
        pipeline.build_at(tmp_path / "c")


def test_set_regions_later_region_wins(tmp_path: Path) -> None:
    # The box holds the cells i = 0, 1; the sphere holds only cell 1 and is listed later.
    regions = set_regions(
        0.0,
        (Box(min=(0.0, 0.0, -1.0), max=(0.05, 0.1, 1.0)), 1.0),
        (Sphere(center=(0.0375, 0.025, 0.05), radius=0.01), 2.0),
    )
    pipeline = MESHED | field(
        "alpha.water", dimensions=Dim.NONE, internal=regions, bc={ALL_PATCHES: ZeroGradientBC()}
    )
    case = pipeline.build_at(tmp_path / "c")
    expected = [1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    assert_allclose(case.read_field("alpha.water", time="0"), expected, rtol=1e-6, err_msg="alpha")


def test_field_at_a_later_time_writes_its_time_folder(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(2.0, 0.0, 0.0),
        bc={ALL_PATCHES: FixedValueBC(value=(0.0, 0.0, 0.0))},
        time=0.5,
    )
    case = pipeline.build_at(tmp_path / "c")
    assert_allclose(case.read_field("U", time="0.5"), np.tile([2.0, 0.0, 0.0], (8, 1)), rtol=1e-6)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"internal": lambda mesh: np.zeros(8)}, "a callable needs the mesh"),
        ({"internal": 300.0, "bc": {ALL_PATCHES: ZeroGradientBC()}}, "ALL_PATCHES needs the mesh"),
        (
            {"internal": 300.0, "bc": {"inlet": FixedValueBC(value=set_regions(300.0))}},
            "set_regions needs the mesh",
        ),
    ],
    ids=["callable", "all_patches", "set_regions_bc"],
)
def test_field_before_meshing_raises_for_what_needs_the_mesh(
    tmp_path: Path, arguments: dict[str, Any], message: str
) -> None:
    pipeline = LAMINAR_BOX | field("T", dimensions=Dim.TEMPERATURE, **arguments)
    with pytest.raises(ValueError, match=rf"field\('T'\): {message}; put it after block_mesh\(\)"):
        pipeline.build_at(tmp_path / "c")


def test_field_of_constants_and_named_patches_needs_no_mesh(tmp_path: Path) -> None:
    pipeline = LAMINAR_BOX | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={"inlet": FixedValueBC(value=350.0), "outlet": ZeroGradientBC()},
    )
    case = pipeline.build_at(tmp_path / "c")
    t_file = DictFile(case.path / "0" / "T")
    assert not (case.path / "constant" / "polyMesh").exists()
    assert t_file.get[str]("internalField") == "uniform 300"
    assert t_file.get[str](("boundaryField", "inlet", "value")) == "uniform 350"
    assert _patch_type(case.path / "0" / "T", "outlet") == "zeroGradient"


def test_field_internal_array_without_a_mesh_is_written_as_given(tmp_path: Path) -> None:
    pipeline = empty() | field("T", dimensions=Dim.TEMPERATURE, internal=np.arange(3.0))
    case = pipeline.build_at(tmp_path / "c")
    internal = DictFile(case.path / "0" / "T").get[str]("internalField")
    assert internal == "nonuniform List<scalar> 3(0 1 2)"


def test_field_without_a_control_dict_writes_the_time_zero_folder(tmp_path: Path) -> None:
    pipeline = empty() | field(
        "T", dimensions=Dim.TEMPERATURE, internal=300.0, bc={"walls": ZeroGradientBC()}
    )
    case = pipeline.build_at(tmp_path / "c")
    assert DictFile(case.path / "0" / "T").get[str]("internalField") == "uniform 300"


def test_field_writes_at_the_write_precision_of_the_control_dict(tmp_path: Path) -> None:
    pipeline = (
        LAMINAR_BOX
        | patch("system/controlDict", writePrecision=17)
        | block_mesh(box(n=(4, 2, 1), dims=(0.1, 0.1, 0.1)))
        | field(
            "T",
            dimensions=Dim.TEMPERATURE,
            internal=np.arange(8.0) / 3.0,
            bc={ALL_PATCHES: ZeroGradientBC()},
        )
    )
    case = pipeline.build_at(tmp_path / "c")
    # 17 significant digits name every double exactly.
    assert_array_equal(case.read_field("T", time="0"), np.arange(8.0) / 3.0, err_msg="T")


@pytest.mark.parametrize(
    ("internal", "expected"),
    [
        (0.5, np.full(10, 0.5)),
        (
            lambda mesh: 1000.0 * np.asarray(mesh.Cf().internalField())[:, 0],
            [25.0, 12.5, 50.0, 37.5, 75.0, 62.5, 87.5, 25.0, 50.0, 75.0],
        ),
    ],
    ids=["uniform", "callable"],
)
def test_field_defines_a_surface_field(tmp_path: Path, internal: Any, expected: Any) -> None:
    pipeline = MESHED | field(
        "phi",
        kind=SURFACE,
        dimensions=Dim(length=3, time=-1),
        internal=internal,
        bc={ALL_PATCHES: CalculatedBC(value=0.0)},
    )
    case = pipeline.build_at(tmp_path / "c")
    assert_allclose(case.read_field("phi", time="0"), expected, rtol=1e-6, err_msg="phi")


def test_surface_field_internal_of_the_cell_count_raises(tmp_path: Path) -> None:
    pipeline = MESHED | field(
        "phi", kind=SURFACE, dimensions=Dim(length=3, time=-1), internal=np.zeros(8)
    )
    with pytest.raises(ValueError, match=r"8 values.*10 internal faces"):
        pipeline.build_at(tmp_path / "c")


def test_field_bc_naming_a_patch_the_mesh_lacks_raises(tmp_path: Path) -> None:
    pipeline = MESHED | field("U", bc={"wals": FixedValueBC(value=(0.0, 0.0, 0.0))})
    with pytest.raises(
        ValueError, match=r"field\('U'\): the mesh has no patch wals; its patches are walls, "
    ):
        pipeline.build_at(tmp_path / "c")


def test_field_bc_naming_a_patch_of_the_mesh_passes(tmp_path: Path) -> None:
    pipeline = MESHED | field("U", bc={"walls": FixedValueBC(value=(0.0, 0.0, 0.0))})
    case = pipeline.build_at(tmp_path / "c")
    assert _patch_type(case.path / "0" / "U", "walls") == "fixedValue"


def test_field_bc_on_an_unmeshed_case_skips_the_patch_check(tmp_path: Path) -> None:
    # C++ cases are meshed only when they run, so their patch names cannot be checked here.
    pipeline = LAMINAR_BOX | field("U", bc={"wals": FixedValueBC(value=(0.0, 0.0, 0.0))})
    case = pipeline.build_at(tmp_path / "c")
    assert _patch_type(case.path / "0" / "U", "wals") == "fixedValue"


def test_field_bc_value_from_set_regions_on_the_patch_faces(tmp_path: Path) -> None:
    # The box holds only the floor face centred at x = 0.375.
    hot_spot = set_regions(300.0, (Box(min=(0.25, -1.0, -1.0), max=(0.5, 1.0, 1.0)), 600.0))
    pipeline = FLOORED | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={ALL_PATCHES: ZeroGradientBC(), "floor": FixedValueBC(value=hot_spot)},
    )
    case = pipeline.build_at(tmp_path / "c")
    assert_allclose(
        _patch_values(case.path / "0" / "T", "floor"), [300.0, 600.0, 300.0, 300.0], rtol=1e-6
    )


def test_field_bc_value_of_another_callable_is_rejected() -> None:
    # BC values stay constants or set_regions: the BC model refuses any other callable.
    with pytest.raises(ValueError, match="value"):
        FixedValueBC(value=lambda mesh: np.zeros(4))
