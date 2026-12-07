# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for the ``field`` step and its ``set_regions`` values.

Every case is the laminar box template meshed as ``box(n=(4, 2, 1))``: 8 cells of
0.025 x 0.05 x 0.1 (cell ``i + 4 j`` is centred at ``(0.0125 + 0.025 i, 0.025 + 0.05 j,
0.05)``), patches ``walls`` and the ``empty`` ``frontAndBack``. The template's ``0/U``
still names its duct patches (``inlet``, ``outlet``, ``walls``), which shows an update
leaving the patches it does not name alone.

Internal values are read back through ``CaseDir.read_field`` (OpenFOAM, in-process)
and boundary entries through ``DictFile`` (a pybFoam dictionary). Field files are written
at OpenFOAM's default write precision of 6 digits, so the values are exact in 6 digits and
compared with ``rtol=1e-6``.
"""

from pathlib import Path

import numpy as np
import pytest
from _templates import LAMINAR_BOX
from numpy.testing import assert_allclose

from neofoam.fields.bc import FixedValueBC, ZeroGradientBC
from neofoam.io import DictFile
from neofoam.postprocess import Box, Sphere
from neofoam.tooling.casebuild import ALL_PATCHES, Dim, block_mesh, box, field, set_regions

MESHED = LAMINAR_BOX | block_mesh(box(n=(4, 2, 1)))


def _patch_type(path: Path, patch: str) -> str:
    return DictFile(path).get[str](("boundaryField", patch, "type"))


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


def test_field_before_meshing_raises(tmp_path: Path) -> None:
    pipeline = LAMINAR_BOX | field("U", internal=(1.0, 0.0, 0.0))
    with pytest.raises(FileNotFoundError, match=r"after block_mesh\(\)"):
        pipeline.build_at(tmp_path / "c")
