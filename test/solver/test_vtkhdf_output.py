# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``vtkhdf:`` block's ``precision`` and ``compression``, read from ``controlDict.yaml``.

The writer's handling of them is tested in NeoN (``neon.vtkhdf``); here only what the
solver output passes it: the defaults (float64, deflate level 1), a block that sets
both, and a precision the writer has not, refused when the block is read. Also the
file of a patch, named after the patch with ``.vtkhdf`` appended (a dot in the name is
kept), and that the module reads the block without importing NeoN's writer (a fresh
interpreter, since NeoN may be imported in this one already).
"""

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from neofoam.solver.vtkhdf_output import VtkHdfConfig, _block
from neofoam.tooling.casebuild import CaseDir, empty, write


def _case(vtkhdf: dict[str, object], tmp_path: Path) -> CaseDir:
    """A case whose ``system/controlDict.yaml`` holds the block ``vtkhdf``."""
    return (empty() | write("system/controlDict.yaml", {"vtkhdf": vtkhdf})).build_at(
        tmp_path / "case"
    )


@pytest.mark.parametrize(
    ("vtkhdf", "precision", "compression"),
    [
        pytest.param({}, "f64", 1, id="defaults"),
        pytest.param({"precision": "f32", "compression": 0}, "f32", 0, id="f32Uncompressed"),
    ],
)
def test_vtkhdf_config_reads_precision_and_compression(
    vtkhdf: dict[str, object], precision: str, compression: int, tmp_path: Path
) -> None:
    config = VtkHdfConfig.load(case_dir=_case(vtkhdf, tmp_path).path)

    assert (config.precision, config.compression) == (precision, compression), vtkhdf


def test_vtkhdf_config_refuses_an_unknown_precision(tmp_path: Path) -> None:
    case = _case({"precision": "f8"}, tmp_path)

    with pytest.raises(ValidationError, match="precision"):
        VtkHdfConfig.load(case_dir=case.path)


@pytest.mark.parametrize(
    ("assembly", "file"),
    [
        (("patches", "wall.a"), "patches/wall.a.vtkhdf"),
        (("patches", "wall.b"), "patches/wall.b.vtkhdf"),
        (("internalMesh",), "internalMesh.vtkhdf"),
    ],
)
def test_vtkhdf_block_file_keeps_the_patch_name(assembly: tuple[str, ...], file: str) -> None:
    assert _block(assembly).file == Path(file)


def test_vtkhdf_output_imports_without_neons_writer() -> None:
    script = "import sys, neofoam.solver.vtkhdf_output; print(sorted(m for m in sys.modules if m.startswith('neon.vtkhdf')))"  # noqa: E501

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"
