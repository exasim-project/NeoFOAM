# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""surfaceTransformPoints tool: every STL of a directory scaled into another (real binding).

``cases/surfaces/geometry`` holds two one-triangle ASCII STLs in mm. The written STLs
are compared vertex by vertex at 1e-6 of their extent (0.02 m and 0.04 m), well above the
single-precision round-off of an STL file.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _compare import assert_close

from neofoam.framework.tools import ToolRuntime
from neofoam.tooling.casebuild import from_template
from neofoam.tools.surface_transform_points import (
    SurfaceTransformPointsStep,
    surfaceTransformPointsTool,
)

CASE = Path(__file__).parent / "cases" / "surfaces"
SCALED = {
    "fin.stl": [[0, 0, 0], [0.01, 0, 0], [0, 0.02, 0]],
    "plate.stl": [[0.005, 0, 0], [0.005, 0.03, 0], [0.005, 0, 0.04]],
}
#: Fraction of the surface's extent.
TOL = 1e-6


def _vertices(stl: Path) -> Any:
    """The vertices of an ASCII STL, in file order."""
    rows = [line.split()[1:] for line in stl.read_text().splitlines() if "vertex" in line]
    return np.array(rows, dtype=float)


def _transform_step(entry: dict[str, Any]) -> Any:
    cfg = SurfaceTransformPointsStep.model_validate({"tool": "surfaceTransformPoints", **entry})
    runtime = ToolRuntime(
        spec=surfaceTransformPointsTool, name="preprocess.surfaceTransformPoints", config=cfg
    )
    return runtime.run_build()[0]


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of ``cases/surfaces`` as the working directory, as the tools run."""
    case = from_template(CASE).build_at(tmp_path / "case").path
    monkeypatch.chdir(case)
    return case


def test_surface_transform_points_scales_every_stl(case: Path) -> None:
    step = _transform_step({"scale": 0.001, "surfaces": {"from": "geometry", "to": "triSurface"}})

    step.initializer({})

    for name, expected in SCALED.items():
        assert_close(_vertices(case / "triSurface" / name), np.array(expected), TOL, name)


def test_surface_transform_points_raises_without_stl(case: Path) -> None:
    step = _transform_step({"scale": 0.001, "surfaces": {"from": "triSurface", "to": "out"}})

    with pytest.raises(FileNotFoundError, match="no \\*.stl in triSurface"):
        step.initializer({})
