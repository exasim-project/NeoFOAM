# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""surfaceTransformPoints tool: scale every STL surface of a directory into another.

As ``surfaceTransformPoints -scale`` on each ``*.stl`` of ``surfaces.from``, written
under its own name to ``surfaces.to``. The tool works on files: it takes no mesh and
hands none on (``produces_mesh=False``), so the mesh tool that reads the scaled
surfaces lists it in ``depends_on`` beside the tool its mesh comes from. The paths are
relative to the working directory, like every tool's dict file. ``scale_surface`` is a
module global so tests can monkeypatch it.
"""

from pathlib import Path
from typing import Any, Literal, Union

from pybFoam.meshing import scale_surface
from pydantic import BaseModel, Field

from neofoam.framework.initialization import InitStep
from neofoam.framework.tools import Tool

from .registry import register_tool


class SurfaceDirectories(BaseModel):
    """Where the surfaces are read (``from``) and where their scaled copies go (``to``)."""

    source: str = Field(alias="from")
    target: str = Field(alias="to")


class SurfaceTransformPointsStep(BaseModel):
    """Scale every ``*.stl`` of ``surfaces.from`` into ``surfaces.to``."""

    tool: Literal["surfaceTransformPoints"]
    scale: Union[float, tuple[float, float, float]]
    surfaces: SurfaceDirectories


surfaceTransformPointsTool = Tool("surfaceTransformPoints", produces_mesh=False)


@surfaceTransformPointsTool.build
def _build_transform(cfg: SurfaceTransformPointsStep) -> list[InitStep]:
    def run(_ctx: dict[str, Any]) -> None:
        source, target = Path(cfg.surfaces.source), Path(cfg.surfaces.target)
        surfaces = sorted(source.glob("*.stl"))
        if not surfaces:
            raise FileNotFoundError(f"preprocess.surfaceTransformPoints: no *.stl in {source}")
        scale = cfg.scale if isinstance(cfg.scale, float) else list(cfg.scale)
        for surface in surfaces:
            scale_surface(str(surface), str(target / surface.name), scale)

    return [InitStep(name="preprocess.surfaceTransformPoints", initializer=run)]


register_tool(surfaceTransformPointsTool)
