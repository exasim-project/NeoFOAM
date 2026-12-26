# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""checkMesh tool: validate the prior mesh in-process and optionally fail the run.

The ``@build`` initializer resolves the prior mesh from the live ``ctx`` at call time
(never captured in a long-lived closure — that would create a mesh-bound reference cycle
that segfaults across in-process runs). ``checkMesh`` is a module global so tests can
monkeypatch it without building a mesh. checkMesh only validates; on success it passes
the prior mesh straight through so the pipeline treats it like any mesh-advancing step.
After splitMeshRegions, or with ``regions`` listed, it checks each of those mesh regions
instead, read from disk.
"""

from typing import Any, Literal, Optional

import pybFoam as pyf
from pybFoam.meshing import checkMesh
from pydantic import BaseModel

from neofoam.framework.initialization import InitStep, InitStepExecutionError
from neofoam.framework.tools import Tool

from .registry import register_tool
from .split_mesh_regions import regions_of


class CheckMeshStep(BaseModel):
    """Validate the prior mesh; optionally fail the run on errors."""

    tool: Literal["checkMesh"]
    all_topology: bool = False
    all_geometry: bool = False
    check_quality: bool = False
    fail_on_error: bool = True
    regions: Optional[list[str]] = None
    """The mesh regions to check; default: those splitMeshRegions wrote, else the mesh."""


checkMeshTool = Tool("checkMesh")


def _check(mesh: Any, cfg: CheckMeshStep, what: str = "mesh") -> None:
    """Check ``mesh``; raise ``InitStepExecutionError`` if it fails and that fails the run."""
    try:
        stats = checkMesh(
            mesh,
            all_topology=cfg.all_topology,
            all_geometry=cfg.all_geometry,
            check_quality=cfg.check_quality,
        )
    except (ValueError, TypeError):
        raise
    except Exception as exc:  # binding-level failure
        raise InitStepExecutionError("preprocess.checkMesh", [], exc) from exc
    if cfg.fail_on_error and not stats["passed"]:
        raise InitStepExecutionError(
            "preprocess.checkMesh",
            [],
            RuntimeError(f"{what} check failed: {stats['total_errors']} error(s)"),
        )


@checkMeshTool.build
def _build_check(cfg: CheckMeshStep) -> list[InitStep]:
    def run(ctx: dict[str, Any]) -> Any:
        regions = regions_of(cfg.regions, ctx.get("_prev_mesh"))
        if regions is None:
            mesh = ctx["_prev_mesh"]
            _check(mesh, cfg)
            # checkMesh only validates; pass the mesh straight through so the
            # pipeline treats this like any other mesh-advancing step.
            return mesh
        for region in regions:
            _check(pyf.createMesh(ctx["_foam_time"], region=region), cfg, f"region {region} mesh")
        return ctx.get("_prev_mesh")

    return [InitStep(name="preprocess.checkMesh", initializer=run)]


register_tool(checkMeshTool)
