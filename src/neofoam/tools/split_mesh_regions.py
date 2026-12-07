# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""splitMeshRegions tool: split the prior mesh into one mesh region per cellZone.

As ``splitMeshRegions -cellZonesOnly -overwrite``: each region's mesh goes to
``constant/<zone>/polyMesh`` and its fields to ``0/<zone>/``. The prior mesh is split
as it is in memory (e.g. the one snappyHexMesh left), so it is not read back from
disk. The tool hands the tools after it a :class:`MeshRegions` instead of a mesh,
so checkMesh and restore0Dir run on every region it wrote (:func:`regions_of`).
``split_mesh_regions`` is a module global so tests can monkeypatch it.
"""

from typing import Any, Literal, Optional

from pybFoam.meshing import split_mesh_regions
from pydantic import BaseModel

from neofoam.framework.initialization import InitStep
from neofoam.framework.tools import MeshRegions, Tool

from .registry import register_tool

# MeshRegions lives in the framework (the tool graph refuses it as a solver's mesh)
__all__ = ["MeshRegions", "SplitMeshRegionsStep", "regions_of", "splitMeshRegionsTool"]


def regions_of(listed: Optional[list[str]], prior: Any) -> Optional[list[str]]:
    """The regions a per-region tool runs on: ``listed``, else those split before it.

    ``None`` when neither: the tool runs on the case's single mesh, as before.
    """
    if listed is not None:
        return listed
    if isinstance(prior, MeshRegions):
        return list(prior.names)
    return None


class SplitMeshRegionsStep(BaseModel):
    """Split the prior mesh by its cellZones into ``constant/<zone>/polyMesh``."""

    tool: Literal["splitMeshRegions"]
    interfaces: Literal["mappedWall", "wall"] = "mappedWall"
    """The type of the ``<a>_to_<b>`` patches between two regions."""


splitMeshRegionsTool = Tool("splitMeshRegions", consumes_mesh=True)


@splitMeshRegionsTool.build
def _build_split(cfg: SplitMeshRegionsStep) -> list[InitStep]:
    def run(ctx: dict[str, Any]) -> MeshRegions:
        regions = split_mesh_regions(
            ctx["_prev_mesh"], overwrite=True, interface_patch_type=cfg.interfaces
        )
        if not regions:
            raise ValueError(
                "preprocess.splitMeshRegions: the mesh has a single cellZone, nothing to split"
            )
        return MeshRegions(names=tuple(str(region["name"]) for region in regions))

    return [InitStep(name="preprocess.splitMeshRegions", initializer=run)]


register_tool(splitMeshRegionsTool)
