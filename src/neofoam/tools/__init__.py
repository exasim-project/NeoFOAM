# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""neofoam.tools — shared, solver-agnostic preprocessing tools.

Importing this package self-registers every built-in tool into the shared registry.
"""

from . import (  # noqa: F401  (populate registry)
    block_mesh,
    check_mesh,
    potential_foam,
    restore_0_dir,
    set_fields,
    snappy_hex_mesh,
    split_mesh_regions,
    surface_transform_points,
)
from .block_mesh import (
    Block,
    BlockMeshDictConfig,
    BlockMeshStep,
    BlockPatch,
    blockMeshTool,
)
from .check_mesh import CheckMeshStep, checkMeshTool
from .potential_foam import PotentialFoamStep, potentialFoamTool
from .registry import available_tools, register_tool
from .restore_0_dir import Restore0DirStep, restore0DirTool
from .set_fields import SetFieldsStep, setFieldsTool
from .snappy_hex_mesh import (
    SnappyHexMeshDictConfig,
    SnappyHexMeshStep,
    SnappySurface,
    snappyHexMeshTool,
)
from .split_mesh_regions import MeshRegions, SplitMeshRegionsStep, splitMeshRegionsTool
from .surface_transform_points import SurfaceTransformPointsStep, surfaceTransformPointsTool

__all__ = [
    "available_tools",
    "register_tool",
    "blockMeshTool",
    "snappyHexMeshTool",
    "checkMeshTool",
    "setFieldsTool",
    "surfaceTransformPointsTool",
    "splitMeshRegionsTool",
    "restore0DirTool",
    "potentialFoamTool",
    "BlockMeshStep",
    "SnappyHexMeshStep",
    "CheckMeshStep",
    "SetFieldsStep",
    "SurfaceTransformPointsStep",
    "SplitMeshRegionsStep",
    "Restore0DirStep",
    "PotentialFoamStep",
    "MeshRegions",
    "BlockMeshDictConfig",
    "SnappyHexMeshDictConfig",
    "Block",
    "BlockPatch",
    "SnappySurface",
]
