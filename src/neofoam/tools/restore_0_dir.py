# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""restore0Dir tool: copy ``0.orig`` to ``0``, as OpenFOAM's ``restore0Dir``.

After splitMeshRegions it copies ``0.orig/<region>`` to ``0/<region>`` for every
region the split wrote, or for the ``regions`` listed; else the whole ``0.orig`` to
``0``. As OpenFOAM's, a ``0/<region>`` (or ``0``) already there is removed first, so
what it held is gone: the fields splitMeshRegions wrote there, and any edit. The tool
works on files: it hands no mesh on (``produces_mesh=False``). Paths are relative to
the working directory, like every tool's dict file.
"""

import shutil
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel

from neofoam.framework.initialization import InitStep
from neofoam.framework.tools import Tool
from neofoam.io import region_path

from .registry import register_tool
from .split_mesh_regions import regions_of

ORIGINAL = Path("0.orig")
START = Path("0")


class Restore0DirStep(BaseModel):
    """Copy ``0.orig`` to ``0``, per region after splitMeshRegions."""

    tool: Literal["restore0Dir"]
    regions: Optional[list[str]] = None


restore0DirTool = Tool("restore0Dir", produces_mesh=False)


def _restore(source: Path, target: Path) -> None:
    """Replace ``target`` by a copy of ``source``."""
    if not source.is_dir():
        raise FileNotFoundError(f"preprocess.restore0Dir: no {source} to restore {target} from")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)


@restore0DirTool.build
def _build_restore(cfg: Restore0DirStep) -> list[InitStep]:
    def run(ctx: dict[str, Any]) -> None:
        regions = regions_of(cfg.regions, ctx.get("_prev_mesh"))
        if regions is None:
            _restore(ORIGINAL, START)
            return
        for region in regions:
            _restore(region_path(ORIGINAL, region), region_path(START, region))

    return [InitStep(name="preprocess.restore0Dir", initializer=run)]


register_tool(restore0DirTool)
