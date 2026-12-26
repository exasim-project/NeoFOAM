# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A field port's access on NeoN: ``T`` read and written on a patch and on the cells.

Region ``right`` of the coupledBlocks tutorial, uncoupled (``UNCOUPLED_RIGHT``):
350 K inside, 300 K on ``outer`` (5 faces). NeoNFields writes the 5 faces of
``interface`` (``calculated``, as a written patch is) as fixed values and the 30
cells, then reads them back; the values pass through unchanged, so they compare
exactly. The access runs in a process of its own (``_helpers.run``).
"""

import numpy as np
import pytest
from _helpers import run
from _templates.heat import UNCOUPLED_RIGHT

from neofoam.framework.coupling import Cells, Patch
from neofoam.solver.heatConductionNeoN import heatConductionNeoN
from neofoam.solver.neon_runtime import NeoNFields
from solver.heatConductionNeoN._runs import build_meshed


def access_fields(mesh_region: str) -> dict[str, dict[str, list[float]]]:
    """What NeoNFields reads of T, before and after it writes a patch and the cells."""
    ctx = heatConductionNeoN.instantiate(
        argv=["heatConductionNeoN"], mesh_region=mesh_region
    ).initialize()
    fields = NeoNFields(ctx.models["neon_runtime"], ctx.fields)
    read = {
        "outer": fields.read("T", Patch("outer")).tolist(),
        "cells": fields.read("T", Cells()).tolist(),
    }
    fields.write("T", Patch("interface"), [301.0, 302.0, 303.0, 304.0, 305.0])
    fields.write("T", Cells(), np.arange(30.0))
    written = {
        "interface": fields.read("T", Patch("interface")).tolist(),
        "cells": fields.read("T", Cells()).tolist(),
    }
    return {"read": read, "written": written}


@pytest.fixture(scope="module")
def access(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, list[float]]]:
    case = build_meshed(UNCOUPLED_RIGHT, tmp_path_factory.mktemp("fields") / "case", "right")
    return run(case, access_fields, mesh_region="right")


def test_neon_field_access_reads_a_patch_and_the_cells(
    access: dict[str, dict[str, list[float]]],
) -> None:
    assert access["read"] == {"outer": [300.0] * 5, "cells": [350.0] * 30}


def test_neon_field_access_writes_a_patch_and_the_cells(
    access: dict[str, dict[str, list[float]]],
) -> None:
    assert access["written"] == {
        "interface": [301.0, 302.0, 303.0, 304.0, 305.0],
        "cells": [float(cell) for cell in range(30)],
    }
