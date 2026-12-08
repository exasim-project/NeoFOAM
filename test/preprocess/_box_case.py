# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The setFields box: ``cases/box``'s declarations on a meshed 4x4x1 unit box with wrong fields."""

from pathlib import Path

from neofoam.fields.bc import NoSlipBC, ZeroGradientBC
from neofoam.tooling.casebuild import ALL_PATCHES, Dim, block_mesh, box, field, from_template

#: A unit box cut into 4x4x1 cells (cell centres at x = 0.125/0.375/0.625/0.875), meshed,
#: whose ``0/`` holds deliberately *wrong* uniform values (``alpha.water`` 0.5, ``U``
#: ``(9 9 9)``) for its ``system/setFields.yaml`` to overwrite.
SET_FIELDS_BOX = (
    from_template(Path(__file__).parent / "cases" / "box")
    | block_mesh(box(n=(4, 4, 1), dims=(1.0, 1.0, 1.0)))
    | field("alpha.water", dimensions=Dim.NONE, internal=0.5, bc={ALL_PATCHES: ZeroGradientBC()})
    | field("U", dimensions=Dim.VELOCITY, internal=(9.0, 9.0, 9.0), bc={ALL_PATCHES: NoSlipBC()})
)
