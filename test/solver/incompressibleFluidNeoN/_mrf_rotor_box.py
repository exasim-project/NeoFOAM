# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``cases/mrf_rotor_box`` case the MRF tests share, its ``0/`` written by ``field()``."""

from pathlib import Path

from neofoam.fields.bc import FixedValueBC, ZeroGradientBC
from neofoam.tooling.casebuild import SIDES, Dim, field, from_template

#: The complete steady case: a uniform (1 2 3) velocity, fixed on every side, at rest pressure.
MRF_ROTOR_BOX = (
    from_template(Path(__file__).parent / "cases" / "mrf_rotor_box")
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc=dict.fromkeys(SIDES, ZeroGradientBC()),
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(1.0, 2.0, 3.0),
        bc=dict.fromkeys(SIDES, FixedValueBC(value=(1.0, 2.0, 3.0))),
    )
)
