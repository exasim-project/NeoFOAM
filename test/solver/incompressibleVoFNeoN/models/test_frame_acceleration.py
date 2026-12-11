# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``constant/frameAcceleration`` reads as the ``Function1`` OpenFOAM evaluates.

``cases/closedTank`` brakes with a ``table`` acceleration. Only the file is read, so no mesh
or NeoN runtime is needed; the gravity heads ``nfb.FrameGravity`` builds from it are
``test/operators/test_buoyancy_helpers``'s, the run ``test_closedTank_frame_acceleration``'s.
"""

from pathlib import Path

from neofoam.solver.incompressibleVoFNeoN.models.frame_acceleration import (
    FrameAccelerationConfig,
)

_CLOSED_TANK = Path(__file__).parents[1] / "cases" / "closedTank"


def test_frame_acceleration_config_reads_the_acceleration() -> None:
    config = FrameAccelerationConfig.load(case_dir=_CLOSED_TANK)

    assert config.acceleration == "table ( ( 0 ( 0 0 0 ) ) ( 0.0005 ( -3 0 0 ) ) ( 1 ( -3 0 0 ) ) )"
