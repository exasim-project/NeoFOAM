# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The frame acceleration a(t) of a moving tank, as ``constant/frameAcceleration`` holds it."""

from typing import Any

from pydantic import ConfigDict

from neofoam.io import OF, BaseConfig, IOStrategy

__all__ = ["FrameAccelerationConfig"]


@IOStrategy(OF("constant/frameAcceleration"))
class FrameAccelerationConfig(BaseConfig):
    """``constant/frameAcceleration``: the acceleration a(t) of the frame the mesh moves with.

    Author it for a tank in a non-inertial frame, e.g. a braking road tanker; without the
    file gravity is constant. ``acceleration`` is an OpenFOAM ``Function1<vector>`` in the
    inertial frame (``constant (-4.9 0 0)``, a ``table``, ...), evaluated by OpenFOAM itself
    (``nfb.FrameGravity``, which the PIMPLE model updates every time step), so it has no
    default and stays free-form here. The fluid sees g - a(t). A file that is there must
    read, or the run stops.

    Example::

        FrameAccelerationConfig.load(case_dir=case).acceleration
    """

    model_config = ConfigDict(extra="allow")

    acceleration: Any
