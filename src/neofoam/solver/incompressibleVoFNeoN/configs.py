# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Solver-core configs of incompressibleVoFNeoN that incompressibleVoF does not have."""

from typing import Any

from pydantic import ConfigDict

from neofoam.io import OF, BaseConfig, IOStrategy

__all__ = ["FrameAccelerationConfig"]


@IOStrategy(OF("constant/frameAcceleration"))
class FrameAccelerationConfig(BaseConfig):
    """``constant/frameAcceleration``: the acceleration a(t) of the frame the mesh moves with.

    Author it for a tank in a non-inertial frame, e.g. a braking road tanker: the fluid sees
    g - a(t). Without the file gravity is constant. ``acceleration`` is an OpenFOAM
    ``Function1<vector>`` in the inertial frame (``constant (-4.9 0 0)``, a ``table``, ...),
    which OpenFOAM reads, so it stays free-form here.

    Example::

        FrameAccelerationConfig.load(case_dir=case).acceleration
    """

    model_config = ConfigDict(extra="allow")

    acceleration: Any
