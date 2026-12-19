# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""An accelerating frame: gh/ghf of g - a(t) instead of gh.H's constant ones."""

from pathlib import Path
from typing import Annotated

import neofoam.neofoam_bindings as nfb
from neofoam.framework.initialization import InitStep, field, model
from neofoam.framework.model import Model, ModelRuntime

from ..configs import FrameAccelerationConfig

__all__ = ["frameAcceleration"]

frameAcceleration = Model("frameAcceleration").labeled("Accelerating frame")
frameAcceleration.config(FrameAccelerationConfig)


@frameAcceleration.detect
def detect_model() -> bool:
    """Active when the case has ``constant/frameAcceleration``."""
    return Path("constant/frameAcceleration").is_file()


@frameAcceleration.build
def build(self: ModelRuntime) -> list[InitStep]:
    """gh and ghf of the start time, in place of the PIMPLE model's."""
    return [
        model(
            "frame_gravity",
            lambda ctx: nfb.FrameGravity(ctx["_neon_runtime"]),
            depends_on=["_neon_runtime"],
        ),
        field(
            "gh",
            lambda ctx: ctx["models.frame_gravity"].gh,
            depends_on=["models.frame_gravity"],
            replaces=["fields.gh"],
        ),
        field(
            "ghf",
            lambda ctx: ctx["models.frame_gravity"].ghf,
            depends_on=["models.frame_gravity"],
            replaces=["fields.ghf"],
        ),
    ]


@frameAcceleration.operation()
def move_frame(
    frame_gravity: Annotated[nfb.FrameGravity, "models"],
    neon_runtime: Annotated[nfb.RunTime, "models"],
) -> None:
    """Move gh and ghf to the new time.

    Step it after ``increment_time`` and before ``continuity``, whose face force reads ghf.

    Example::

        time_builder.step(loop_ops["increment_time"])
        time_builder.step(pimple_ops["rotate_old_times"])
        time_builder.step(frame_ops["move_frame"])
    """
    frame_gravity.update(neon_runtime.t)
