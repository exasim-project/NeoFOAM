# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Minimal mixed-patch solver. Hold the cells at 300 K and vary the wall target."""

from pathlib import Path

import neon
import pybFoam as foam

from neofoam.fields.mixed import boundary_steps, update_boundaries
from neofoam.framework.context import Context
from neofoam.framework.initialization import field, lazy, model
from neofoam.framework.initialization.execution import execute_initialization


def initialize(
    case: Path, mesh: foam.fvMesh, temperature: foam.volScalarField | neon.ScalarVolumeField
) -> Context:
    return execute_initialization(
        [
            lazy("mesh", lambda _: mesh),
            field("T", lambda _: temperature, depends_on=["mesh"]),
            model("target", lambda _: 340.0, depends_on=["fields.T"]),
            *boundary_steps(case / "0/T"),
        ]
    )


def step(ctx: Context, target: float) -> None:
    ctx.models["target"] = target
    update_boundaries(ctx, "T")
