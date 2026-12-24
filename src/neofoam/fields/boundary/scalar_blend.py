# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-face blend towards a scalar model."""

from typing import Annotated, Literal

from pydantic import BaseModel, field_serializer, field_validator

from neofoam.fields.boundary.condition import Mixed, MixedBoundaryCondition


@MixedBoundaryCondition.register
class ScalarBlend(BaseModel):
    """Per-face blend between the live scalar model ``targetModel`` and a fixed gradient.

    Example::

        wall { type mixed; bc_type scalarBlend; targetModel wallTemperature; faceWeights (1 0.5); }
    """

    model_type: Literal["scalarBlend"]
    gradient: float = 0.0
    faceWeights: list[float]

    @field_validator("faceWeights", mode="before")
    @classmethod
    def read_weights(cls, text: str) -> list[float]:
        return [float(token) for token in text.strip("() ").split()]

    @field_serializer("faceWeights")
    def write_weights(self, values: list[float]) -> str:
        return "(" + " ".join(map(str, values)) + ")"

    def evaluate(self, *, targetModel: Annotated[float, "models"]) -> Mixed:
        return Mixed(targetModel, self.gradient, self.faceWeights)
