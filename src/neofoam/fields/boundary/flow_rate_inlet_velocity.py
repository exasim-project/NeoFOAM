# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's ``flowRateInletVelocity``."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from neofoam.fields.boundary.condition import MixedBoundaryCondition, Value
from neofoam.fields.boundary.patch import BoundaryPatch
from neofoam.fields.boundary.source import Source


@MixedBoundaryCondition.register
class FlowRateInletVelocity(BaseModel):
    """Uniform normal inflow with the given ``volumetricFlowRate`` or ``massFlowRate``.

    Use it on inlets with a known flow rate. A mass flow rate takes the density from the field
    ``rho``, or from the entry ``rhoInlet`` if there is none. ``extrapolateProfile`` is not
    supported.

    Example::

        inlet { type mixed; bc_type flowRateInletVelocity; volumetricFlowRate 2.0; }
    """

    model_type: Literal["flowRateInletVelocity"]
    volumetric_flow_rate: Optional[Source[float]] = Field(None, alias="volumetricFlowRate")
    mass_flow_rate: Optional[Source[float]] = Field(None, alias="massFlowRate")
    rho_inlet: Optional[float] = Field(None, alias="rhoInlet")
    extrapolate_profile: Literal["false", "no", "off"] = Field("false", alias="extrapolateProfile")

    @model_validator(mode="after")
    def one_flow_rate(self) -> "FlowRateInletVelocity":
        if (self.volumetric_flow_rate is None) == (self.mass_flow_rate is None):
            raise ValueError("give either volumetricFlowRate or massFlowRate")
        return self

    def evaluate(self, *, patch: BoundaryPatch, rho: Any = None) -> Value:
        flow_rate = self.volumetric_flow_rate or self.mass_flow_rate
        assert flow_rate is not None  # guaranteed by the validator
        weighted_area = patch.sum(self._density(patch, rho) * patch.area)
        return Value(patch.normal * (-flow_rate(patch) / weighted_area))

    def _density(self, patch: BoundaryPatch, rho: Any) -> Any:
        """The factor from volume to the given flow rate."""
        if self.volumetric_flow_rate is not None:
            return 1.0
        if rho is not None:
            return patch.values(rho)
        if self.rho_inlet is None:
            raise ValueError(f"{patch.name}: massFlowRate needs the field rho or rhoInlet")
        return self.rho_inlet
