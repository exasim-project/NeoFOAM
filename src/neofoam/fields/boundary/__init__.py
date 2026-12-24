# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Boundary conditions written in Python; importing the package registers the built-in ones."""

from neofoam.fields.boundary.condition import Gradient, Mixed, MixedBoundaryCondition, Value
from neofoam.fields.boundary.fixed_gradients import FixedGradient, ZeroGradient
from neofoam.fields.boundary.fixed_values import FixedMean, FixedValue, NoSlip, UniformFixedValue
from neofoam.fields.boundary.flow_rate_inlet_velocity import FlowRateInletVelocity
from neofoam.fields.boundary.inlet_outlet import InletOutlet
from neofoam.fields.boundary.outlet_inlet import OutletInlet
from neofoam.fields.boundary.patch import BoundaryPatch, inflow, mag_sqr
from neofoam.fields.boundary.pressure_inlet_velocity import PressureInletVelocity
from neofoam.fields.boundary.scalar_blend import ScalarBlend
from neofoam.fields.boundary.source import Source, T, Vec3
from neofoam.fields.boundary.total_pressure import TotalPressure

__all__ = [
    "BoundaryPatch",
    "FixedGradient",
    "FixedMean",
    "FixedValue",
    "FlowRateInletVelocity",
    "Gradient",
    "InletOutlet",
    "Mixed",
    "MixedBoundaryCondition",
    "NoSlip",
    "OutletInlet",
    "PressureInletVelocity",
    "ScalarBlend",
    "Source",
    "T",
    "TotalPressure",
    "UniformFixedValue",
    "Value",
    "Vec3",
    "ZeroGradient",
    "inflow",
    "mag_sqr",
]
