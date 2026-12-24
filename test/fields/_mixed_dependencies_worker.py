# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A field created after T supplies the current flux to its configured patch."""

import gc
import os
import sys
from typing import Literal

import neon
import pybFoam as foam
import pytest
from pydantic import BaseModel, field_validator

from neofoam import FieldUpdates, Model, Solver
from neofoam import neofoam_bindings as bindings
from neofoam.fields.boundary import Mixed, MixedBoundaryCondition
from neofoam.fields.mixed import update_boundaries
from neofoam.framework.context import Context
from neofoam.framework.initialization import lazy
from neofoam.framework.initialization.execution import execute_initialization
from neofoam.framework.operations import Operations, StepBuilder
from neofoam.framework.solver.runtime import SolverRuntime
from neofoam.io.dictfile import DictFile


@MixedBoundaryCondition.register
class FluxBlend(BaseModel):
    model_type: Literal["testFluxBlend"]

    inletTemperature: float
    outletTemperature: float
    inletFlux: float
    faceWeights: list[float]

    @field_validator("faceWeights", mode="before")
    @classmethod
    def read_weights(cls, text: str) -> list[float]:
        return [float(token) for token in text.removeprefix("(").removesuffix(")").split()]

    def evaluate(self, *, phi: neon.ScalarSurfaceField) -> Mixed:
        inflow = neon.equal(phi.boundary_data_value(), self.inletFlux)
        target = self.inletTemperature if inflow else self.outletTemperature
        return Mixed(target, 0.0, self.faceWeights)


def run(backend: str, scenario: str) -> None:
    args = foam.argList(["mixedDependencies"])
    time = foam.Time(args)
    runtime = bindings.create_adapter_run_time(time, os.getenv("NEON_TEST_EXECUTOR", "Serial"))

    properties = DictFile("constant/transportProperties")
    reverse_value = properties.get[float]("reverseFlux")
    spec = Solver("temperatureTransport")
    transport = Model("transport")

    temperature_type = foam.volScalarField if backend == "pybFoam" else neon.ScalarVolumeField
    spec.fields.register("T", field_type=temperature_type, depends_on=["mesh"])
    if scenario != "missing_flux":
        transport.fields.register(
            "phi", field_type=neon.ScalarSurfaceField, depends_on=["fields.T"]
        )
    if scenario == "replacement":
        transport.fields.register(
            "nextPhi", field_type=neon.ScalarSurfaceField, depends_on=["fields.T"]
        )

    @spec.initializer
    def initialize() -> Context:
        return execute_initialization(
            [
                lazy("_neon_runtime", lambda _: runtime),
                lazy("mesh", lambda _: runtime.mesh),
                *spec.fields,
                *transport.fields,
            ]
        )

    @spec.operation()
    def reverse_flux(ctx: Context) -> None:
        phi: neon.ScalarSurfaceField = ctx.fields["phi"]
        neon.fill(phi.boundary_data_value(), reverse_value)

    @spec.operation()
    def rebuild_flux(ctx: Context) -> FieldUpdates:
        return FieldUpdates({"phi": ctx.fields["nextPhi"]})

    @spec.operation()
    def correct_temperature(ctx: Context) -> None:
        update_boundaries(ctx, "T")

    @spec.execution_graph_step
    def graph(self: SolverRuntime) -> tuple[StepBuilder, Operations]:
        steps = StepBuilder()
        ops = self.operations
        if scenario in ("in_place", "replacement"):
            steps.step(ops["reverse_flux"])
        if scenario == "replacement":
            steps.step(ops["rebuild_flux"])
        steps.step(ops["correct_temperature"])
        return steps, Operations()

    solver = spec.instantiate()
    if scenario == "missing_flux":
        with pytest.raises(ValueError, match=r"T.*xMin.*phi"):
            solver.initialize()
        return

    ctx = solver.initialize()
    initial_flux = ctx.fields["phi"]
    solver.resolve_operations(ctx).run(ctx)

    if scenario == "replacement":
        assert ctx.fields["phi"] is not initial_flux
    else:
        assert ctx.fields["phi"] is initial_flux
    if scenario in ("in_place", "replacement"):
        assert neon.equal(initial_flux.boundary_data_value(), 1.0)

    expected = [320, 310, 300, 310] if scenario == "in_place" else [340, 320, 300, 320]
    temperature = ctx.fields["T"]
    if backend == "pybFoam":
        assert list(temperature["xMin"]) == expected
    else:
        reference = neon.ScalarVector(runtime.executor, expected + [300] * 20)
        assert neon.equal(temperature.boundary_data_value(), reference), expected


if __name__ == "__main__":
    neon.initialize(["mixedDependencies"])
    try:
        run(sys.argv[1], sys.argv[2])
    finally:
        # The solver spec and its initializer refer to each other and keep the fields alive.
        gc.collect()
        neon.finalize()
