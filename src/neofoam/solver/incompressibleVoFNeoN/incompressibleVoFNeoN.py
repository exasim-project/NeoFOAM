# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN: laminar interFoam on NeoN, surface tension, fixed or adaptive deltaT."""

from collections.abc import Callable
from typing import Annotated, Any, Optional

from pybFoam import Info

from neofoam import telemetry
from neofoam.foam.parallel import abort_parallel_run_on_uncaught_error
from neofoam.framework.context import Context
from neofoam.framework.initialization import Depends, StagedInitRunner
from neofoam.framework.model import ModelSpec
from neofoam.framework.operations import (
    IterativeOp,
    Operation,
    Operations,
    SequentialOp,
    StepBuilder,
)
from neofoam.framework.solver import Solver
from neofoam.framework.tools import PreprocessConfig
from neofoam.framework.types import OperationMetadata
from neofoam.neon_runtime import (
    NeoNControlConfig,
    ensure_neon_initialized,
    stdout_redirected_to,
)
from neofoam.postprocess import PostProcessConfig, postProcess
from neofoam.preprocess import SetFieldsConfig
from neofoam.solver.incompressibleFluid.configs import TelemetryDictConfig
from neofoam.solver.incompressibleFluid.incompressibleFluid import maybe_configure_telemetry
from neofoam.solver.incompressibleFluidNeoN.models.field_writer import fieldWriter
from neofoam.solver.incompressibleFluidNeoN.models.solution_loop import (
    SolutionLoopPredicate,
    solutionLoop,
)
from neofoam.solver.incompressibleVoF.configs import (
    ControlDictConfig,
    GravityConfig,
    TransportPropertiesConfig,
    TurbulencePropertiesConfig,
)
from neofoam.tools.block_mesh import BlockMeshDictConfig
from neofoam.tools.snappy_hex_mesh import SnappyHexMeshDictConfig

from .configs import FrameAccelerationConfig
from .create_fields import core_model, create_init
from .models.alpha_advection import advectionModelNeoN
from .models.frame_acceleration import frameAcceleration
from .models.pressure_velocity import PressureVelocityAlgorithmVoFNeoN
from .models.time_step import adaptiveTimeStepNeoN, report_courant_numbers

incompressibleVoFNeoN = Solver("incompressibleVoFNeoN")

# The case-authoring schema of incompressibleVoF, plus the NeoN executor key.
incompressibleVoFNeoN.config(ControlDictConfig)
incompressibleVoFNeoN.config(NeoNControlConfig)
incompressibleVoFNeoN.config(PreprocessConfig)
incompressibleVoFNeoN.config(BlockMeshDictConfig)
incompressibleVoFNeoN.config(SnappyHexMeshDictConfig)
incompressibleVoFNeoN.config(TransportPropertiesConfig)
incompressibleVoFNeoN.config(GravityConfig)
incompressibleVoFNeoN.config(TurbulencePropertiesConfig)
incompressibleVoFNeoN.config(SetFieldsConfig)
incompressibleVoFNeoN.config(TelemetryDictConfig)  # opt-in tracing (controlDict subdict)
# In-situ tables (system/postProcess.yaml); only the ``internal`` source works on NeoN
# fields (see doc/reference/postprocessing.rst).
incompressibleVoFNeoN.config(PostProcessConfig)
incompressibleVoFNeoN.config(FrameAccelerationConfig)  # optional file

incompressibleVoFNeoN.models(advectionModelNeoN, required=True)
incompressibleVoFNeoN.models(PressureVelocityAlgorithmVoFNeoN, required=True)


def _report_time_step(ctx: Context) -> None:
    """setDeltaT.H's ``deltaT = ...`` line, at full precision."""
    Info(f"deltaT = {ctx.models['solution_loop'].current_delta_t()!r}")


def _report_courant_numbers(ctx: Context) -> None:
    """The Courant numbers of a fixed step; an adaptive one reports them as it limits deltaT."""
    delta_t = ctx.models["solution_loop"].current_delta_t()
    report_courant_numbers(ctx.fields["alpha1"], ctx.fields["phi"], delta_t)


def _step(func: Callable[[Context], None], op_name: str) -> Operation:
    return Operation(func=SequentialOp(func), metadata=OperationMetadata(op_name=op_name))


@incompressibleVoFNeoN.initializer
def initialize(self: Any, init: Annotated[StagedInitRunner, Depends(create_init)]) -> Context:
    """Initialize fields and models via the staged-init runner."""
    return init.run()


@incompressibleVoFNeoN.execution_graph_step
def execution_graph(
    self: Any, ctx: Context, domain_name: Optional[str] = None
) -> tuple[StepBuilder, Operations]:
    """The time loop: old times, frame, alpha, momentum, continuity, write, post-process."""
    _ = domain_name
    core_models = self.state.core_models
    optional_models = {model.name: model for model in self.state.optional_models}

    def operations_of(*specs: ModelSpec) -> Operations:
        return Operations(core_model(core_models, *specs).operations)

    alpha_ops = operations_of(*advectionModelNeoN.all_specs())
    pimple_ops = operations_of(*PressureVelocityAlgorithmVoFNeoN.all_specs())
    loop_ops = operations_of(solutionLoop)
    writer_ops = operations_of(fieldWriter)
    post_ops = operations_of(postProcess)

    builder = StepBuilder()
    time_loop_op = Operation(
        func=IterativeOp(SolutionLoopPredicate()),
        metadata=OperationMetadata(op_name="time_loop"),
    )
    with builder.loop(time_loop_op) as time_builder:
        # setDeltaT.H prints the step only when it adjusts it.
        if adaptiveTimeStepNeoN.name in optional_models:
            time_builder.step(loop_ops["set_time_step"])
            time_builder.step(_step(_report_time_step, "report_time_step"))
        else:
            time_builder.step(_step(_report_courant_numbers, "report_courant_numbers"))
            time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])
        # The start of the step, as in the single-phase solvers: up to momentum nothing writes
        # U or phi or reads their old times, and alpha_advection writes rho.
        time_builder.step(pimple_ops["rotate_old_times"])
        if frameAcceleration.name in optional_models:
            frame_ops = Operations(optional_models[frameAcceleration.name].operations)
            time_builder.step(frame_ops["move_frame"])
        time_builder.step(alpha_ops["alpha_advection"])
        time_builder.step(pimple_ops["momentum"])
        time_builder.step(pimple_ops["continuity"])
        time_builder.step(writer_ops["write_output"])
        # Last in the loop: a pure reader, so a CSV row and the time directory
        # just written describe the same state.
        time_builder.step(post_ops["post_process"])
    return builder, Operations()


def run(argv: Optional[list[str]] = None, log_file: Optional[Any] = None) -> Context:
    """Run one incompressibleVoFNeoN simulation in the working directory; return the Context.

    Use it for laminar MULES cases with a fixed or adaptive deltaT and constant surface
    tension, open or closed, optionally in an accelerating frame, on Serial, CPU or GPU;
    ``neofoam.solver.incompressibleVoF`` runs the other cases on pybFoam.

    Kokkos can be initialized once per process, so run one case per process. With
    ``log_file``, fd 1 is redirected to it for the duration of the solve. Boundary conditions
    are NeoN's: ``totalPressure`` without a flux/velocity context is a fixedValue at ``p0``
    and ``pressureInletOutletVelocity`` is zeroGradient.

    Example::

        run(["incompressibleVoFNeoN"])
    """
    abort_parallel_run_on_uncaught_error()
    ensure_neon_initialized(list(argv) if argv else ["incompressibleVoFNeoN"])
    with stdout_redirected_to(log_file):
        try:
            # Before initialize(), so that the init is traced too.
            maybe_configure_telemetry(service_name="incompressibleVoFNeoN")
            with telemetry.span("solver.run"):
                solver = incompressibleVoFNeoN.instantiate(argv=argv or [])
                ctx = solver.initialize()
                solver.resolve_operations(ctx).run(ctx)
                Info("End")
            return ctx
        finally:
            telemetry.shutdown()
