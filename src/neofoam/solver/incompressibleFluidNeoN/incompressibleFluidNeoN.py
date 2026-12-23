# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleFluidNeoN — solver entrypoint.

Framework port of :mod:`neofoam.solver.neoPimpleFoam` (the NeoN-backed PIMPLE
solver): the same SolverSpec / ModelSpec / StagedInit composition as
``incompressibleFluid``, with the NeoN bindings as the backend. The main
iteration loop is owned by the framework ``solution_loop`` engine; the legacy
``sync_run_times`` is decomposed into the ``timeStepConstraint`` fold
(courant / maxDeltaT contribution models) plus the ``RunTimeSync`` loop
backend (see ``models.solution_loop``).
"""

import os
import sys
from pathlib import Path
from typing import Any, Optional, Union

from pybFoam import Pstream

from neofoam import telemetry
from neofoam.framework.context import Context
from neofoam.framework.coupling import IterationState, Participant, Patch, coupling
from neofoam.framework.operations import (
    IterativeOp,
    Operation,
    Operations,
    StepBuilder,
)
from neofoam.framework.solver import SolverRuntime, core_model
from neofoam.framework.tools import PreprocessConfig
from neofoam.framework.types import OperationMetadata
from neofoam.postprocess import PostProcessConfig
from neofoam.preprocess import SetFieldsConfig
from neofoam.solver.incompressibleFluid.configs import TelemetryDictConfig
from neofoam.solver.incompressibleFluid.incompressibleFluid import maybe_configure_telemetry
from neofoam.solver.neon_runtime import (
    NeoNControlConfig,
    NeoNFields,
    NeoNGeometry,
    check_written_patches,
    ensure_neon_initialized,
)
from neofoam.solver.regions import keep_coupled_entries, region_path
from neofoam.solver.vtkhdf_output import add_vtkhdf_output
from neofoam.tools.block_mesh import BlockMeshDictConfig
from neofoam.tools.snappy_hex_mesh import SnappyHexMeshDictConfig
from neofoam.turbulence import momentumTransportModel
from neofoam.turbulence.config import TurbulencePropertiesConfig
from neofoam.viscosity.config import TransportPropertiesConfig

from .configs import ControlDictConfig
from .coupled_patches import coupled_patches, start_entries
from .create_fields import create_init
from .models.boussinesq import boussinesq, energy_after_flow
from .models.incompressibleFluidNeoNModel import ModelRuntime, incompressibleFluidNeoNModel
from .models.pressure_velocity.base import PressureVelocityAlgorithm
from .models.solution_loop import SolutionLoopPredicate
from .solver_spec import incompressibleFluidNeoN as incompressibleFluidNeoN
from .wall_heat_flux import WallHeatFlux as WallHeatFlux  # the wallHeatFlux table source

# Kokkos is finalized on its initializing thread; multiRun instantiates on the main one
incompressibleFluidNeoN.on_instantiate = ensure_neon_initialized

# Declare the full config schema on the spec, case-free: the solver's own
# configs plus the model families it owns. Viscosity carries no Python config
# class (the NeoN C++ factory reads constant/transportProperties directly);
# turbulence is runtime-selected in create_fields from
# constant/turbulenceProperties (pure-Python NeoN family, C++ fallback).
incompressibleFluidNeoN.config(ControlDictConfig)
# The NeoN executor, a controlDict key of the shared NeoN runtime rather than of
# the solver's time controls (see neon_runtime.NeoNControlConfig).
incompressibleFluidNeoN.config(NeoNControlConfig)
incompressibleFluidNeoN.config(PreprocessConfig)  # mesh pipeline enable file (configs())
# The two mesh-input dicts: writer configs so the wizard/MCP fill and persist them
# like any other case file (blockMesh/snappyHexMesh read them at launch) — without
# them the sweep's mesh dimension is unavailable.
incompressibleFluidNeoN.config(BlockMeshDictConfig)
incompressibleFluidNeoN.config(SnappyHexMeshDictConfig)
incompressibleFluidNeoN.config(TelemetryDictConfig)  # opt-in tracing (controlDict subdict)
# In-situ tables (system/postProcess.yaml). The ``internal`` source reads a NeoN
# field through a host copy of its internal vector; the sampling sources need a
# pybFoam field and raise on this backend (see doc/reference/postprocessing.rst).
incompressibleFluidNeoN.config(PostProcessConfig)
incompressibleFluidNeoN.config(SetFieldsConfig)  # region initialisation (system/setFields.yaml)
# The NeoN C++ factories read constant/transportProperties /
# constant/turbulenceProperties directly at solve time; declaring the (single-phase)
# Python config classes here does not change that — it only surfaces the two
# mandatory files in the case-authoring schema so the wizard/agent fills them.
incompressibleFluidNeoN.config(TransportPropertiesConfig)  # molecular nu
incompressibleFluidNeoN.config(TurbulencePropertiesConfig)  # simulationType

incompressibleFluidNeoN.models(PressureVelocityAlgorithm, required=True)  # pick ONE
# The single turbulence family, shared with incompressibleFluid: binding it makes
# every registered turbulence model discoverable via the MCP model_catalog for the
# NeoN solver too (create_fields selects the native member with fallback=False).
incompressibleFluidNeoN.models(momentumTransportModel, required=True)  # nut + stress
incompressibleFluidNeoN.models(incompressibleFluidNeoNModel)  # optional: zero or more


@incompressibleFluidNeoN.initializer
def initialize(self: SolverRuntime) -> Context:
    """The context on the working directory's case.

    The run reads and writes the case's mesh region ``self.mesh_region``.

    Then the coupling model and the coupled patches of ``T`` (``coupledTemperature`` or
    ``coupledMixed``, see :mod:`.coupled_patches`).
    """
    init = create_init(region=self.region, argv=list(self.argv), mesh_region=self.mesh_region)
    ctx = init.run()
    self.core_models = init.core_models
    self.optional_models = init.optional_models
    case_dir = Path(".")
    time_dir = region_path(case_dir / ctx.models["solution_loop"].timeName(), self.mesh_region)
    if self.coupling is not None:
        check_written_patches(self.coupling.field_ports, time_dir)
    entries = start_entries(time_dir)
    runtime = ctx.models["neon_runtime"]
    ctx.models["coupling"] = Participant(
        self.coupling, NeoNGeometry(runtime), NeoNFields(runtime, ctx.fields)
    )
    patches = coupled_patches("T", ctx, entries)
    for patch, bc in patches.items():
        coupling(ctx).add(Patch(patch), bc)
    ctx.models["coupled_patches"] = list(patches.values())
    _declare_iteration_state(coupling(ctx).iteration_state, ctx)
    keep_coupled_entries(
        ctx.models["writer"], ctx.models["foam_time"], case_dir, {"T": entries}, self.mesh_region
    )
    turbulence = ctx.models.get("turbulence")
    extra = {} if turbulence is None else {"nut": turbulence.nut}
    add_vtkhdf_output(ctx, self.mesh_region, extra, case_dir=init.case_dir)
    return ctx


# what a PIMPLE pass changes and reads again in the next: the momentum predictor reads
# rhok before the pass updates it from T; alphat and the PIMPLE controls are set anew
# within the pass, or only once per step. Not T: each pass solves it again, and its
# equation relaxation must relax against the previous coupling iterate, not the step's
# start. Old times are rotated once per step (rotate_and_report is first), so a pass
# never changes them.
_ITERATION_STATE = ("U", "p", "phi", "p_rgh", "rhok")


def _declare_iteration_state(state: IterationState, ctx: Context) -> None:
    """Declare the fields of ``_ITERATION_STATE`` the run has, and the turbulence model's."""
    state.declare(*(name for name in _ITERATION_STATE if name in ctx.fields))
    turbulence = ctx.models["turbulence"]
    if turbulence.state_fields():
        state.declare(turbulence=turbulence)


@incompressibleFluidNeoN.execution_graph_step
def execution_graph(
    self: SolverRuntime,
    ctx: Context,
    domain_name: Optional[str] = None,
) -> tuple[StepBuilder, Operations]:
    """Build the time-loop + PIMPLE inner-loop execution graph.

    One time step mirrors the legacy ``neoPimpleFoam`` body::

        set_time_step        # folds courant/maxDeltaT; RunTimeSync syncs rt.dt
        increment_time       # "Time = ..." print; advance; sync rt.t / rt.dt
        rotate_and_report    # rotate old times, Courant print, reset residuals
        [inner PIMPLE loop]  # momentum + continuity while control.loop(residuals)
        turbulence_correct   # once per step, after the PIMPLE loop
        solve_T, update_rhok # Boussinesq energy, only when a coupling loop wraps solve_T
                             # (else in every outer corrector of the PIMPLE loop)
        write_output         # NeoN write hook on write steps + step reporter
        post_process         # in-situ tables (empty on this backend today)
        actions              # live-state actions (only when declared)
    """
    _ = domain_name

    builder = StepBuilder()

    # The pressure-velocity algorithm (pimple) is the first core model.
    algo_ops = Operations(self.state.core_models[0].operations)

    loop_ops = Operations(core_model(self.state, "solutionLoop").operations)
    writer_ops = Operations(core_model(self.state, "fieldWriter").operations)
    post_ops = Operations(core_model(self.state, "postProcess").operations)

    time_loop_op = Operation(
        func=IterativeOp(SolutionLoopPredicate()),
        metadata=OperationMetadata(op_name="time_loop"),
    )

    energy_model = _energy_after_flow(self)
    energy_ops = Operations() if energy_model is None else energy_after_flow(energy_model)

    with builder.loop(time_loop_op) as time_builder:
        time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])
        time_builder.step(algo_ops["rotate_and_report"])

        with time_builder.loop(algo_ops["inner_loop"]) as inner_builder:
            inner_builder.step(algo_ops["momentum"])
            inner_builder.step(algo_ops["continuity"])

        time_builder.step(algo_ops["turbulence_correct"])
        for op in energy_ops:
            time_builder.step(op)
        time_builder.step(writer_ops["write_output"])
        # Last in the loop: pure readers, so a CSV row and the time directory
        # just written describe the same state.
        for op in post_ops:
            time_builder.step(op)

    # Optional-model operations are merged by the resolver (placed by their own
    # depends_on / operation_number).
    model_ops = Operations()
    for opt in self.state.optional_models:
        if opt is not energy_model:
            model_ops.add(opt.operations)

    return builder, model_ops


def _energy_after_flow(self: Any) -> Optional[ModelRuntime]:
    """The Boussinesq model when a coupling loop wraps ``solve_T`` alone; else ``None``."""
    if self.coupling is None or not self.coupling.wraps("solve_T"):
        return None
    found: list[ModelRuntime] = [
        opt for opt in self.state.optional_models if opt.spec is boussinesq
    ]
    if not found:
        raise ValueError(
            f"region {self.region}: coupling.yaml wraps solve_T, the energy equation of the "
            "Boussinesq model, but the region has none (constant/transportProperties: beta, TRef)"
        )
    return found[0]


def run(
    argv: Optional[list[str]] = None,
    log_file: Optional[Union[str, os.PathLike[str]]] = None,
) -> Context:
    """Run one full simulation and return the final Context.

    Kokkos (via NeoN) may only be initialized once per process — the shared
    guard from the legacy port is reused (one process-wide flag), so running
    the legacy and the framework solver in one process cannot double-init.

    If ``log_file`` is given, fd 1 (stdout) is redirected to that file for the
    duration of the solve.
    """
    runtime = incompressibleFluidNeoN.instantiate(argv=argv or [])

    redirect = log_file is not None
    saved_fd: Optional[int] = None
    if redirect:
        log_path = Path(str(log_file))
        sys.stdout.flush()
        saved_fd = os.dup(1)
        log_fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(log_fd, 1)
        os.close(log_fd)

    try:
        # Opt-in via the controlDict `telemetry` dict — activated before
        # initialize() so the init/build steps are traced too.
        maybe_configure_telemetry(service_name="incompressibleFluidNeoN")
        with telemetry.span("solver.run"):
            ctx = runtime.initialize()

            # once per run, not once per rank, as OpenFOAM's Info
            if Pstream.master():
                print("Starting time loop")

            runtime.resolve_operations(ctx).run(ctx)
            runtime.finalize(ctx)

            if Pstream.master():
                print("End")
        return ctx
    finally:
        telemetry.shutdown()
        if redirect and saved_fd is not None:
            sys.stdout.flush()
            os.dup2(saved_fd, 1)
            os.close(saved_fd)
