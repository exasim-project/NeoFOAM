# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleFluid — solver entrypoint (minimal port).

Adapted from ``feat/python_solvers`` to the SolverSpec/ModelSpec API in
``stack/python_arch``. Only PIMPLE is wired up; SIMPLE/PISO/boussinesq/SA
are omitted in this minimal version. The main iteration loop is owned by the
``solution_loop`` engine (see ``neofoam.algorithms.solution_loop.solution_loop`` and
``models.solution_loop``): it drives advancement, deltaT adjustment from
injectable stability constraints, and the write decision.
"""

import dataclasses
import os
import sys
from pathlib import Path
from typing import Any, Optional, Union

import pybFoam as pyf
from pybFoam import Info

from neofoam import telemetry
from neofoam.foam.coupling import FoamFields, FoamGeometry
from neofoam.framework.context import Context
from neofoam.framework.coupling import Participant, Patch, coupling
from neofoam.framework.operations import (
    IterativeOp,
    Operation,
    Operations,
    StepBuilder,
)
from neofoam.framework.solver import core_model
from neofoam.framework.tools import PreprocessConfig
from neofoam.framework.types import OperationMetadata
from neofoam.io import mentions
from neofoam.postprocess import PostProcessConfig
from neofoam.preprocess import SetFieldsConfig
from neofoam.solver.regions import keep_coupled_entries
from neofoam.solver.vtkhdf_output import add_vtkhdf_output
from neofoam.telemetry import TelemetrySettings
from neofoam.tools.block_mesh import BlockMeshDictConfig
from neofoam.tools.snappy_hex_mesh import SnappyHexMeshDictConfig
from neofoam.turbulence import momentumTransportModel
from neofoam.viscosity import viscosityModel

from .configs import ControlDictConfig, TelemetryDictConfig
from .coupled_patches import COUPLED_FIELDS, coupled_patches, start_entries
from .create_fields import create_init
from .models.boussinesq import boussinesq, energy_after_flow
from .models.incompressibleFluidModel import ModelRuntime, incompressibleFluidModel
from .models.pressure_velocity.base import PressureVelocityAlgorithm
from .models.solution_loop import SolutionLoopPredicate
from .solver_spec import incompressibleFluid as incompressibleFluid


def maybe_configure_telemetry(
    case_dir: Union[Path, str] = ".", service_name: str = "incompressibleFluid"
) -> bool:
    """Activate the telemetry shim when the case opts in; returns whether it did.

    Telemetry is solver lifecycle, not a model: the case opts in through the
    solver-owned ``telemetry`` sub-dict of ``system/controlDict`` (the dict
    present and ``enabled`` absent-or-true activates it). Called by
    :func:`run` *before* initialization so init/build steps are traced too.
    ``service_name`` tags the spans with the calling solver.

    Raises :class:`neofoam.telemetry.TelemetryNotInstalledError` when the case
    enables telemetry but the optional ``neofoam[telemetry]`` extra is missing.
    """
    control_dict = Path(case_dir) / "system" / "controlDict"
    if not control_dict.is_file():
        return False
    if not mentions(control_dict, {("telemetry",)}):
        return False

    config = TelemetryDictConfig.load(case_dir=case_dir)
    if not config.enabled:
        return False

    telemetry.configure(
        TelemetrySettings(
            enabled=config.enabled,
            directory=config.directory,
            summary=config.summary,
            service_name=service_name,
        ),
        case_dir=case_dir,
    )
    return True


def _turb_corr_open(ctx: Context) -> bool:
    control = ctx.models.get("pimple_control")
    return control is None or bool(control.turbCorr())


def _under_turb_corr(op: Operation) -> Operation:
    """Gate a transport/turbulence correction with pimpleFoam's ``turbCorr()``.

    ``simpleFoam`` has no such gate, so a case that built a
    :class:`SimpleControl` runs the op unconditionally.
    """
    return dataclasses.replace(op, run_if=_turb_corr_open)


# Declare the full config schema on the spec, case-free: the solver's own
# configs plus the model families it owns. Every member's configs join the
# schema; per-case detection (in create_fields) picks which members run.
# Viscosity (transport) and momentum-transport (turbulence) are core model
# families: each contributes its own config (transportProperties /
# turbulenceProperties) through its registered models, so the solver does not
# name those config classes itself.
incompressibleFluid.config(ControlDictConfig)
incompressibleFluid.config(PreprocessConfig)  # mesh pipeline enable file (configs())
# The two mesh-input dicts: writer configs so configurations()/wizard/MCP fill and
# persist them like any other case file (blockMesh/snappyHexMesh read them at launch).
incompressibleFluid.config(BlockMeshDictConfig)
incompressibleFluid.config(SnappyHexMeshDictConfig)
incompressibleFluid.config(TelemetryDictConfig)  # opt-in tracing (controlDict subdict)
incompressibleFluid.config(PostProcessConfig)  # in-situ tables (system/postProcess.yaml)
incompressibleFluid.config(SetFieldsConfig)  # region initialisation (system/setFields.yaml)

incompressibleFluid.models(PressureVelocityAlgorithm, required=True)  # pick ONE
incompressibleFluid.models(viscosityModel, required=True)  # molecular nu
incompressibleFluid.models(momentumTransportModel, required=True)  # nut + stress

incompressibleFluid.models(incompressibleFluidModel)  # optional: zero or more


@incompressibleFluid.initializer
def initialize(self: Any) -> Context:
    """The context on the region's case, then the coupling model, then the coupled patches.

    As a region of a multiRun case it couples through the coupled patches of
    ``coupled_patches``: of ``T`` (heat), and of ``pointDisplacement`` on a moving mesh
    (fluid-structure interaction: it receives the solid's displacement at the patch
    points and sends the traction at the faces). A coupling loop then wraps
    ``inner_loop``, whose head moves the mesh. A coupled patch of ``pointDisplacement``
    makes the region declare its iteration state: the flow fields and the mesh points,
    which every repeated coupling pass of a time step starts from again.
    """
    init = create_init(region=self.region, argv=list(self.argv), mesh_region=self.mesh_region)
    ctx = init.run()
    self.core_models = init.core_models
    self.optional_models = init.optional_models
    case_dir = Path(".")
    start = ctx.models["solution_loop"].timeName()
    entries = {
        field: start_entries(case_dir, start, field, self.mesh_region) for field in COUPLED_FIELDS
    }
    ctx.models["coupling"] = Participant(
        self.coupling, FoamGeometry(ctx.fields["p"].mesh()), FoamFields(ctx.fields)
    )
    if entries["pointDisplacement"]:
        _check_moving(ctx, case_dir, entries["pointDisplacement"])
    patches: list[Any] = []
    for field, field_entries in entries.items():
        patches_of_field = coupled_patches(field, ctx, field_entries, case_dir, self.mesh_region)
        for patch, bc in patches_of_field.items():
            coupling(ctx).add(Patch(patch), bc)
            patches.append(bc)
    ctx.models["coupled_patches"] = patches
    if entries["pointDisplacement"]:
        _declare_moving_state(ctx)
    if any(entries.values()):
        time = ctx.fields["p"].mesh().time()
        keep_coupled_entries(ctx.models["writer"], time, case_dir, entries, self.mesh_region)
    add_vtkhdf_output(ctx, self.mesh_region, case_dir=init.case_dir)
    return ctx


def _check_moving(ctx: Context, case_dir: Path, entries: dict[str, str]) -> None:
    """Raise ``ValueError`` unless the region's mesh moves: a coupled displacement needs it."""
    if not ctx.mesh.dynamic():
        raise ValueError(
            f"{case_dir}: the patches {sorted(entries)} of pointDisplacement are coupled, but "
            "the mesh does not move: constant/dynamicMeshDict needs a displacement motion solver"
        )


def _declare_moving_state(ctx: Context) -> None:
    """Declare U, p, phi, Uf, the mesh points, the motion solver's and the turbulence model's
    fields as iteration state."""
    # old times need no restore: OpenFOAM keeps them within the time step
    mesh = ctx.mesh
    objects: dict[str, Any] = {"mesh": mesh}
    if ctx.models.get("Uf") is not None:
        objects["Uf"] = ctx.models["Uf"]
    for kind, name in (
        (pyf.volVectorField, "cellDisplacement"),
        (pyf.pointVectorField, "pointDisplacement"),
    ):
        if name in {str(present) for present in kind.list_objects(mesh)}:
            objects[name] = kind.from_registry(mesh, name)
    # a pass's turbulence correct solves on from the last pass, as U and p would
    for name in ctx.models["turbulence"].state_fields():
        objects[name] = pyf.volScalarField.from_registry(mesh, name)
    coupling(ctx).iteration_state.declare("U", "p", "phi", **objects)


@incompressibleFluid.execution_graph_step
def execution_graph(
    self: Any,
    ctx: Context,
    domain_name: Optional[str] = None,
) -> tuple[StepBuilder, Operations]:
    """Build the time-loop + PIMPLE inner-loop execution graph."""
    _ = domain_name

    builder = StepBuilder()

    # The pressure-velocity algorithm (pimple) is the first core model.
    algo_ops = Operations(self.state.core_models[0].operations)

    # The main iteration loop is the solutionLoop model: its operations
    # (set_time_step / increment_time) and predicate own advancement and deltaT
    # adjustment. Persisting fields is the separate fieldWriter model.
    loop_ops = Operations(core_model(self.state, "solutionLoop").operations)
    writer_ops = Operations(core_model(self.state, "fieldWriter").operations)
    post_ops = Operations(core_model(self.state, "postProcess").operations)

    time_loop_op = Operation(
        func=IterativeOp(SolutionLoopPredicate()),
        metadata=OperationMetadata(op_name="time_loop"),
    )

    # The fluid-property models own their operations; the solver steps them inside
    # the pressure-velocity loop, after the pressure correction and gated by
    # ``turbCorr()`` — pimpleFoam's position — viscosity before turbulence
    # (turbulence reads nu), each iterated since a model may contribute several
    # ops. ``nuEff`` is primed at init and the momentum predictor uses the value
    # the turbulence model refreshed at the end of the previous outer iteration;
    # the OpenFOAM fallbacks advance their pybFoam model here.
    viscosity_ops = ctx.models["viscosity"].operations
    turbulence_ops = ctx.models["turbulence"].operations

    # a coupling loop around solve_T alone: the energy after the PIMPLE loop
    boussinesq_runtime = _energy_after_flow(self)
    energy_ops = (
        Operations() if boussinesq_runtime is None else energy_after_flow(boussinesq_runtime)
    )

    with builder.loop(time_loop_op) as time_builder:
        time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])

        with time_builder.loop(algo_ops["inner_loop"]) as inner_builder:
            # pimpleFoam moves the mesh at the head of the outer corrector, before
            # UEqn.H. Absent for the steady and boussinesq arms, which have no
            # mesh-motion step.
            mesh_update = next((op for op in algo_ops if op.operation_name == "mesh_update"), None)
            if mesh_update is not None:
                inner_builder.step(mesh_update)
            inner_builder.step(algo_ops["momentum"])
            inner_builder.step(algo_ops["continuity"])

            for op in viscosity_ops:
                inner_builder.step(_under_turb_corr(op))
            for op in turbulence_ops:
                inner_builder.step(_under_turb_corr(op))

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
        if opt is not boussinesq_runtime:
            model_ops.add(opt.operations)

    return builder, model_ops


def _energy_after_flow(self: Any) -> Optional[ModelRuntime]:
    """The Boussinesq model when a coupling loop wraps ``solve_T`` alone; else ``None``."""
    if self.coupling is None or not self.coupling.wraps("solve_T"):
        return None
    runtimes: list[ModelRuntime] = [
        opt for opt in self.state.optional_models if opt.spec is boussinesq
    ]
    if not runtimes:
        raise ValueError(
            f"region {self.region}: coupling.yaml wraps solve_T, the energy equation of the "
            "Boussinesq model, but the region has none (constant/transportProperties: beta, TRef)"
        )
    return runtimes[0]


def run(
    argv: Optional[list[str]] = None,
    log_file: Optional[Any] = None,
) -> Context:
    """Run one full simulation and return the final Context.

    If ``log_file`` is given, fd 1 (stdout) is redirected to that file
    for the duration of the solve so C++ ``Info`` output ends up there
    instead of the calling process's stdout.
    """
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
        maybe_configure_telemetry()
        with telemetry.span("solver.run"):
            solver = incompressibleFluid.instantiate(argv=argv or [])
            ctx = solver.initialize()

            Info("Starting time loop")

            solver.resolve_operations(ctx).run(ctx)
            solver.finalize(ctx)

            Info("End")
        return ctx
    finally:
        telemetry.shutdown()
        if redirect and saved_fd is not None:
            sys.stdout.flush()
            os.dup2(saved_fd, 1)
            os.close(saved_fd)
