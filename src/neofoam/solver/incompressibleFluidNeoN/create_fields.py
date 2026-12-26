# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""3-stage initialization for the incompressibleFluidNeoN solver.

LOAD    → detect the pressure-velocity algorithm and any optional models
RESOLVE → wire optional-model dependencies via ConfigContext
BUILD   → emit lazy InitSteps for the NeoN runtime, fields, and turbulence

Differences from the pybFoam ``incompressibleFluid`` init graph:

* no mesh-*read* step and no mesh-preprocess pipeline — ``create_adapter_run_time``
  constructs its own ``MeshAdapter`` (fvMesh) on the ``Foam::Time`` registry, and
  the ``mesh`` step only aliases it onto the Context; also creating a pybFoam
  ``fvMesh`` would double-register the default region;
* the NeoN ``RunTime`` adapter is the central resource: an init-only
  ``_neon_runtime`` (never routed onto the Context) plus a
  ``models.neon_runtime`` alias so operations inject it by name;
* viscosity is not a Python model family: the C++ factory is already
  runtime-selected from ``constant/transportProperties``, so one ``nu_vol``
  init step suffices;
* turbulence is one ``turbulence`` init step selecting the native NeoN ModelSpec
  closure by name from ``constant/turbulenceProperties`` (the single
  :mod:`neofoam.turbulence.momentumTransport` family, ``fallback=False``); a model
  with no native NeoN closure raises cleanly at selection time.
"""

from pathlib import Path
from typing import Optional, cast

import neon._neon as nn  # NeoN Python bindings
import pybFoam as pyf

import neofoam.neofoam_bindings as nfb  # NeoFOAM Python bindings
from neofoam.foam.initialization import arg_list
from neofoam.framework.initialization import (
    ConfigContext,
    InitializerBuilder,
    InitStep,
    LoadResult,
    StagedInitRunner,
    StagedInitSpec,
    lazy,
)
from neofoam.framework.initialization import (
    model as init_model,
)
from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings
from neofoam.postprocess import postProcess
from neofoam.solver.neon_runtime import case_executor
from neofoam.solver.regions import ControlDictConfig as CaseControlDictConfig
from neofoam.turbulence.config import TurbulencePropertiesConfig
from neofoam.turbulence.momentumTransport import momentumTransportModel
from neofoam.turbulence.native import NeoNHandle
from neofoam.turbulence.selection import model_name, select_turbulence_model

from .configs import ControlDictConfig
from .models.field_writer import fieldWriter, writer_backend_steps
from .models.pressure_velocity.base import PressureVelocityAlgorithm
from .models.solution_loop import loop_backend_steps, solutionLoop
from .neon_fv_solution import declared_solvers, fill_fv_solution, fv_solution_slices
from .solver_spec import incompressibleFluidNeoN


def _turbulence_specs(case_dir: Path, mesh_region: str) -> list[ModelSpec]:
    """The spec of the turbulence model the region selects; none for one without a spec."""
    name = model_name(TurbulencePropertiesConfig.load(case_dir=case_dir, mesh_region=mesh_region))
    spec = momentumTransportModel.find_spec(name) if name else None
    return [spec] if spec is not None else []


def _optional_models_by_name(optional_models: list[ModelRuntime]) -> dict[str, ModelRuntime]:
    """Map each active optional model to its model name (see incompressibleFluid)."""
    return {m.name: m for m in optional_models}


def _time_models(region: Optional[str], case_dir: Path) -> tuple[ModelRuntime, ModelRuntime]:
    """The time loop and writer: on the case's ``controlDict.yaml`` for a region."""
    if region is None:
        return solutionLoop.instantiate(case_dir, "main"), fieldWriter.instantiate(case_dir, "main")
    times = CaseControlDictConfig.load(case_dir=Path("."))
    return (
        ModelRuntime(spec=solutionLoop, name="solutionLoop_main", config=times),
        ModelRuntime(spec=fieldWriter, name="fieldWriter_main", config=times),
    )


def create_init(
    case_dir: Optional[Path] = None,
    *,
    region: Optional[str] = None,
    argv: Optional[list[str]] = None,
    mesh_region: str = "region0",
) -> StagedInitRunner:
    """Build a fresh :class:`StagedInitRunner` for incompressibleFluidNeoN.

    The closures over ``runner`` give the resolve/build stages access to
    the live ``argv`` and ``optional_models`` populated by load.
    A ``region`` of a multiRun case steps on the times of the case's
    ``system/controlDict.yaml``. The run reads and writes the
    case's mesh region ``mesh_region``.
    """
    spec_builder = StagedInitSpec.build("incompressibleFluidNeoN")
    resolved_case_dir = Path(case_dir) if case_dir is not None else Path(".")

    @spec_builder.load
    def load_config() -> LoadResult:
        pressure_model = PressureVelocityAlgorithm.detect_and_create(resolved_case_dir, mesh_region)
        optional_models = incompressibleFluidNeoN.detect_optional_models(
            resolved_case_dir, mesh_region
        )

        # solutionLoop (advances time) and fieldWriter (persists fields) are
        # separate-concern Models, loaded here so their controlDict is validated
        # up front; both are composed by incompressibleFluidNeoN.execution_graph.
        solution_loop_model, field_writer_model = _time_models(region, resolved_case_dir)

        # postProcess is a third such Model: it LOADs the case's tables and is
        # stepped last in the time loop.
        post_process_model = postProcess.instantiate(
            resolved_case_dir, "main", mesh_region=mesh_region
        )

        core_models: list[ModelRuntime | ControlDictConfig] = [
            pressure_model,
            solution_loop_model,
            field_writer_model,
            post_process_model,
        ]
        core_models.append(ControlDictConfig.load(case_dir=resolved_case_dir, validate=False))

        return LoadResult(
            core_models=core_models,
            optional_models=optional_models,
        )

    @spec_builder.resolve
    def resolve_models(config: ConfigContext) -> None:
        for opt in runner.optional_models:
            opt.run_resolve(config)

    @spec_builder.build
    def build_lazy(
        core_models: list[ModelRuntime | ControlDictConfig], optional_models: list[ModelRuntime]
    ) -> list[InitStep]:
        pressure_model = cast(ModelRuntime, core_models[0])

        def _by_spec(spec_name: str) -> ModelRuntime:
            return next(
                m for m in core_models if isinstance(m, ModelRuntime) and m.spec.name == spec_name
            )

        solution_loop_model = _by_spec("solutionLoop")
        field_writer_model = _by_spec("fieldWriter")
        argv = list(runner.argv)
        executor = case_executor(resolved_case_dir, region)

        def create_arg_list(_ctx: dict[str, object]) -> pyf.argList:
            return cast(pyf.argList, arg_list(argv))

        def create_foam_time(ctx: dict[str, object]) -> pyf.Time:
            # Foam::Time keeps a raw reference to the argList — it must stay
            # alive for the whole run (the RunTimeSync backend pins both;
            # letting the argList be GC'd corrupts later dictionary reads,
            # e.g. the fvSchemes conversion inside create_adapter_run_time).
            return pyf.Time(cast(pyf.argList, ctx["_arg_list"]))

        def create_neon_runtime(ctx: dict[str, object]) -> nfb.RunTime:
            rt = nfb.create_adapter_run_time(ctx["_foam_time"], executor, region=mesh_region)
            # Map OpenFOAM dictionaries to NeoN/Ginkgo equivalents once, up
            # front (mirrors the legacy port's setup block).
            rt.fv_schemes_dict = nfb.map_fv_schemes(rt.fv_schemes_dict)
            # NeoN looks a field up by its literal name; the slices of the selected
            # models resolve OpenFOAM's regex keys, so they fill those names in.
            slices = fv_solution_slices(
                [
                    pressure_model,
                    *optional_models,
                    *_turbulence_specs(resolved_case_dir, mesh_region),
                ]
            )
            # With buoyancy p_rgh is solved instead of p, so the case may have no p solver.
            unsolved = ("p", "pFinal") if pressure_model.config.use_boussinesq else ()
            fill_fv_solution(rt.fv_solution_dict, slices, resolved_case_dir, unsolved, mesh_region)
            solvers = rt.fv_solution_dict.subDict("solvers")
            build_neon_solver_settings(solvers, declared_solvers(slices))
            return rt

        def alias_neon_runtime(ctx: dict[str, object]) -> nfb.RunTime:
            return cast(nfb.RunTime, ctx["_neon_runtime"])

        def create_schemes(ctx: dict[str, object]) -> nn.Dictionary:
            return cast(nn.Dictionary, cast(nfb.RunTime, ctx["_neon_runtime"]).fv_schemes_dict)

        def alias_mesh(ctx: dict[str, object]) -> nfb.MeshAdapter:
            # The adapter's MeshAdapter *is* a Foam::fvMesh (see runtime.cpp), so
            # routing it onto ``Context.mesh`` gives the mesh-reading seams — the
            # postProcess sources' cell geometry above all — the same object the
            # pybFoam solvers put there, without a second fvMesh on the registry.
            return cast(nfb.RunTime, ctx["_neon_runtime"]).mesh

        def create_nu_vol(ctx: dict[str, object]) -> nn.ScalarVolumeField:
            # Volume nu for the explicit dev2 viscous-stress term (nuEff/nut
            # come from the turbulence model below).
            rt = ctx["_neon_runtime"]
            return cast(
                nn.ScalarVolumeField,
                nfb.create_uniform_volume_field(rt, "nu", nfb.read_transport_viscosity(rt)),
            )

        def create_turbulence(ctx: dict[str, object]) -> NeoNHandle:
            # Runtime-selected turbulence model (per constant/turbulenceProperties):
            # the native NeoN ModelSpec closure (laminar / kEpsilon /
            # SpalartAllmaras / kOmegaSST) registered under the configured name in
            # the single ``momentumTransportModel`` family. The native closures own
            # their wall functions, so there is no C++ factory branch: a model with
            # no native closure raises cleanly at selection time. The handle exposes
            # nut / nu_eff / rotate_old_times / correct / write; for laminar nut = 0
            # and nuEff = nu.
            rt = ctx["_neon_runtime"]
            # Validated load: with ``validate=False`` the RAS/LES sub-configs stay
            # plain dicts and ``model_name`` cannot resolve the RAS/LES model name.
            turb_config = TurbulencePropertiesConfig.load(
                case_dir=resolved_case_dir, mesh_region=mesh_region
            )
            turb = select_turbulence_model(
                turb_config,
                fallback=False,
                runtime=rt,
                nu=ctx["models.nu_vol"],
                case_dir=resolved_case_dir,
                mesh_region=mesh_region,
            )
            turb.validate(ctx["fields.U"])
            return turb

        builder = InitializerBuilder()
        # Both runtimes are init-only resources (leading underscore keeps them
        # off the Context): the pybFoam Foam::Time parents the case registry;
        # the NeoN RunTime adapter is re-exposed as ``models.neon_runtime`` so
        # operations can inject it. The RunTimeSync backend holds the
        # Foam::Time reference so the adapter's MeshAdapter never dangles.
        builder.add(lazy("_arg_list", create_arg_list))
        builder.add(lazy("_foam_time", create_foam_time, depends_on=["_arg_list"]))
        builder.add(lazy("_neon_runtime", create_neon_runtime, depends_on=["_foam_time"]))
        builder.add(init_model("neon_runtime", alias_neon_runtime, depends_on=["_neon_runtime"]))
        builder.add(lazy("mesh", alias_mesh, depends_on=["_neon_runtime"]))
        # The mapped fvSchemes the explicit operators (nn.exp / nfb.exp) read their schemes from.
        builder.add(init_model("schemes", create_schemes, depends_on=["_neon_runtime"]))
        builder.add(
            init_model("foam_time", lambda ctx: ctx["_foam_time"], depends_on=["_foam_time"])
        )
        # the region's case directory, for the optional models reading its files
        builder.add(lazy("_case_dir", lambda _ctx: resolved_case_dir))
        builder.add(lazy("_mesh_region", lambda _ctx: mesh_region))

        # solutionLoop + fieldWriter are the framework *core* Models; the NeoN
        # touch-points (RunTimeSync backend, write hook, logger, reporter) are
        # injected by the *_backend_steps through the framework seams.
        builder.add_core_models(
            [
                ("solution_loop_model", solution_loop_model),
                ("field_writer_model", field_writer_model),
                ("post_process_model", _by_spec("postProcess")),
            ]
        )
        builder.extend(loop_backend_steps())
        builder.extend(writer_backend_steps())

        # Not add_core_models: its run_build would synthesize the field declarations, a
        # pybFoam-only path; the spec's @build emits the NeoN U/p/phi reads itself.
        builder.add_model("pressure_velocity", pressure_model)
        if pressure_model.spec._build_func is not None:
            builder.extend(pressure_model.spec._build_func(pressure_model))

        builder.add(init_model("nu_vol", create_nu_vol, depends_on=["_neon_runtime"]))
        builder.add(
            init_model(
                "turbulence",
                create_turbulence,
                depends_on=["_neon_runtime", "models.nu_vol", "fields.U"],
            )
        )

        builder.add_optional_models(optional_models)
        # Register each active optional model BY NAME so it stays discoverable
        # in ``ctx.models`` for a live run.
        for name, opt in _optional_models_by_name(optional_models).items():
            builder.add_model(name, opt)

        # Register the owner runtime under its spec name so it stays discoverable
        # as ``ctx.models["solutionLoop"]``; its gather hooks need no wiring step,
        # they bind to the live Context per call rather than capturing case state.
        def register_loop_runtime(_work: dict[str, object]) -> ModelRuntime:
            return solution_loop_model

        builder.add(
            init_model(
                "solutionLoop",
                register_loop_runtime,
                depends_on=["models.solution_loop"],
            )
        )

        return builder.build()

    runner = StagedInitRunner(
        spec_builder.finalize(), argv=argv, region=region, case_dir=resolved_case_dir
    )
    return runner
