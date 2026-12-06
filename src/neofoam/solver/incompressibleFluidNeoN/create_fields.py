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
from typing import Callable, Optional, cast

import neon._neon as nn  # NeoN Python bindings
import pybFoam as pyf

import neofoam.neofoam_bindings as nfb  # NeoFOAM Python bindings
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
from neofoam.framework.model import ModelRuntime
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings
from neofoam.postprocess import postProcess
from neofoam.solver.neon_runtime import requested_executor
from neofoam.turbulence.config import TurbulencePropertiesConfig
from neofoam.turbulence.native import NeoNHandle
from neofoam.turbulence.selection import select_turbulence_model

from .configs import ControlDictConfig
from .models.field_writer import fieldWriter, writer_backend_steps
from .models.pressure_velocity.base import PressureVelocityAlgorithm
from .models.solution_loop import loop_backend_steps, solutionLoop
from .solver_spec import incompressibleFluidNeoN

# Solver-solution subdicts mapped from OpenFOAM to NeoN/Ginkgo equivalents. The
# base solver subdicts AND the *Final subdicts so the final outer-corrector
# pass selects a converted dict (mirrors the legacy neoPimpleFoam port). The
# turbulence transport unknowns are included so the pure-Python NeoN closures
# (kEpsilon / SpalartAllmaras / kOmegaSST) find their converted solver dicts.
_MAPPED_SOLVER_DICTS = (
    "p",
    "U",
    "pFinal",
    "UFinal",
    "k",
    "kFinal",
    "epsilon",
    "epsilonFinal",
    "nuTilda",
    "nuTildaFinal",
    "omega",
    "omegaFinal",
    # the Boussinesq model's energy equation and p_rgh corrector
    "T",
    "TFinal",
    "p_rgh",
    "p_rghFinal",
)


def _map_dictionaries(runtime: nfb.RunTime) -> None:
    """Map fvSchemes/fvSolution to NeoN/Ginkgo names once, up front (as the legacy port)."""
    runtime.fv_schemes_dict = nfb.map_fv_schemes(runtime.fv_schemes_dict)
    # Resolves OpenFOAM regex keys ("(U|k|epsilon)"), skips absent fields and never
    # converts one entry twice.
    build_neon_solver_settings(runtime.fv_solution_dict.subDict("solvers"), _MAPPED_SOLVER_DICTS)


def neon_runtime_steps(
    argv: list[str], map_dictionaries: Callable[[nfb.RunTime], None]
) -> list[InitStep]:
    """The init steps of ``Foam::Time``, the NeoN ``RunTime`` adapter and its mesh.

    Use them first in a NeoN solver's build; the pybFoam solvers read their own mesh.
    ``_arg_list``, ``_foam_time`` and ``_neon_runtime`` are init-only (kept off the
    Context); the adapter is re-exposed as ``models.neon_runtime`` so operations inject
    it, and its mesh as ``Context.mesh``. ``map_dictionaries`` rewrites the adapter's
    fvSchemes/fvSolution to NeoN's names once, before any operator reads them.

    Example::

        builder.extend(neon_runtime_steps(runner.argv, map_dictionaries))
    """

    def create_foam_time(ctx: dict[str, object]) -> pyf.Time:
        # Foam::Time keeps a raw reference to the argList — it must stay
        # alive for the whole run (the RunTimeSync backend pins both;
        # letting the argList be GC'd corrupts later dictionary reads,
        # e.g. the fvSchemes conversion inside create_adapter_run_time).
        return pyf.Time(cast(pyf.argList, ctx["_arg_list"]))

    def create_neon_runtime(ctx: dict[str, object]) -> nfb.RunTime:
        runtime = nfb.create_adapter_run_time(ctx["_foam_time"], requested_executor())
        map_dictionaries(runtime)
        return runtime

    def alias_neon_runtime(ctx: dict[str, object]) -> nfb.RunTime:
        return cast(nfb.RunTime, ctx["_neon_runtime"])

    def alias_mesh(ctx: dict[str, object]) -> nfb.MeshAdapter:
        # The adapter's MeshAdapter *is* a Foam::fvMesh (see runtime.cpp), so
        # routing it onto ``Context.mesh`` gives the mesh-reading seams — the
        # postProcess sources' cell geometry above all — the same object the
        # pybFoam solvers put there, without a second fvMesh on the registry.
        return cast(nfb.RunTime, ctx["_neon_runtime"]).mesh

    # The RunTimeSync backend holds the Foam::Time reference so the adapter's
    # MeshAdapter never dangles.
    return [
        lazy("_arg_list", lambda _ctx: pyf.argList(argv)),
        lazy("_foam_time", create_foam_time, depends_on=["_arg_list"]),
        lazy("_neon_runtime", create_neon_runtime, depends_on=["_foam_time"]),
        init_model("neon_runtime", alias_neon_runtime, depends_on=["_neon_runtime"]),
        lazy("mesh", alias_mesh, depends_on=["_neon_runtime"]),
    ]


def _optional_models_by_name(optional_models: list[ModelRuntime]) -> dict[str, ModelRuntime]:
    """Map each active optional model to its model name (see incompressibleFluid)."""
    return {m.name: m for m in optional_models}


def create_init(case_dir: Optional[Path] = None) -> StagedInitRunner:
    """Build a fresh :class:`StagedInitRunner` for incompressibleFluidNeoN.

    The closures over ``runner`` give the resolve/build stages access to
    the live ``argv`` and ``optional_models`` populated by load.
    """
    spec_builder = StagedInitSpec.build("incompressibleFluidNeoN")
    resolved_case_dir = case_dir or Path(".")

    @spec_builder.load
    def load_config() -> LoadResult:
        pressure_model = PressureVelocityAlgorithm.detect_and_create()
        optional_models = incompressibleFluidNeoN.detect_optional_models(resolved_case_dir)

        # solutionLoop (advances time) and fieldWriter (persists fields) are
        # separate-concern Models, loaded here so their controlDict is validated
        # up front; both are composed by incompressibleFluidNeoN.execution_graph.
        solution_loop_model = solutionLoop.instantiate(resolved_case_dir, "main")
        field_writer_model = fieldWriter.instantiate(resolved_case_dir, "main")

        # postProcess is a third such Model: it LOADs the case's tables and is
        # stepped last in the time loop.
        post_process_model = postProcess.instantiate(resolved_case_dir, "main")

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

        def create_schemes(ctx: dict[str, object]) -> nn.Dictionary:
            return cast(nfb.RunTime, ctx["_neon_runtime"]).fv_schemes_dict

        def create_nu_vol(ctx: dict[str, object]) -> nn.ScalarVolumeField:
            # Volume nu for the explicit dev2 viscous-stress term (nuEff/nut
            # come from the turbulence model below).
            rt = ctx["_neon_runtime"]
            return nfb.create_uniform_volume_field(rt, "nu", nfb.read_transport_viscosity(rt))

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
            turb_config = TurbulencePropertiesConfig.load(case_dir=resolved_case_dir)
            turb = select_turbulence_model(
                turb_config,
                fallback=False,
                runtime=rt,
                nu=ctx["models.nu_vol"],
                case_dir=resolved_case_dir,
            )
            turb.validate(ctx["fields.U"])
            return turb

        builder = InitializerBuilder()
        builder.extend(neon_runtime_steps(runner.argv, _map_dictionaries))
        # The mapped fvSchemes the explicit operators (nn.exp / nfb.exp) read their schemes from.
        builder.add(init_model("schemes", create_schemes, depends_on=["_neon_runtime"]))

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

    runner = StagedInitRunner(spec_builder.finalize())
    return runner
