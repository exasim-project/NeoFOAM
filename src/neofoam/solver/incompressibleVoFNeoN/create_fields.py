# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Staged initialization of incompressibleVoFNeoN."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Optional

from neofoam import neofoam_bindings as nfb
from neofoam.framework.initialization import (
    ConfigContext,
    InitializerBuilder,
    InitStep,
    LoadResult,
    StagedInitRunner,
    StagedInitSpec,
)
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelRuntime
from neofoam.io import DictFile
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings
from neofoam.postprocess import postProcess
from neofoam.solver.incompressibleFluidNeoN.create_fields import neon_runtime_steps
from neofoam.solver.incompressibleFluidNeoN.models.field_writer import fieldWriter
from neofoam.solver.incompressibleFluidNeoN.models.max_delta_t import maxDeltaT
from neofoam.solver.incompressibleFluidNeoN.models.solution_loop import (
    loop_backend_steps,
    solutionLoop,
)
from neofoam.solver.incompressibleFluidNeoN.neon_fv_solution import (
    fill_fv_solution,
    fv_solution_slices,
)
from neofoam.solver.incompressibleVoF.configs import ControlDictConfig

from .models.alpha_advection import advectionModelNeoN
from .models.field_writer import neon_vof_writer_backend_steps
from .models.pressure_velocity import PressureVelocityAlgorithmVoFNeoN
from .models.surface_forces import SurfaceForcesVoFNeoN
from .models.time_step import adaptiveTimeStepNeoN

# The linear-solver dicts mapped to Ginkgo; the alpha predictor's is mapped by NeoNMulesOps.
_MAPPED_SOLVER_DICTS = ("p_rgh", "p_rghFinal", "U", "UFinal")

# interFoam's stress divergence key and the one NeoN's viscous-stress operator looks up.
_CASE_STRESS_KEY = "div(((rho*nuEff)*dev2(T(grad(U)))))"
_NEON_STRESS_KEY = "div((nuEff*dev2(T(grad(U)))))"


def _time_step_models(case_dir: Path) -> list[ModelRuntime]:
    """With ``adjustTimeStep yes``: the Courant limits and, if the case sets it, maxDeltaT."""
    if not ControlDictConfig.load(case_dir=case_dir, validate=False).adjustTimeStep:
        return []
    # alphaCourantNo.H reads maxAlphaCo without a default; ControlDictConfig's 1.0 is
    # incompressibleVoF's, so the key itself is checked.
    if not DictFile(case_dir / "system" / "controlDict").found("maxAlphaCo"):
        raise ValueError("adjustTimeStep yes requires 'maxAlphaCo' in system/controlDict")
    models = [adaptiveTimeStepNeoN.instantiate(case_dir, adaptiveTimeStepNeoN.name)]
    if maxDeltaT.run_detect():
        models.append(maxDeltaT.instantiate(case_dir, maxDeltaT.name))
    return models


def _dictionary_mapper(models: list[ModelRuntime], case_dir: Path) -> Callable[[Any], None]:
    """Map fvSchemes/fvSolution to NeoN's names, once, before any operator reads them."""
    slices = fv_solution_slices(models)

    def map_dictionaries(runtime: Any) -> None:
        runtime.fv_schemes_dict = nfb.map_fv_schemes(runtime.fv_schemes_dict)
        div_schemes = runtime.fv_schemes_dict.subDict("divSchemes")
        if div_schemes.contains(_CASE_STRESS_KEY):
            div_schemes.insert_token_list(
                _NEON_STRESS_KEY, div_schemes.get_token_list(_CASE_STRESS_KEY)
            )
        # NeoN looks a field up by its literal name and keeps no regex key
        # ("alpha.water.*"); the models' slices resolve them, so they fill those names in.
        fill_fv_solution(runtime.fv_solution_dict, slices, case_dir)
        solvers = runtime.fv_solution_dict.subDict("solvers")
        build_neon_solver_settings(solvers, _MAPPED_SOLVER_DICTS)

    return map_dictionaries


def _core_model(core_models: Iterable[Any], specs: Iterable[Any]) -> ModelRuntime:
    """The core model built from one of ``specs`` (a family's ``all_specs()``, or one spec)."""
    names = {spec.name for spec in specs}
    return next(
        member
        for member in core_models
        if isinstance(member, ModelRuntime) and member.spec.name in names
    )


def create_init(case_dir: Optional[Path] = None) -> StagedInitRunner:
    """Build a fresh :class:`StagedInitRunner` for incompressibleVoFNeoN.

    Use it as the solver's ``Depends`` initializer; ``incompressibleVoF`` has its own for
    pybFoam. Each runner holds one run's state, so build one per solver instance.

    Example::

        def initialize(init: Annotated[StagedInitRunner, Depends(create_init)]) -> Context: ...
    """
    spec_builder = StagedInitSpec.build("incompressibleVoFNeoN")
    resolved_case_dir = case_dir or Path(".")

    @spec_builder.load
    def load_config() -> LoadResult:
        core_models: list[Any] = [
            advectionModelNeoN.detect_and_create(),
            PressureVelocityAlgorithmVoFNeoN.detect_and_create(),
            SurfaceForcesVoFNeoN.detect_and_create(),
            solutionLoop.instantiate(resolved_case_dir, "main"),
            fieldWriter.instantiate(resolved_case_dir, "main"),
            postProcess.instantiate(resolved_case_dir, "main"),
        ]
        return LoadResult(
            core_models=core_models, optional_models=_time_step_models(resolved_case_dir)
        )

    @spec_builder.resolve
    def resolve_models(config: ConfigContext) -> None:
        return None

    @spec_builder.build
    def build_lazy(core_models: list[Any], optional_models: list[Any]) -> list[InitStep]:
        alpha_model = _core_model(core_models, advectionModelNeoN.all_specs())
        pressure_model = _core_model(core_models, PressureVelocityAlgorithmVoFNeoN.all_specs())
        solution_loop_model = _core_model(core_models, [solutionLoop])
        forces_model = _core_model(core_models, SurfaceForcesVoFNeoN.all_specs())
        builder = InitializerBuilder()
        map_dictionaries = _dictionary_mapper([alpha_model, pressure_model], resolved_case_dir)
        builder.extend(neon_runtime_steps(runner.argv, map_dictionaries))
        builder.add_core_models(
            [
                ("solution_loop_model", solution_loop_model),
                ("field_writer_model", _core_model(core_models, [fieldWriter])),
                ("post_process_model", _core_model(core_models, [postProcess])),
            ]
        )
        builder.extend(loop_backend_steps())
        builder.extend(neon_vof_writer_backend_steps())

        # Not add_core_models: its run_build would synthesize the field declarations, a
        # pybFoam-only path; each @build reads or creates the NeoN fields itself.
        builder.add_model("alpha_advection", alpha_model)
        builder.add_model("pressure_velocity", pressure_model)
        builder.add_model("surface_force_model", forces_model)
        for runtime in (alpha_model, pressure_model, forces_model):
            builder.extend(runtime.spec.build_steps())
        # In ctx.models by name: the solution-loop limits dispatch to active models only.
        for optional_model in optional_models:
            builder.add_model(optional_model.name, optional_model)

        builder.add(
            init_model(
                "solutionLoop",
                lambda _ctx: solution_loop_model,
                depends_on=["models.solution_loop"],
            )
        )
        return builder.build()

    runner = StagedInitRunner(spec_builder.finalize())
    return runner
