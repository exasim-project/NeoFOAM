# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: a plugin's new optional model family loads and runs in every solver.

**Integration, real solvers.** ``_optional_family_plugin.py`` is the plugin shown in
``doc/reference/cli.rst``. It defines a family NeoFOAM does not know, whose one member
is active when the case has ``constant/radiationProperties`` (the checked-in overlay)
and whose operation is placed after ``momentum``, the one step all three loops share.

**Subprocess per run.** The binding and the registration are global: running them in a
child process keeps both out of pytest.

**Expected calls.** The operation sits in the outer corrector loop, so it runs once
per time step and outer corrector of the case.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from _cases.cpp import CASES
from _helpers import run

from neofoam.framework.solver.configurations import model_catalog
from neofoam.tooling.casebuild import CaseDir, block_mesh, copy, patch

from .incompressibleFluid.solved_case import built_cavity
from .incompressibleVoF.conftest import DAM_BREAK_BOX

_HERE = Path(__file__).parent
_ENABLE_OVERLAY = _HERE / "cases" / "plugin_optional_family"


def _cavity(dest: Path) -> Path:
    return built_cavity(dest, end_time=0.002, delta_t=0.001).path


def _adaptive_cavity(dest: Path) -> Path:
    case = built_cavity(dest, end_time=0.002, delta_t=0.001)
    patch("system/controlDict", adjustTimeStep=True, maxDeltaT=0.001)(case)
    return case.path


def _neon_cavity(dest: Path) -> Path:
    # Without residualControl the outer loop cannot stop early: always nOuterCorrectors passes.
    pipeline = (
        CASES["setup_pimple"]
        | patch("system/controlDict", endTime=0.005)
        | patch("system/fvSolution", remove=["PIMPLE.residualControl"])
        | block_mesh()
    )
    return pipeline.build_at(dest).path


def _vof_box(dest: Path) -> Path:
    pipeline = DAM_BREAK_BOX | patch("system/controlDict", endTime=0.005, deltaT=0.005)
    return pipeline.build_at(dest).path


@dataclass(frozen=True)
class _Scenario:
    solver: str
    build: Callable[[Path], Path]
    enabled: bool
    loaded: tuple[str, ...]
    calls: int
    binds_viscosity: bool


_SCENARIOS = {
    "fluid": _Scenario("incompressibleFluid", _cavity, True, ("radiationP1",), 2, True),
    "fluid_after_builtin": _Scenario(
        "incompressibleFluid", _adaptive_cavity, True, ("maxDeltaT", "radiationP1"), 2, True
    ),
    "fluid_not_enabled": _Scenario("incompressibleFluid", _cavity, False, (), 0, True),
    "neon": _Scenario("incompressibleFluidNeoN", _neon_cavity, True, ("radiationP1",), 3, False),
    "vof": _Scenario("incompressibleVoF", _vof_box, True, ("radiationP1",), 1, False),
}


@dataclass(frozen=True)
class PluginRun:
    loaded: list[str]
    catalog: list[str]
    calls: int


def run_plugin_case(*, solver_name: str) -> PluginRun:
    from ._optional_family_plugin import radiationModel  # noqa: PLC0415

    solver_package = importlib.import_module(f"neofoam.solver.{solver_name}")
    create_fields = importlib.import_module(f"neofoam.solver.{solver_name}.create_fields")
    solver_spec = getattr(solver_package, solver_name)
    solver_spec.models(radiationModel)

    load_result = create_fields.create_init(Path.cwd()).run_load()
    loaded = [model.name for model in load_result.optional_models]
    catalog = [entry.name for entry in model_catalog(solver_spec)]
    solver_package.run([solver_name])

    log = Path("radiation_steps.log")
    calls = len(log.read_text().splitlines()) if log.exists() else 0
    return PluginRun(loaded, catalog, calls)


@pytest.fixture(scope="module", params=_SCENARIOS, ids=list(_SCENARIOS))
def solved(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[_Scenario, PluginRun]:
    """The scenario's case, run in a child process with the plugin family bound."""
    scenario = _SCENARIOS[request.param]
    case = scenario.build(tmp_path_factory.mktemp(request.param) / "case")
    if scenario.enabled:
        copy(_ENABLE_OVERLAY, ".")(CaseDir(case))

    return scenario, run(CaseDir(case), run_plugin_case, solver_name=scenario.solver)


def test_plugin_family_model_loads_in_family_order(
    solved: tuple[_Scenario, PluginRun],
) -> None:
    scenario, result = solved
    assert tuple(result.loaded) == scenario.loaded


def test_plugin_family_operation_runs_in_the_solver_loop(
    solved: tuple[_Scenario, PluginRun],
) -> None:
    scenario, result = solved
    assert result.calls == scenario.calls


def test_plugin_family_member_joins_the_solver_catalog(
    solved: tuple[_Scenario, PluginRun],
) -> None:
    _, result = solved
    assert "radiationP1" in result.catalog


def test_existing_family_member_reaches_solvers_binding_that_family(
    solved: tuple[_Scenario, PluginRun],
) -> None:
    scenario, result = solved
    assert ("Carreau" in result.catalog) == scenario.binds_viscosity
