# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — operations take ``ctx: Context``
# and the dependency resolver matches ``param.annotation is Context``.

"""``wallMotion``: a test-only solid that prescribes a wall's displacement and keeps its traction.

Its port ``bottom`` lies on ``y = 0``: ``points`` points from x = 0 to 1 (its
``patch_points``) and their midpoints (its "faces"). It sends ``WallDisplacement``
``D = (0, amplitude sin(pi x), 0)`` at the points and keeps every ``WallTraction`` it
receives at the faces (``ctx.models["tractions"]``); ``constant/wall.yaml``.
"""

from pathlib import Path
from typing import Any, Optional

import numpy as np

from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.algorithms.solution_loop.solution_loop import SolutionLoopPredicate, solutionLoop
from neofoam.framework.context import Context
from neofoam.framework.coupling import Participant, Patch, coupled, coupling
from neofoam.framework.initialization import (
    InitializerBuilder,
    InitStep,
    LoadResult,
    StagedInitRunner,
    StagedInitSpec,
)
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelRuntime
from neofoam.framework.operations import IterativeOp, Operation, Operations, StepBuilder
from neofoam.framework.solver import Solver
from neofoam.framework.types import OperationMetadata
from neofoam.io import YAML, BaseConfig, IOStrategy
from neofoam.solver.regions import WallDisplacement, WallTraction


@IOStrategy(YAML("system/controlDict.yaml"))
class _ControlDictConfig(TimeControlConfig):
    """The region's times: the case's ``system/controlDict.yaml``."""


@IOStrategy(YAML("constant/wall.yaml"))
class WallConfig(BaseConfig):
    """``constant/wall.yaml``: the displacement's amplitude and the number of points."""

    amplitude: float
    points: int


class WallGeometry:
    """The port ``bottom``: its points and their midpoints on y = 0, z = 0."""

    def __init__(self, config: WallConfig) -> None:
        x = np.linspace(0.0, 1.0, config.points)
        self.points = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)
        self.faces = 0.5 * (self.points[1:] + self.points[:-1])

    def face_centres(self, patch: str) -> Any:
        return self.faces

    def face_areas(self, patch: str) -> Any:
        return np.full(len(self.faces), 1.0 / len(self.faces))

    def patch_points(self, patch: str) -> Any:
        return self.points

    def cell_centres(self) -> Any:
        return None

    def cell_volumes(self) -> Any:
        return None


@coupled
class WallPort:
    """Sends the prescribed displacement at the points, keeps the traction at the faces."""

    def __init__(self, ctx: Context, geometry: WallGeometry, amplitude: float) -> None:
        self.ctx = ctx
        x = geometry.points[:, 0]
        self.D = np.stack([np.zeros_like(x), amplitude * np.sin(np.pi * x), np.zeros_like(x)], 1)

    @coupled.sends
    def send(self) -> WallDisplacement:
        return WallDisplacement(D=self.D)

    @coupled.receives
    def receive(self, data: WallTraction) -> None:
        self.ctx.models["tractions"].append(np.array(data.traction))


wallMotion = Solver("wallMotion")


def _create_init(region: Optional[str]) -> StagedInitRunner:
    """The wall's init: its solution loop only."""
    spec = StagedInitSpec.build("wallMotion")

    @spec.load
    def load() -> LoadResult:
        config = _ControlDictConfig.load(case_dir=Path("."))
        loop = ModelRuntime(spec=solutionLoop, name="solutionLoop_main", config=config)
        return LoadResult(core_models=[loop], optional_models=[])

    @spec.build
    def build(core_models: list[Any], optional_models: list[Any]) -> list[InitStep]:
        (loop,) = core_models
        builder = InitializerBuilder()
        builder.add_core_models([("solution_loop_model", loop)])
        builder.add(
            init_model("solutionLoop", lambda _ctx: loop, depends_on=["models.solution_loop"])
        )
        return builder.build()

    return StagedInitRunner(spec.finalize(), region=region)


@wallMotion.initializer
def _initialize(self: Any) -> Context:
    """The context, the coupling model on the wall's geometry and its port ``bottom``."""
    init = _create_init(self.region)
    ctx = init.run()
    self.core_models = init.core_models
    config = WallConfig.load(mesh_region=self.mesh_region)
    geometry = WallGeometry(config)
    ctx.models.update(
        tractions=[],
        passes=[],
        coupling=Participant(self.coupling, geometry),
    )
    port = WallPort(ctx, geometry, config.amplitude)
    ctx.models["port"] = port
    coupling(ctx).add(Patch("bottom"), port)
    return ctx


@wallMotion.execution_graph_step
def _execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
    """The time loop: set the time step, increment the time, move the wall."""
    loop_ops = Operations(ctx.models["solutionLoop"].operations)
    builder = StepBuilder()
    time_loop = Operation(
        func=IterativeOp(SolutionLoopPredicate()), metadata=OperationMetadata(op_name="time_loop")
    )
    with builder.loop(time_loop) as time_builder:
        time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])
        time_builder.step(self.operations["move_wall"])
    return builder, Operations()


@wallMotion.operation()
def move_wall(self: Any, ctx: Context) -> None:
    """Nothing to solve: the displacement is prescribed; count the passes."""
    ctx.models["passes"].append(ctx.time.value)
