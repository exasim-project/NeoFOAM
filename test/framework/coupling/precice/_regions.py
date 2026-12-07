# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""One region of a preCICE case in the cwd, two time steps, run by ``_helpers.run``.

The region steps two time steps of 1 in a time loop of ``set_time_step``,
``increment_time`` and ``solve``; ``a`` sends ``x`` and receives ``y`` on its
three faces ``interface``, ``b`` the other way round, its faces in reverse order.
``state`` ``declared`` declares ``a``'s ``x`` as its iteration state, ``none`` nothing.
Scenario ``points``: the patch has two faces and three points, ``b``'s in reverse
order; ``a`` sends the face data ``F`` and receives the point data ``D``, ``b``
the other way round.
"""

import dataclasses
import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from neofoam.framework.context import Context
from neofoam.framework.coupling import (
    Array,
    CouplingConfig,
    FaceData,
    Participant,
    Patch,
    PointData,
    coupled,
    coupling,
)
from neofoam.framework.coupling.comm.mpi import RegionComm
from neofoam.framework.graph import DAGResolver
from neofoam.framework.operations import (
    IterativeOp,
    Operation,
    Operations,
    SequentialOp,
    StepBuilder,
)
from neofoam.framework.types import OperationMetadata

STEPS = 2
# each region's preCICE participant
PARTICIPANTS = {"a": "A", "b": "B"}
CENTRES = {"a": np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])}
CENTRES["b"] = CENTRES["a"][::-1]
# scenario points: the patch's two faces and three points
FACES = {"a": np.array([[0.5, 0.0], [1.5, 0.0]])}
FACES["b"] = FACES["a"][::-1]
POINTS = {"a": np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])}
POINTS["b"] = POINTS["a"][::-1]


def region_coupling(region: str, points: bool = False) -> dict[str, Any]:
    """Region ``region``'s ``system/coupling.yaml``: its interface one preCICE mesh, with
    ``points`` one for the faces and one for the points."""
    participant = PARTICIPANTS[region]
    mesh: Any = f"{participant}-Mesh"
    if points:
        mesh = {"face": f"{participant}-Faces", "point": f"{participant}-Points"}
    coupling = {
        "type": "precice",
        "region": region,
        "participant": participant,
        "config": "../precice-config.xml",
        "meshes": {"interface": mesh},
        "wraps": {region: {"operations": ["solve"]}},
    }
    return {"couplings": [coupling]}


class X(FaceData):
    """What region ``a`` sends."""

    x: Array


class Y(FaceData):
    """What region ``b`` sends."""

    y: Array


class F(FaceData):
    """What region ``a`` sends in scenario ``points``: a force per face."""

    F: Array


class D(PointData):
    """What region ``b`` sends in scenario ``points``: a displacement per point."""

    D: Array


@dataclass
class _Time:
    """Stands in for the solutionLoop's ``ctx.time``."""

    delta_t: float = 1.0
    value: float = 0.0
    end_time: float = float("inf")


@dataclass
class _Geometry:
    """The region's three faces ``interface``; scenario ``points``: two, and three points."""

    region: str
    points: bool = False
    # under mpirun: this process's (rank, size); a's faces and points split, point 1 on both
    part: tuple[int, int] = (0, 1)

    def face_centres(self, patch: str) -> Any:
        return self._part(FACES[self.region]) if self.points else CENTRES[self.region]

    def face_areas(self, patch: str) -> Any:
        return np.ones(len(self.face_centres(patch)))

    def patch_points(self, patch: str) -> Any:
        return self._part(POINTS[self.region], shared=True)

    def _part(self, rows: Any, shared: bool = False) -> Any:
        """This process's part of region ``a``'s ``rows`` (``shared``: point 1 on both)."""
        rank, size = self.part
        if size == 1:
            return rows
        assert size == 2 and len(rows) in (2, 3), (size, rows)
        return rows[[rank, rank + 1]] if shared else rows[[rank]]

    def cell_centres(self) -> Any:
        return None

    def cell_volumes(self) -> Any:
        return None


def _port(ctx: Context, received: list[list[float]], sends: type[Any], receives: type[Any]) -> Any:
    """The region's port: sends its field of ``sends``, takes ``receives``' into its field and
    keeps it."""
    (out,), (into,) = sends.model_fields, receives.model_fields

    def send(self: Any) -> Any:
        return sends(**{out: ctx.fields[out]})

    def receive(self: Any, data: Any) -> None:
        ctx.fields[into][:] = getattr(data, into)
        received.append(getattr(data, into).tolist())

    send.__annotations__ = {"return": sends}
    receive.__annotations__ = {"data": receives, "return": None}
    methods = {"send": coupled.sends(send), "receive": coupled.receives(receive)}
    return coupled(type("Port", (), methods))()


def _points_a(ctx: Context) -> None:
    """Region ``a``'s solve in scenario ``points``: ``F`` from its face centres and the time."""
    centres = ctx.models["coupling"].geometry.face_centres("interface")
    ctx.fields["F"][:] = centres[:, 0] + 0.5 + 10.0 * ctx.time.value


def _points_b(ctx: Context) -> None:
    """Region ``b``'s solve in scenario ``points``: ``D`` from its points and the time."""
    ctx.fields["D"][:] = POINTS["b"][:, 0] + 10.0 * ctx.time.value


def _explicit_a(ctx: Context) -> None:
    """Region ``a``'s explicit solve: ``x`` from the time alone."""
    ctx.fields["x"][:] = np.array([1.0, 2.0, 3.0]) + 10.0 * ctx.time.value


def _explicit_b(ctx: Context) -> None:
    """Region ``b``'s explicit solve: ``y = 2 x``."""
    ctx.fields["y"][:] = 2.0 * ctx.fields["x"]


def _implicit_a(ctx: Context) -> None:
    """Region ``a``'s implicit solve: ``x`` grows by ``y / 2 + 1``."""
    # in place onto the step's start: a history variable
    ctx.fields["x"] += 0.5 * ctx.fields["y"] + 1.0


def _implicit_b(ctx: Context) -> None:
    """Region ``b``'s implicit solve: ``y = x / 2``."""
    ctx.fields["y"][:] = 0.5 * ctx.fields["x"]


def _failing_a(ctx: Context) -> None:
    """Region ``a``'s solve in scenario ``failing``: the implicit one, which fails in step 2."""
    if ctx.time.value > 1.5:
        raise RuntimeError("region a fails in its second time step")
    _implicit_a(ctx)


SOLVES: dict[tuple[str, str], Callable[[Context], None]] = {
    ("explicit", "a"): _explicit_a,
    ("explicit", "b"): _explicit_b,
    ("implicit", "a"): _implicit_a,
    ("implicit", "b"): _implicit_b,
    ("points", "a"): _points_a,
    ("points", "b"): _points_b,
    ("failing", "a"): _failing_a,
    ("failing", "b"): _implicit_b,
}


class _Steps:
    """Loop predicate of the time loop: ``STEPS`` passes."""

    def __init__(self) -> None:
        self.done = 0

    def __call__(self, ctx: Context) -> bool:
        self.done += 1
        return self.done <= STEPS


def _increment_time(ctx: Context) -> None:
    """Advance the time by its step."""
    ctx.time.value += ctx.time.delta_t


def _op(name: str, func: Callable[[Context], None], first: bool = False) -> Operation:
    """The sequential operation ``name`` of ``func``."""
    return Operation(func=SequentialOp(func), metadata=OperationMetadata(op_name=name, first=first))


def _graph(ctx: Context, solve: Callable[[Context], None]) -> Operations:
    """The region's time loop with its coupling ops, resolved and checked as a solver's."""
    builder = StepBuilder()
    loop = Operation(func=IterativeOp(_Steps()), metadata=OperationMetadata(op_name="time_loop"))
    with builder.loop(loop) as time_builder:
        time_builder.step(_op("set_time_step", lambda ctx: None, first=True))
        time_builder.step(_op("increment_time", _increment_time, first=True))
        time_builder.step(_op("solve", solve))
    model = coupling(ctx)
    ops = DAGResolver().resolve(builder, model.graph_operations(ctx, builder.operations))
    model.check_graph(ops.operations)
    return ops.operations


def run_region(scenario: str, state: str) -> dict[str, Any]:
    """The case's preCICE region run in ``scenario``: what it received per pass, its fields."""
    config = CouplingConfig.load()
    precice = config.precice()
    assert precice is not None
    region = precice.region
    points = scenario == "points"
    exchanges = config.participant_exchanges([region], None)[region]
    part = (0, 1)
    if int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        from mpi4py import MPI  # noqa: PLC0415 - under mpirun only

        world = MPI.COMM_WORLD
        exchanges = dataclasses.replace(exchanges, comm=RegionComm(world))
        part = (int(world.rank), int(world.size))
    geometry = _Geometry(region, points, part)
    participant = Participant(exchanges, geometry)
    sizes = (len(geometry.face_centres("interface")), len(geometry.patch_points("interface")))
    fields = (
        {"F": np.zeros(sizes[0]), "D": np.zeros(sizes[1])}
        if points
        else {"x": np.zeros(3), "y": np.zeros(3)}
    )
    ctx = Context(
        fields=fields,
        models={"coupling": participant},
        region=region,
        time=_Time(),
    )
    received: list[list[float]] = []
    # a sends x (points: F) and receives y (D), b the other way round
    models = (F, D) if points else (X, Y)
    instance = _port(ctx, received, *(models if region == "a" else models[::-1]))
    coupling(ctx).add(Patch("interface"), instance)
    if state == "declared" and region == "a":
        coupling(ctx).iteration_state.declare("x")
    _graph(ctx, SOLVES[scenario, region]).run(ctx)
    return {"received": received, "fields": {name: f.copy() for name, f in ctx.fields.items()}}
