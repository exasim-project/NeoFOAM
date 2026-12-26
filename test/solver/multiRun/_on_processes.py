# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun on the case in the cwd, run by ``_helpers.run``: on threads, or per MPI process."""

import importlib
import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from neofoam.framework.coupling import data as coupling_data
from neofoam.framework.coupling import register_state_handler
from neofoam.framework.coupling.comm import mpi as coupling_mpi
from neofoam.framework.coupling.loop._loop_op import PassRestart
from neofoam.framework.solver.registry import resolve_solver
from neofoam.solver.multiRun import run
from solver.multiRun.foam_solver import FAIL_VARIABLE, foamDiffusion
from solver.multiRun.slab_solver import slab

MULTI_RUN_MODULE = importlib.import_module("neofoam.solver.multiRun.multiRun")


@dataclass(frozen=True)
class Cells:
    """A region on this process: cell centres, ``T``, time index; per coupled port what it sends."""

    centres: np.ndarray
    T: np.ndarray
    index: int
    ports: dict[str, dict[str, np.ndarray]]


def _resolve(name: str) -> Any:
    """The solver ``name``, the test-only ones among them."""
    return {"foamDiffusion": foamDiffusion, "slab": slab}.get(name) or resolve_solver(name)


def _cells(ctx: Any) -> Cells:
    """The centres and ``T`` of the region's cells on this process."""
    if "slab" in ctx.models:
        geometry = ctx.models["slab"]
        dx = geometry.length / geometry.cells
        x = geometry.origin + (np.arange(geometry.cells) + 0.5) * dx
        centres = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)
        return Cells(centres, np.asarray(ctx.fields["T"]).copy(), ctx.time.index, {})
    if "foam" in ctx.models:
        mesh, temperature = ctx.models["foam"].mesh, ctx.fields["T"].internalField()
    else:
        mesh = ctx.models["neon_runtime"].mesh
        temperature = ctx.fields["T"].internal_vector().copy_to_host()
    return Cells(
        np.asarray(mesh.C().internalField()).copy(),
        np.asarray(temperature).copy(),
        ctx.time.index,
        _ports(ctx),
    )


def _ports(ctx: Any) -> dict[str, dict[str, np.ndarray]]:
    """Per coupled port of the region on this process: its points and the Array data it sends."""
    coupling = ctx.models.get("coupling")
    if coupling is None or coupling.coupling is None:
        return {}
    ports = {}
    for port in coupling.ports:
        points = port.location.geometry(coupling.geometry).points
        sent = {
            name: values
            for stream in port.sends
            for name, values in coupling_data.sent(stream, port, "", (0, None)).items()
        }
        ports[port.label] = {
            "points": np.asarray(points).reshape(-1, 3).copy(),
            **{name: np.asarray(values).copy() for name, values in sent.items()},
        }
    return ports


def _fail_coupled(region: str, rank: int) -> None:
    """Make ``region``'s ports raise on global rank ``rank`` (a follower) at their third send."""
    sent = coupling_mpi.sent
    calls = [0]

    def failing(stream: Any, port: Any, *args: Any) -> Any:
        if port.region == region and int(os.environ.get("OMPI_COMM_WORLD_RANK", 0)) == rank:
            calls[0] += 1
            if calls[0] == 3:
                raise RuntimeError(f"region {region} fails on rank {rank} as asked")
        return sent(stream, port, *args)

    coupling_mpi.sent = failing  # type: ignore[assignment]


class _MeshPoints:
    """A region's OpenFOAM mesh in its iteration state, restored by a collective ``movePoints``."""

    # movePoints reduces the bounding box over the region's processes

    def __init__(self, mesh: Any) -> None:
        self.mesh = mesh


def _collective_restore() -> None:
    """Declare every OpenFOAM region's mesh points in its iteration state at its first pass."""
    import pybFoam as pyf  # noqa: PLC0415

    register_state_handler(
        _MeshPoints,
        lambda moved: pyf.vectorField(moved.mesh.points()),
        lambda moved, points: moved.mesh.movePoints(points),
    )
    enter = PassRestart.enter

    def entering(self: Any, ctx: Any) -> None:
        runtime = ctx.models.get("neon_runtime") or ctx.models.get("foam")
        if self._state is not None and runtime is not None:
            self._state.declare(points=_MeshPoints(runtime.mesh))
        enter(self, ctx)

    PassRestart.enter = entering  # type: ignore[method-assign]


def run_case(
    fail: Optional[str] = None,
    fail_coupled: Optional[tuple[str, int]] = None,
    collective_restore: bool = False,
) -> dict[str, Cells]:
    """multiRun on the case in the cwd; this process's regions.

    ``fail`` makes that ``foamDiffusion`` region raise; ``fail_coupled=(region, rank)`` makes
    the ports of ``region`` raise on global rank ``rank`` (a follower) at their third send;
    ``collective_restore`` adds to every region's iteration state a restore that moves its
    OpenFOAM mesh (``movePoints``, collective over the region). ``slab`` resolves to the
    numpy slab, a region that is no OpenFOAM case.
    """
    MULTI_RUN_MODULE.resolve_solver = _resolve  # type: ignore[attr-defined]
    if fail is not None:
        os.environ[FAIL_VARIABLE] = fail
    if fail_coupled is not None:
        _fail_coupled(*fail_coupled)
    if collective_restore:
        _collective_restore()
    return {region: _cells(ctx) for region, ctx in run().items()}
