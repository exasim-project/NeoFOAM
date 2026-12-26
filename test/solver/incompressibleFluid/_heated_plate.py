# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The heated plate case, its coupled run, its probe values and the fluid's written ``T``."""

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
from _helpers import run, tool
from framework.coupling.regions import Outcomes

from neofoam.framework.context import Context
from neofoam.framework.coupling import coupling
from neofoam.framework.execution_observer import observe
from neofoam.solver.heatConductionNeoN.coupled_patches import ConductionPatch
from neofoam.solver.multiRun import run as run_multi
from neofoam.tooling.casebuild import CaseDir, Pipeline, copy, empty, patch

TUTORIAL = Path(__file__).parents[3] / "tutorials" / "flowOverHeatedPlate"
#: the case is the tutorial to 0.03 s, its ``0.orig`` as ``0``, written at the end only
CASE = (
    empty()
    | copy(TUTORIAL / "system", "system")
    | copy(TUTORIAL / "constant", "constant")
    | copy(TUTORIAL / "0.orig", "0")
    | patch("system/controlDict", endTime=0.03, writeInterval=3)
    | patch("system/controlDict.yaml", endTime=0.03, writeInterval=3)
)

#: the probe at 0.03 s (to 1e-6 K): iterations per time step, the fluid's wall T (mean, min, max).
#: Aitken starts every step afresh (from relaxation 0.1); carrying the step before's last
#: residual and factor into a step, as the probe's code did, took 15 in each step
PROBE_ITERATIONS = [15, 14, 12]
PROBE_WALL_T = np.array([301.315643, 300.962216, 301.347602])

#: the fluid's solves whose runs :func:`run_cht` counts: the flow's and the energy's
COUNTED_OPERATIONS = ("momentum", "continuity", "solve_energy", "solve_T")


def meshed(pipeline: Pipeline, path: Path) -> CaseDir:
    """*pipeline* built at *path*, its regions ``fluid`` and ``solid`` meshed by ``blockMesh``."""
    case = pipeline.build_at(path)
    for region in ("fluid", "solid"):
        run(case, tool("blockMesh", "-region", region))
    return case


def _solid_energy(ctx: Context) -> float:
    """The solid's heat content ``rho cp sum(V T)``, in J per metre of depth."""
    conduction = ctx.models["conduction"]
    volumes = np.asarray(ctx.models["neon_runtime"].nf_mesh.cell_volumes.copy_to_host())
    cells = np.asarray(ctx.fields["T"].internal_vector().copy_to_host())
    return float(conduction.rho_cp * np.dot(volumes, cells))


def _solid_step(ctx: Context) -> dict[str, float]:
    """The step's ``deltaT``, the heat content at its end and the heat flowing in through
    the coupled ``top`` and the fixed-temperature ``bottom`` (W per metre of depth)."""
    (top,) = ctx.models["conduction"].patches
    bottom = ConductionPatch("T", "bottom", ctx)
    return {
        "deltaT": float(ctx.time.delta_t),
        "energy": _solid_energy(ctx),
        "heat_in_top": float(np.dot(top.heat_in, top.areas)),
        "heat_in_bottom": float(
            np.dot(bottom.h * (bottom.wall_T() - bottom.cell_T()), bottom.areas)
        ),
    }


class _Runs(Outcomes):
    """Also how often the fluid ran each of ``COUNTED_OPERATIONS``, and the solid's steps."""

    def __init__(self) -> None:
        super().__init__()
        # written by the fluid's thread only
        self.runs = dict.fromkeys(COUNTED_OPERATIONS, 0)
        # written by the solid's thread only
        self.solid_steps: list[dict[str, float]] = []

    def before_operation(self, op: Any, ctx: Context) -> None:
        # the region's thread is named after it (run_participants)
        region = threading.current_thread().name
        if region == "fluid" and op.operation_name in self.runs:
            self.runs[op.operation_name] += 1
        # start_step runs once a step, before the solid's first solve
        if region == "solid" and op.operation_name == "start_step":
            self.solid_steps.append({"start_energy": _solid_energy(ctx)})

    def after_operation(self, op: Any, ctx: Context) -> None:
        # write_output runs once a step, after the loop's final pass
        if threading.current_thread().name == "solid" and op.operation_name == "write_output":
            self.solid_steps[-1].update(_solid_step(ctx))


def _fluid(ctx: Context) -> dict[str, Any]:
    """Each coupled patch of the fluid: its type, face centres, areas, wall ``T`` and ``q``."""
    mesh = ctx.fields["T"].mesh()
    return {
        patch.patch: {
            "type": type(patch).__name__,
            "points": np.asarray(coupling(ctx).geometry.face_centres(patch.patch)).copy(),
            "areas": np.asarray(mesh.magSf()[patch.patch]).copy(),
            "wall_T": np.asarray(patch.wall_T()).copy(),
            "q": np.asarray(patch.heat_flux()).copy(),
        }
        for patch in ctx.models["coupled_patches"]
    }


def run_cht() -> dict[str, Any]:
    """What the coupled multiRun case in the cwd computed: both regions, counts and steps."""
    outcomes = _Runs()
    with observe(outcomes):
        regions = run_multi()
    fluid, solid = regions["fluid"], regions["solid"]
    iterations = {name: outcomes.iterations(ctx) for name, ctx in regions.items()}
    (top,) = solid.models["conduction"].patches
    return {
        "fluid": _fluid(fluid),
        "runs": outcomes.runs,
        "kept_entries": fluid.models["writer"].hook.entries,
        "solid": {
            "q_out": -np.asarray(top.heat_in).copy(),
            "areas": np.asarray(top.areas).copy(),
        },
        "solid_steps": outcomes.solid_steps,
        "time": np.array([ctx.time.value for ctx in (fluid, solid)]),
        "iterations": {name: counts for name, counts in iterations.items() if counts},
    }


def read_interface_T() -> np.ndarray:
    """The values of ``T`` on the patch ``interface`` at time 0 of the case in the cwd."""
    # Foam::Time and fvMesh keep raw references: the argList, Time and mesh stay bound
    arg_list = pyf.argList(["read_interface_T"])
    runtime = pyf.Time(arg_list)
    mesh = pyf.fvMesh(runtime)
    T = pyf.volScalarField.read_field(mesh, "T")
    return np.asarray(T["interface"]).copy()


def written_interface_T(case: CaseDir, path: Path, part: str = ".") -> np.ndarray:
    """The interface values of ``T`` the fluid of *case* wrote at 0.03 s, staged at *path*.

    *part* is where the fluid wrote: the case, or its ``processor<N>`` under MPI. The
    region's files are staged as a case at time ``0``: pybFoam constructs no ``instant`` to
    set the time.
    """
    written = case.path / part
    staged = (
        empty()
        | copy(case.path / "system" / "fluid", "system")
        | copy(case.path / "system" / "controlDict", "system/controlDict")
        | copy(written / "constant" / "fluid", "constant")
        | copy(written / "0.03" / "fluid" / "T", "0/T")
    ).build_at(path)
    return run(staged, read_interface_T)
