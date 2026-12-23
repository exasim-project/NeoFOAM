# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The heatConductionNeoN runs this folder's tests start with ``_helpers.run``; their meshing."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from _helpers import run, tool
from framework.coupling.regions import Outcomes

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.framework.coupling import coupling
from neofoam.framework.execution_observer import observe
from neofoam.solver.heatConductionNeoN import heatConductionNeoN
from neofoam.solver.heatConductionNeoN import run as run_single
from neofoam.solver.multiRun import run as multi_run
from neofoam.tooling.casebuild import CaseDir, Pipeline


@dataclass(frozen=True)
class Interface:
    """A coupled patch at the end of the run, per face in mesh order."""

    type: str
    points: np.ndarray
    wall_T: np.ndarray
    heat_flux: np.ndarray
    face_T: np.ndarray
    written_T: np.ndarray


@dataclass(frozen=True)
class Region:
    """A region's ``T``, time (value, index, deltaT) and coupled patches at the end of the run."""

    T: np.ndarray
    time: tuple[float, int, float]
    patches: dict[str, Interface]


@dataclass(frozen=True)
class Coupled:
    """The regions of a multiRun and, per leading region, its coupling iterations per step."""

    regions: dict[str, Region]
    iterations: dict[str, list[int]]


def build_meshed(pipeline: Pipeline, path: Path, *regions: str) -> CaseDir:
    """*pipeline* built at *path*, blockMeshed in each mesh region of *regions*, else in its own."""
    case = pipeline.build_at(path)
    region_args: list[tuple[str, ...]] = [("-region", region) for region in regions] or [()]
    for args in region_args:
        run(case, tool("blockMesh", *args))
    return case


def _host(vector: Any) -> np.ndarray:
    """A NeoN vector copied to the host."""
    return np.asarray(vector.copy_to_host()).copy()


def _region(ctx: Context) -> Region:
    """What :class:`Region` holds of the finished region ``ctx``."""
    # T as written at the last time: pybFoam binds no boundaryField()
    written_field = nfb.read_scalar_volume_field(ctx.models["neon_runtime"], "T")
    written = _host(written_field.boundary_data_value())
    face_T = _host(ctx.fields["T"].boundary_data_value())
    geometry = coupling(ctx).geometry
    patches = {
        patch.patch: Interface(
            type=type(patch).__name__,
            points=np.asarray(geometry.face_centres(patch.patch)).copy(),
            wall_T=np.asarray(patch.wall_T()).copy(),
            # into the region, per face area: the two-point flux of every coupled patch
            heat_flux=np.asarray(patch.h * (patch.wall_T() - patch.cell_T())).copy(),
            face_T=face_T[patch.faces],
            written_T=written[patch.faces],
        )
        for patch in ctx.models["conduction"].patches
    }
    time = (ctx.time.value, ctx.time.index, ctx.time.delta_t)
    return Region(_host(ctx.fields["T"].internal_vector()), time, patches)


def solve() -> np.ndarray:
    """``T`` after heatConductionNeoN ran the case in the cwd."""
    ctx = run_single(["heatConductionNeoN"])
    return _host(ctx.fields["T"].internal_vector())


def solve_region(mesh_region: str) -> np.ndarray:
    """``T`` after heatConductionNeoN ran the mesh region *mesh_region* of the case in the cwd."""
    runtime = heatConductionNeoN.instantiate(argv=["heatConductionNeoN"], mesh_region=mesh_region)
    ctx = runtime.run()
    return _host(ctx.fields["T"].internal_vector())


def run_multi_run() -> None:
    """multiRun on the case in the cwd, as ``python -m neofoam.solver.multiRun`` runs it."""
    multi_run()


def solve_coupled() -> Coupled:
    """Each region at the end of multiRun on the case in the cwd, and the coupling iterations."""
    outcomes = Outcomes()
    with observe(outcomes):
        regions = multi_run()
    iterations = {name: outcomes.iterations(ctx) for name, ctx in regions.items()}
    return Coupled(
        regions={name: _region(ctx) for name, ctx in regions.items()},
        iterations={name: counts for name, counts in iterations.items() if counts},
    )
