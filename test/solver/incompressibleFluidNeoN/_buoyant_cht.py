# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The buoyant CHT case, its variants, and the multiRun function ``_helpers.run`` runs on it."""

import threading
from pathlib import Path
from typing import Any, Optional

import neon._neon as nn
import numpy as np
from _helpers import run, tool
from _templates.neon_fluid import BUOYANT_CHT, CHT_LOOP, PLATE_TOP_T
from framework.coupling.regions import Outcomes

from neofoam.fields.bc import EmptyBC, GenericBC, ZeroGradientBC
from neofoam.framework.context import Context
from neofoam.framework.coupling.loop._loop_op import CouplingLoopOp
from neofoam.framework.execution_observer import observe
from neofoam.solver.multiRun import run as run_multi
from neofoam.solver.neon_runtime import NeoNGeometry
from neofoam.tooling.casebuild import CaseDir, Dim, Pipeline, empty, field, patch, write

#: The same Dirichlet-Neumann loop, but around the fluid's energy equation alone (``solve_T``,
#: after its PIMPLE loop): each step solves momentum and pressure once, with the buoyancy of the
#: step before, then repeats only the energy equations of both regions.
_ENERGY_LOOP = CHT_LOOP | {
    "wraps": {"fluid": {"operations": ["solve_T"]}, "solid": {"operations": ["solve_T"]}}
}
ENERGY_ONLY = empty() | patch("system/coupling.yaml", {"couplings": [_ENERGY_LOOP]})

#: The energy-only loop with a Robin (mixed) interface instead of Dirichlet-Neumann: both sides
#: ``coupledMixed``, each takes the partner's near-wall temperature and ``kDelta``, so only ``T``
#: is checked for convergence. No relaxation.
MIXED = (
    empty()
    | patch(
        "system/coupling.yaml",
        {"couplings": [_ENERGY_LOOP | {"convergence": CHT_LOOP["convergence"][:1]}]},
    )
    | field(
        "fluid/T",
        bc={"interface": GenericBC(type="calculated", coupled="coupledMixed", value=300.0)},
    )
    | field(
        "solid/T",
        bc={"top": GenericBC(type="calculated", coupled="coupledMixed", value=PLATE_TOP_T)},
    )
)

#: The heat flow into the fluid through the coupled interface, as a table.
HEAT_FLOW = empty() | write(
    "system/fluid/postProcess.yaml",
    {
        "tables": [
            {
                "name": "heat_interface",
                "source": {"type": "wallHeatFlux", "patch": "interface"},
                "pipeline": [{"type": "surfIntegrate", "name": "heat_interface"}],
            }
        ]
    },
)

#: The fluid's energy equation under-relaxed.
RELAXED_T = empty() | patch(
    "system/fluid/fvSolution", {"relaxationFactors": {"equations": {"T": 0.7, "TFinal": 0.7}}}
)

#: The turbulence solver settings of the k-epsilon fluid.
_TURBULENCE_SOLVER = {
    "solver": "PBiCGStab",
    "preconditioner": "diagonal",
    "tolerance": 1e-14,
    "relTol": 0,
    "maxIter": 2000,
}
_AT_REST = {
    "interface": ZeroGradientBC(),
    "ceiling": ZeroGradientBC(),
    "sides": ZeroGradientBC(),
    "frontAndBack": EmptyBC(),
}

#: A k-epsilon fluid with backward time stepping, and one parallel loop around each region's
#: whole time step (no wraps) with exactly three passes a step (the limit is never met): every
#: repeated pass re-runs the fluid's PIMPLE loop and its turbulence correction.
TURBULENT_WHOLE_STEP = (
    empty()
    | write(
        "constant/fluid/turbulenceProperties",
        {
            "simulationType": "RAS",
            "RAS": {"RASModel": "kEpsilon", "turbulence": "on", "printCoeffs": "off"},
        },
    )
    | patch(
        "system/fluid/fvSchemes",
        {
            "ddtSchemes.default": "backward",
            "divSchemes.div(phi,k)": "Gauss upwind",
            "divSchemes.div(phi,epsilon)": "Gauss upwind",
            "wallDist": {"method": "meshWave"},
        },
    )
    | patch(
        "system/fluid/fvSolution",
        {
            f"solvers.{name}": _TURBULENCE_SOLVER
            for name in ("k", "kFinal", "epsilon", "epsilonFinal")
        },
    )
    | field("fluid/k", dimensions=Dim(length=2, time=-2), internal=1e-4, bc=_AT_REST)
    | field("fluid/epsilon", dimensions=Dim(length=2, time=-3), internal=1e-5, bc=_AT_REST)
    | patch(
        "system/coupling.yaml",
        {
            "couplings": [
                {
                    "name": "cht",
                    "scheme": "parallel",
                    "maxIterations": 3,
                    "exchanges": ["interface"],
                    "convergence": [{"type": "relative", "data": "T", "limit": 1.0e-30}],
                }
            ]
        },
    )
)

#: the fluid's fields a repeated coupling pass must start from as the step's first did
_PASS_START_FIELDS = ("U", "p", "p_rgh", "phi", "T", "rhok")
#: the turbulence model's fields, recorded when the model has them
_TURBULENCE_FIELDS = ("k", "epsilon", "nut")
#: the fields whose old times are recorded too (``.old``; ``.oldOld`` from the second step)
_OLD_TIME_FIELDS = ("U", "phi", "T", "k", "epsilon")
#: the fluid's solves whose runs are counted: the flow's and the energy's
_COUNTED_OPERATIONS = ("momentum", "continuity", "solve_energy", "solve_T")


def meshed(path: Path, variant: Optional[Pipeline] = None) -> CaseDir:
    """``BUOYANT_CHT`` with *variant* laid over it, built at *path*, both regions meshed."""
    case = (BUOYANT_CHT if variant is None else BUOYANT_CHT | variant).build_at(path)
    for region in ("fluid", "solid"):
        run(case, tool("blockMesh", "-region", region))
    return case


def _cells(field: Any) -> np.ndarray:
    """A NeoN field's cell values on the host."""
    return np.asarray(field.internal_vector().copy_to_host()).copy()


def _pass_start(ctx: Context) -> dict[str, np.ndarray]:
    """The fluid's cell values, of the turbulence model's fields and of the old times."""
    turbulence = ctx.models["turbulence"]
    fields = {name: ctx.fields[name] for name in _PASS_START_FIELDS}
    fields.update(
        {name: turbulence.field(name) for name in _TURBULENCE_FIELDS if turbulence.has_field(name)}
    )
    start = {name: _cells(field) for name, field in fields.items()}
    for name in _OLD_TIME_FIELDS:
        if name not in fields:
            continue
        old = nn.old_time(fields[name])
        start[f"{name}.old"] = _cells(old)
        # old_time creates a missing level: read the old-old one only once a step made it
        if ctx.time.index >= 2:
            start[f"{name}.oldOld"] = _cells(nn.old_time(old))
    return start


class _PassStarts(Outcomes):
    """Also the largest change of each fluid field between a step's first and later passes.

    Each pass is recorded at its first ``momentum``, after the step's first-pass
    operations (the time step, the rotation of the old times) and before any solve.
    """

    def __init__(self) -> None:
        super().__init__()
        self._first: dict[str, np.ndarray] = {}
        self._iteration: Optional[int] = None
        # written by the fluid's thread only
        self.change: dict[str, float] = {}
        self.runs = dict.fromkeys(_COUNTED_OPERATIONS, 0)

    def before_operation(self, op: Any, ctx: Context) -> None:
        # the region's thread is named after it (run_participants)
        if threading.current_thread().name != "fluid":
            return
        if op.operation_name in self.runs:
            self.runs[op.operation_name] += 1
        if op.operation_name == "momentum" and self._iteration is not None:
            self._record(self._iteration, _pass_start(ctx))
            self._iteration = None

    def after_loop_test(self, op: Any, ctx: Context, iteration: int, result: bool) -> None:
        loop = op.func
        if isinstance(loop, CouplingLoopOp) and loop.region == "fluid":
            # a loop around the energy alone runs no momentum: record nothing
            self._iteration = iteration if result else None

    def _record(self, iteration: int, start: dict[str, np.ndarray]) -> None:
        """Keep the first pass's values; the largest change of a later pass's."""
        # the observer counts the passes from 1
        if iteration == 1:
            self._first = start
            return
        for name, values in start.items():
            change = float(np.abs(values - self._first[name]).max())
            self.change[name] = max(self.change.get(name, 0.0), change)


def _side(patch: Any, geometry: NeoNGeometry) -> dict[str, Any]:
    """A coupled patch's type, face centres, face areas and wall temperature."""
    return {
        "type": type(patch).__name__,
        "points": np.asarray(geometry.face_centres(patch.patch)).copy(),
        "areas": np.asarray(patch.areas).copy(),
        "wall_T": np.asarray(patch.wall_T()).copy(),
    }


def _fluid(ctx: Context) -> dict[str, Any]:
    """The fluid's cells and coupled patches after the run."""
    geometry = NeoNGeometry(ctx.models["neon_runtime"])
    return {
        "cells": {
            "centres": np.asarray(geometry.cell_centres()).copy(),
            **{name: _cells(ctx.fields[name]) for name in ("U", "T", "p_rgh")},
        },
        "patches": {
            patch.patch: _side(patch, geometry) | {"q": np.asarray(patch.heat_flux()).copy()}
            for patch in ctx.models["coupled_patches"]
        },
    }


def _solid(ctx: Context) -> dict[str, Any]:
    """The solid's coupled patches after the run."""
    geometry = NeoNGeometry(ctx.models["neon_runtime"])
    return {
        # per face area, the two-point flux of every coupled patch
        patch.patch: _side(patch, geometry)
        | {"q_out": np.asarray(patch.h * (patch.cell_T() - patch.wall_T())).copy()}
        for patch in ctx.models["conduction"].patches
    }


def run_cht() -> dict[str, Any]:
    """Run multiRun on the case in the cwd; what the tests check."""
    outcomes = _PassStarts()
    with observe(outcomes):
        regions = run_multi()
    iterations = {name: outcomes.iterations(ctx) for name, ctx in regions.items()}
    return {
        "fluid": {
            **_fluid(regions["fluid"]),
            "pass_start_change": outcomes.change,
            "runs": outcomes.runs,
        },
        "solid": _solid(regions["solid"]),
        "time": {name: ctx.time.value for name, ctx in regions.items()},
        "iterations": {name: counts for name, counts in iterations.items() if counts},
    }
