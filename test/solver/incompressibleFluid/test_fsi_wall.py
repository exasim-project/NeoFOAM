# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The fluid's fluid-structure port: a moving region coupled to a solid that moves its wall.

``FSI_WALL`` (``_templates/fluid.py``): region ``fluid/`` is the unit square in 4 x 4
cells (``U = (y, 0, 0)``, a displacementLaplacian moving mesh) whose ``bottom`` is coupled in
``0/pointDisplacement`` (``coupled coupledDisplacement``, a fixedValue patch); region
``wall/`` is the test-only ``wallMotion``: it prescribes ``D = (0, 0.02 sin(pi x), 0)`` at
9 points on y = 0 and keeps the traction it receives at their 8 midpoints. Two time
steps, serial, nearest-neighbour mapping; the traction converges once a pass repeats the
one before.

- The fluid receives D at its patch points: its bottom points end at their start plus D
  (the 5 x-positions of the 4 x 4 mesh are among the wall's 9, so the mapping is exact).
- It sends the traction of its last pass at its face centres: what the wall kept is
  ``wall_traction`` of the fluid's final state, each wall face taking its nearest fluid face.
- Every repeated pass restores U, p, phi, Uf, the mesh points and the motion solver's
  fields: since D does not change, the passes of a step (at most 5) end on the U of one pass
  (``maxIterations: 1``), to round-off (``RESTORE_TOL``); without the restore every pass
  would solve on from the one before, and the traction would not converge.
- The fluid writes once per time step, not once per pass.
- ``K_EPSILON`` (laid over it, k-epsilon with wall functions): the repeated passes
  also restore the turbulence model's k, epsilon and nut, so its passes end on the U, k,
  epsilon and nut of one pass too; without, each pass's correct would solve on from the last.

Each run is ``run_fsi_wall`` under ``_helpers.run``: OpenFOAM keeps per-process state.
Tolerances: the points are blockMesh's plus the received displacement, exact to round-off
of the unit square (``POINTS_TOL``); the restored passes differ from one pass by the
round-off of the solves to 1e-12, ``RESTORE_TOL`` of each field's peak.
"""

import importlib
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pybFoam as pyf
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.fluid import FSI_WALL, fsi_coupling

from neofoam.fields.bc import EmptyBC, WallFunctionBC
from neofoam.framework.context import Context
from neofoam.framework.coupling import coupling
from neofoam.framework.execution_observer import ExecutionObserver, observe
from neofoam.framework.operations import Operation
from neofoam.solver.multiRun import run as run_multi
from neofoam.tooling.casebuild import Dim, Pipeline, empty, field, patch, write
from solver.incompressibleFluid.wall_motion_solver import wallMotion

MULTI_RUN = importlib.import_module("neofoam.solver.multiRun.multiRun")
AMPLITUDE = 0.02
POINTS_TOL = 1e-12
RESTORE_TOL = 1e-10

#: the walls of FSI_WALL's fluid
_WALLS = ("bottom", "top", "sides")
#: the solver of k and epsilon, U's
_K_EPSILON_SOLVER = {
    "solver": "PBiCGStab",
    "preconditioner": "DILU",
    "tolerance": 1e-12,
    "relTol": 0,
}


def _wall_function(name: str, kind: str, value: float, dimensions: Dim) -> Pipeline:
    """The region fluid's ``name``: ``value`` inside, the wall function ``kind`` on its walls."""
    return empty() | field(
        f"fluid/{name}",
        dimensions=dimensions,
        internal=value,
        bc={
            **dict.fromkeys(_WALLS, WallFunctionBC(type=kind, value=value)),
            "frontAndBack": EmptyBC(),
        },
    )


#: FSI_WALL with k-epsilon and wall functions
K_EPSILON = (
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
            "divSchemes.div(phi,k)": "bounded Gauss upwind",
            "divSchemes.div(phi,epsilon)": "bounded Gauss upwind",
        },
    )
    | patch(
        "system/fluid/fvSolution",
        {
            f"solvers.{name}": _K_EPSILON_SOLVER
            for name in ("k", "kFinal", "epsilon", "epsilonFinal")
        },
    )
    | _wall_function("k", "kqRWallFunction", 0.01, Dim(length=2, time=-2))
    | _wall_function("epsilon", "epsilonWallFunction", 0.01, Dim(length=2, time=-3))
    | _wall_function("nut", "nutkWallFunction", 0.0, Dim(length=2, time=-1))
)


class _Writes(ExecutionObserver):
    """The times the fluid's ``write_output`` ran at, once per run. Thread safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.times: list[float] = []

    def after_operation(self, op: Operation, ctx: Context) -> None:
        if op.operation_name == "write_output" and ctx.region == "fluid":
            with self._lock:
                self.times.append(round(float(ctx.time.value), 10))


def _fluid(ctx: Context) -> dict[str, Any]:
    """What the tests check of the fluid region after the run."""
    mesh = ctx.mesh
    geometry = coupling(ctx).geometry
    (port,) = ctx.models["coupled_patches"]
    return {
        "port": type(port).__name__,
        "moving": bool(mesh.moving()),
        "bottom_points": np.asarray(geometry.patch_points("bottom")).copy(),
        "bottom_faces": np.asarray(geometry.face_centres("bottom")).copy(),
        "traction": np.asarray(port.send().traction).copy(),
        "U": np.asarray(ctx.fields["U"].internalField()).copy(),
        "turbulence": {
            name: np.asarray(pyf.volScalarField.from_registry(mesh, name).internalField()).copy()
            for name in ctx.models["turbulence"].state_fields()
        },
        "state": list(coupling(ctx).iteration_state._fields)
        + sorted(coupling(ctx).iteration_state._objects),
        "kept_entries": ctx.models["writer"].hook.entries,
    }


def run_fsi_wall() -> dict[str, Any]:
    """The coupled case in the cwd, its wall the test-only wallMotion: what the tests check."""
    resolve = MULTI_RUN.resolve_solver
    MULTI_RUN.resolve_solver = lambda name: wallMotion if name == "wallMotion" else resolve(name)
    writes = _Writes()
    with observe(writes):
        regions = run_multi()
    wall = regions["wall"]
    return {
        "fluid": {**_fluid(regions["fluid"]), "writes": writes.times},
        "wall": {
            "faces": np.asarray(wall.models["coupling"].geometry.faces).copy(),
            "traction": np.asarray(wall.models["tractions"][-1]).copy(),
            "passes": wall.models["passes"],
        },
    }


def _run(tmp: Path, max_iterations: int, overlay: Optional[Pipeline] = None) -> dict[str, Any]:
    """``run_fsi_wall`` of the case (``overlay``'s steps on it), ``max_iterations`` passes per
    step."""
    name = "fsiWall" if overlay is None else "fsiWallKEpsilon"
    pipeline = FSI_WALL | write("system/coupling.yaml", fsi_coupling(max_iterations))
    case = (pipeline if overlay is None else pipeline | overlay).build_at(
        tmp / f"{name}_{max_iterations}"
    )
    run(case, tool("blockMesh", "-region", "fluid"))
    return run(case, run_fsi_wall)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[int, dict[str, Any]]:
    """The results of a run with 5 passes per step and of one with 1, by passes."""
    tmp = tmp_path_factory.mktemp("fsiWall")
    return {passes: _run(tmp, passes) for passes in (5, 1)}


@pytest.fixture(scope="module")
def turbulent_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[int, dict[str, Any]]:
    """As :func:`runs`, with k-epsilon (``fsiWallKEpsilon``)."""
    tmp = tmp_path_factory.mktemp("fsiWallKEpsilon")
    return {passes: _run(tmp, passes, K_EPSILON) for passes in (5, 1)}


def test_fsi_wall_fluid_binds_a_coupled_displacement_port(
    runs: dict[int, dict[str, Any]],
) -> None:
    fluid = runs[5]["fluid"]

    assert fluid["port"] == "CoupledDisplacement"
    assert fluid["moving"]


def test_fsi_wall_fluid_declares_its_iteration_state(
    runs: dict[int, dict[str, Any]],
) -> None:
    assert runs[5]["fluid"]["state"] == [
        "U",
        "p",
        "phi",
        "Uf",
        "cellDisplacement",
        "mesh",
        "pointDisplacement",
    ]


def test_fsi_wall_fluid_keeps_the_coupled_entry_in_written_point_displacements(
    runs: dict[int, dict[str, Any]],
) -> None:
    # written pointDisplacement files keep the coupled entry, so a restart stays coupled
    assert runs[5]["fluid"]["kept_entries"] == {
        "pointDisplacement": {"bottom": "coupledDisplacement"}
    }


def test_fsi_wall_fluid_mesh_moves_its_patch_points_by_the_received_displacement(
    runs: dict[int, dict[str, Any]],
) -> None:
    points = runs[5]["fluid"]["bottom_points"]
    moved = points.copy()
    moved[:, 1] = AMPLITUDE * np.sin(np.pi * points[:, 0])

    assert points.shape == (10, 3)  # 5 along x, in both planes
    expected_x = np.repeat([0.0, 0.25, 0.5, 0.75, 1.0], 2)
    assert_close(np.sort(points[:, 0]), expected_x, POINTS_TOL, "fsiWall: bottom points' x")
    # in units of the unit square, as the x positions
    assert_close(points, moved, POINTS_TOL, "fsiWall: bottom points moved by D")


def test_fsi_wall_fluid_sends_its_traction_at_the_face_centres(
    runs: dict[int, dict[str, Any]],
) -> None:
    fluid, wall = runs[5]["fluid"], runs[5]["wall"]
    faces = fluid["bottom_faces"][:, :2]
    nearest = [int(np.argmin(np.linalg.norm(faces - x[:2], axis=1))) for x in wall["faces"]]
    traction = fluid["traction"]

    assert traction.shape == (4, 3)
    np.testing.assert_array_equal(wall["traction"], traction[nearest])
    assert np.all(np.isfinite(traction)) and np.all(np.abs(traction[:, :2]) > 0)
    np.testing.assert_array_equal(traction[:, 2], 0.0)  # a 2-D flow


def test_fsi_wall_repeats_its_passes_until_the_traction_converged(
    runs: dict[int, dict[str, Any]],
) -> None:
    passes = runs[5]["wall"]["passes"]
    # converged at the second pass, then the final one; 1 pass per step without iterations
    assert passes == [0.01] * 3 + [0.02] * 3
    assert runs[1]["wall"]["passes"] == [0.01, 0.02]


def test_fsi_wall_repeated_passes_start_from_the_state_of_the_time_step(
    runs: dict[int, dict[str, Any]],
) -> None:
    assert_close(
        runs[5]["fluid"]["U"],
        runs[1]["fluid"]["U"],
        RESTORE_TOL,
        "fsiWall: U after 3 passes per step against 1",
    )


def test_fsi_wall_fluid_writes_once_per_time_step(
    runs: dict[int, dict[str, Any]],
) -> None:
    # 3 passes per step, each a write step (writeInterval 1)
    assert runs[5]["fluid"]["writes"] == [0.01, 0.02]
    assert runs[1]["fluid"]["writes"] == [0.01, 0.02]


def test_fsi_wall_turbulent_fluid_declares_its_turbulence_fields(
    turbulent_runs: dict[int, dict[str, Any]],
) -> None:
    state = turbulent_runs[5]["fluid"]["state"]

    assert {"k", "epsilon", "nut"} <= set(state), state


@pytest.mark.parametrize("field", ["U", "k", "epsilon", "nut"])
def test_fsi_wall_turbulent_repeated_passes_start_from_the_state_of_the_time_step(
    turbulent_runs: dict[int, dict[str, Any]], field: str
) -> None:
    def values(passes: int) -> Any:
        fluid = turbulent_runs[passes]["fluid"]
        return fluid["U"] if field == "U" else fluid["turbulence"][field]

    assert_close(
        values(5),
        values(1),
        RESTORE_TOL,
        f"fsiWallKEpsilon: {field} after 3 passes per step against 1",
    )
