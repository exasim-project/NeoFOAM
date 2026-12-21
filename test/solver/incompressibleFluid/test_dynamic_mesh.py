# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Moving-mesh support: mesh selection, ``Uf``, the DyM controls, and the flux chain.

``pimpleFoam`` is a moving-mesh solver — it builds its mesh with
``dynamicFvMesh::New``, calls ``mesh.controlledUpdate()`` at the head of every
outer corrector, and closes ``pEqn.H`` on ``fvc::correctUf`` +
``fvc::makeRelative``, so the flux it carries into the next step is relative to
the mesh motion. This module pins those consequences on a case where every
number is derivable by hand.

**Case.** ``cases/moving_four_cell_channel`` — a duct of four unit cells along x with a uniform
``(1 0 0)`` inflow and ``slip`` side walls (:data:`_DUCT`). The ``constant/dynamicMeshDict``
of :data:`_SLIDING` slides the whole mesh along x at a constant ``0.25 m/s``
(``linearMotion``, i.e. displacement ``velocity*t`` exactly). The static twin is the same
case without that dictionary, which is the sole thing that may switch mesh motion on.

The solution stays the uniform ``(1 0 0)`` it starts from — a uniform field with
consistent boundary conditions leaves every term of the momentum equation zero —
so on unit faces:

* the *absolute* face flux is ``1``;
* the mesh flux is the swept volume per step, ``area*velocity`` = ``0.25``;
* hence the flux the solver carries, ``phi``, is ``1 - 0.25 = 0.75`` on a moving
  mesh and stays ``1`` on the static twin;
* ``Uf`` is the face velocity ``(1 0 0)`` — ``fvc::correctUf`` reproduces it from
  the corrected ``U``/``phi`` only if the relative/absolute bookkeeping is right.

Tolerances are ``atol`` only: the quantities are exact in binary arithmetic and
the pressure solves converge to a zero solution, so a few ulp is the whole error
budget.

Each test below states the moving expectation *and* the static control, because
the static twin is what makes the moving number attributable to mesh motion:
the two cases differ in the ``dynamicMeshDict`` alone, so a claim like "the flux
is relative" is only meaningful next to "and absolute without it".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from _helpers import run
from _templates.control import CONTROL
from _templates.turbulence import LAMINAR

from neofoam.fields.bc import SlipBC
from neofoam.solver.incompressibleFluid.incompressibleFluid import run as solve_fluid
from neofoam.tooling.casebuild import (
    Patch,
    block_mesh,
    box,
    configs,
    empty,
    field,
    from_template,
    write,
)
from neofoam.viscosity.config import TransportPropertiesConfig

from .four_cell_channel_cases import FOUR_CELL_CHANNEL_FIELDS

_HERE = Path(__file__).parent

#: The duct's mesh: four unit cells along x, inlet at x = 0, outlet at x = 4.
_MOVING_ROW = box(
    n=(4, 1, 1),
    dims=(4.0, 1.0, 1.0),
    patches={
        "inlet": Patch("xMin"),
        "outlet": Patch("xMax"),
        "walls": Patch("yMin", "yMax", type="wall"),
        "frontAndBack": Patch("zMin", "zMax", type="empty"),
    },
)

#: The static duct: its own dictionaries, and the four-cell channel's ``0/`` with slip walls.
_DUCT = (
    from_template(_HERE / "cases" / "moving_four_cell_channel")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "pimpleFoam",
            "endTime": 1,
            "deltaT": 0.25,
            "writeInterval": 4,
            "writePrecision": 17,
            "timePrecision": 16,
        },
    )
    | LAMINAR
    | configs(TransportPropertiesConfig(nu=0.01))
    | FOUR_CELL_CHANNEL_FIELDS
    | field("U", bc={"walls": SlipBC()})
    | field("p", bc={"walls": SlipBC()})
    | block_mesh(_MOVING_ROW)
)

#: ``constant/dynamicMeshDict``: ``linearMotion`` at 0.25 m/s along x.
_MESH_VELOCITY_X = 0.25

#: The whole mesh slides along x. ``linearMotion`` displaces by ``velocity*t`` exactly, so
#: the volume every face sweeps per time step is exactly ``area*velocity``, which makes the
#: mesh flux a number the tests can state.
_SLIDING = empty() | write(
    "constant/dynamicMeshDict",
    {
        "dynamicFvMesh": "dynamicMotionSolverFvMesh",
        "motionSolver": "solidBody",
        "solidBodyMotionFunction": "linearMotion",
        "linearMotionCoeffs": {"velocity": f"({_MESH_VELOCITY_X} 0 0)"},
    },
)

#: ``system/controlDict``: the run ends at t = 1 s.
_END_TIME = 1.0

#: ``0/U``: the uniform inflow the whole solution stays at.
_FLOW_VELOCITY_X = 1.0

#: Undisplaced cell-centre x of the four unit cells (:data:`_MOVING_ROW`).
_CENTRES_X0 = np.array([0.5, 1.5, 2.5, 3.5])

#: The faces between the four cells.
_INTERNAL_FACES = 3

#: A few ulp on O(1) fluxes; see the module docstring.
_ATOL = 1e-12


@dataclass(frozen=True)
class Duct:
    """The duct at the end of the run: its mesh, the flux and the face velocity ``Uf``."""

    mesh_type: str
    dynamic: bool
    moving: bool
    controls: dict[str, Any]
    cell_centres: np.ndarray
    phi: np.ndarray
    Uf: Optional[np.ndarray]


def solve() -> Duct:
    """Run the solver to the end time."""
    ctx = solve_fluid(["incompressibleFluid"])
    mesh, Uf = ctx.mesh, ctx.models["Uf"]
    return Duct(
        mesh_type=type(mesh).__name__,
        dynamic=mesh.dynamic(),
        moving=mesh.moving(),
        controls=ctx.models["dynamic_mesh_controls"].model_dump(),
        cell_centres=np.asarray(mesh.C().internalField()).copy(),
        phi=np.asarray(ctx.fields["phi"].internalField()).copy(),
        Uf=None if Uf is None else np.asarray(Uf.internalField()).copy(),
    )


# --- mesh selection --------------------------------------------------------


def test_only_a_case_with_a_dynamicMeshDict_gets_a_motion_solver(tmp_path: Path) -> None:
    moving_case = (_DUCT | _SLIDING).build_at(tmp_path / "moving")
    static_case = _DUCT.build_at(tmp_path / "static")

    moving = run(moving_case, solve)
    static = run(static_case, solve)

    assert (moving.mesh_type, moving.dynamic) == ("dynamicFvMesh", True)
    assert (static.mesh_type, static.dynamic) == ("fvMesh", False)


# --- Uf (createUfIfPresent.H) ---------------------------------------------


def test_the_face_velocity_is_built_only_on_a_dynamic_mesh(tmp_path: Path) -> None:
    moving_case = (_DUCT | _SLIDING).build_at(tmp_path / "moving")
    static_case = _DUCT.build_at(tmp_path / "static")

    moving = run(moving_case, solve)
    static = run(static_case, solve)

    assert moving.Uf is not None
    inflow = np.tile([_FLOW_VELOCITY_X, 0.0, 0.0], (_INTERNAL_FACES, 1))
    assert moving.Uf == pytest.approx(inflow, rel=0, abs=_ATOL)
    assert static.Uf is None


# --- createDyMControls.H defaults -----------------------------------------


def test_correct_phi_defaults_to_the_meshs_dynamic_flag(tmp_path: Path) -> None:
    moving_case = (_DUCT | _SLIDING).build_at(tmp_path / "moving")
    static_case = _DUCT.build_at(tmp_path / "static")

    moving = run(moving_case, solve)
    static = run(static_case, solve)

    # `correctPhi` defaults to mesh.dynamic(), the other two to False.
    off = {"checkMeshCourantNo": False, "moveMeshOuterCorrectors": False}
    assert moving.controls == {"correctPhi": True, **off}
    assert static.controls == {"correctPhi": False, **off}


# --- mesh.update() in the time loop ---------------------------------------


def test_the_time_loop_moves_only_the_dynamic_mesh(tmp_path: Path) -> None:
    moving_case = (_DUCT | _SLIDING).build_at(tmp_path / "moving")
    static_case = _DUCT.build_at(tmp_path / "static")

    moving = run(moving_case, solve)
    static = run(static_case, solve)

    # Without the mesh-motion step the points never change and polyMesh::moving()
    # stays False; with it the duct has slid velocity*endTime downstream.
    slid = _CENTRES_X0 + _MESH_VELOCITY_X * _END_TIME
    assert moving.moving is True
    assert moving.cell_centres[:, 0] == pytest.approx(slid, rel=0, abs=_ATOL)
    assert static.moving is False
    assert static.cell_centres[:, 0] == pytest.approx(_CENTRES_X0, rel=0, abs=_ATOL)


# --- the flux the solver carries (fvc::makeRelative) -----------------------


def test_the_flux_is_relative_to_the_mesh_motion(tmp_path: Path) -> None:
    moving_case = (_DUCT | _SLIDING).build_at(tmp_path / "moving")
    static_case = _DUCT.build_at(tmp_path / "static")

    moving = run(moving_case, solve)
    static = run(static_case, solve)

    # Unit faces: the absolute flux is the flow velocity and the mesh flux is the mesh
    # velocity, so what pEqn.H hands on is their difference. A run that moved the mesh but
    # skipped makeRelative would read 1.0 here, which is the static twin's value.
    relative = np.full(_INTERNAL_FACES, _FLOW_VELOCITY_X - _MESH_VELOCITY_X)
    absolute = np.full(_INTERNAL_FACES, _FLOW_VELOCITY_X)
    assert moving.phi == pytest.approx(relative, rel=0, abs=_ATOL)
    assert static.phi == pytest.approx(absolute, rel=0, abs=_ATOL)
