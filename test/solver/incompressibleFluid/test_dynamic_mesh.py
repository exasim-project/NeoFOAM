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
``(1 0 0)`` inflow and ``slip`` side walls, whose ``constant/dynamicMeshDict``
slides the whole mesh along x at a constant ``0.25 m/s`` (``linearMotion``, i.e.
displacement ``velocity*t`` exactly). The static twin is the same case with only
that dictionary deleted, which is the sole thing that may switch mesh motion on.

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

The run needs a whole time loop and goes through ``_dynamic_mesh_worker.py``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from _helpers import run_worker
from _templates.control import CONTROL
from _templates.turbulence import LAMINAR

from neofoam.fields.bc import CalculatedBC, EmptyBC, SlipBC
from neofoam.tooling.casebuild import (
    SURFACE,
    CaseDir,
    Dim,
    Patch,
    block_mesh,
    box,
    configs,
    field,
    from_template,
    patch,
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

#: The moving duct: its own dictionaries, and the four-cell channel's ``0/`` with slip walls.
_CASE = (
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
)
_WORKER = _HERE / "_dynamic_mesh_worker.py"

#: ``constant/dynamicMeshDict``: ``linearMotion`` at 0.25 m/s along x.
_MESH_VELOCITY_X = 0.25

#: ``system/controlDict``: the run ends at t = 1 s.
_END_TIME = 1.0

#: ``0/U``: the uniform inflow the whole solution stays at.
_FLOW_VELOCITY_X = 1.0

#: The ``1/Uf`` a restart reads: what no ``fvc::interpolate(U)`` of the inflow gives.
_STORED_UF_X = 7.0

#: Undisplaced cell-centre x of the four unit cells (:data:`_MOVING_ROW`).
_CENTRES_X0 = np.array([0.5, 1.5, 2.5, 3.5])

#: A few ulp on O(1) fluxes; see the module docstring.
_ATOL = 1e-12


def _copy_initial_fields_to_end_time(case: CaseDir) -> None:
    """Copy ``0/`` to the end-time folder, so a run can start there."""
    shutil.copytree(case.path / "0", case.path / "1")


#: A ``1/Uf`` holding the face velocity ``(_STORED_UF_X 0 0)``.
_RESTART_UF = field(
    "Uf",
    kind=SURFACE,
    time=_END_TIME,
    dimensions=Dim.VELOCITY,
    internal=(_STORED_UF_X, 0.0, 0.0),
    bc={
        "inlet": CalculatedBC(value=(_STORED_UF_X, 0.0, 0.0)),
        "outlet": CalculatedBC(value=(_STORED_UF_X, 0.0, 0.0)),
        "walls": CalculatedBC(value=(_STORED_UF_X, 0.0, 0.0)),
        "frontAndBack": EmptyBC(),
    },
)


def _run(case: Path) -> dict:
    block_mesh(_MOVING_ROW)(CaseDir(case))
    return run_worker(_WORKER, case)


@pytest.fixture(scope="module")
def moving_four_cell_channel(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The moving duct, run to its end time."""
    case = _CASE.build_at(tmp_path_factory.mktemp("moving_four_cell_channel") / "case").path
    return _run(case)


@pytest.fixture(scope="module")
def static_four_cell_channel(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The same duct with only ``constant/dynamicMeshDict`` removed."""
    case = _CASE.build_at(tmp_path_factory.mktemp("staticFourCellChannel") / "case").path
    (case / "constant" / "dynamicMeshDict").unlink()
    return _run(case)


# --- mesh selection --------------------------------------------------------


def test_only_a_case_with_a_dynamicMeshDict_gets_a_motion_solver(
    moving_four_cell_channel: dict, static_four_cell_channel: dict
) -> None:
    assert (moving_four_cell_channel["mesh_type"], moving_four_cell_channel["dynamic"]) == (
        "dynamicFvMesh",
        True,
    )
    assert (static_four_cell_channel["mesh_type"], static_four_cell_channel["dynamic"]) == (
        "fvMesh",
        False,
    )


# --- Uf (createUfIfPresent.H) ---------------------------------------------


def test_the_face_velocity_is_built_only_on_a_dynamic_mesh(
    moving_four_cell_channel: dict, static_four_cell_channel: dict
) -> None:
    faces = np.asarray(moving_four_cell_channel["Uf"])
    np.testing.assert_allclose(
        faces,
        np.tile([_FLOW_VELOCITY_X, 0.0, 0.0], (len(faces), 1)),
        rtol=0,
        atol=_ATOL,
        err_msg="moving_four_cell_channel: Uf is not the face velocity fvc::correctUf should leave",
    )
    assert static_four_cell_channel["Uf"] is None


def test_a_restart_reads_the_face_velocity_stored_at_its_start_time(tmp_path: Path) -> None:
    # A restart at the end time: no corrector runs, so Uf is still what the start-up
    # built (correctUf would recompute it from U and phi in the first step).
    restart = (
        _CASE
        | _copy_initial_fields_to_end_time
        | _RESTART_UF
        | patch("system/controlDict", startTime=_END_TIME)
    )
    case = restart.build_at(tmp_path / "case").path

    faces = np.asarray(_run(case)["Uf"])

    np.testing.assert_allclose(
        faces,
        np.tile([_STORED_UF_X, 0.0, 0.0], (len(faces), 1)),
        rtol=0,
        atol=_ATOL,
        err_msg="moving_four_cell_channel restart: Uf was not read from 1/Uf",
    )


# --- createDyMControls.H defaults -----------------------------------------


def test_correct_phi_defaults_to_the_meshs_dynamic_flag(
    moving_four_cell_channel: dict, static_four_cell_channel: dict
) -> None:
    # `correctPhi` defaults to mesh.dynamic(), the other two to False.
    assert moving_four_cell_channel["dynamic_mesh_controls"] == {
        "correctPhi": True,
        "checkMeshCourantNo": False,
        "moveMeshOuterCorrectors": False,
    }
    assert static_four_cell_channel["dynamic_mesh_controls"] == {
        "correctPhi": False,
        "checkMeshCourantNo": False,
        "moveMeshOuterCorrectors": False,
    }


# --- mesh.update() in the time loop ---------------------------------------


def test_the_time_loop_moves_only_the_dynamic_mesh(
    moving_four_cell_channel: dict, static_four_cell_channel: dict
) -> None:
    # Without the mesh-motion step the points never change and polyMesh::moving()
    # stays False; with it the duct has slid velocity*endTime downstream.
    assert moving_four_cell_channel["moving"] is True
    np.testing.assert_allclose(
        np.asarray(moving_four_cell_channel["cell_centres"])[:, 0],
        _CENTRES_X0 + _MESH_VELOCITY_X * _END_TIME,
        rtol=0,
        atol=_ATOL,
        err_msg="moving_four_cell_channel: cell centres are not at the end-of-run mesh offset",
    )

    assert static_four_cell_channel["moving"] is False
    np.testing.assert_allclose(
        np.asarray(static_four_cell_channel["cell_centres"])[:, 0],
        _CENTRES_X0,
        rtol=0,
        atol=_ATOL,
        err_msg="staticFourCellChannel: the cell centres moved on a case with no dynamicMeshDict",
    )


# --- the flux the solver carries (fvc::makeRelative) -----------------------


def test_the_flux_is_relative_to_the_mesh_motion(
    moving_four_cell_channel: dict, static_four_cell_channel: dict
) -> None:
    # Unit faces: the absolute flux is the flow velocity and the mesh flux is the
    # mesh velocity, so what pEqn.H hands on is their difference. A run that moved
    # the mesh but skipped makeRelative would read 1.0 here — which is exactly the
    # static twin's value.
    np.testing.assert_allclose(
        np.asarray(moving_four_cell_channel["phi"]),
        _FLOW_VELOCITY_X - _MESH_VELOCITY_X,
        rtol=0,
        atol=_ATOL,
        err_msg="moving_four_cell_channel: phi is not the flux relative to the mesh motion",
    )
    np.testing.assert_allclose(
        np.asarray(static_four_cell_channel["phi"]),
        _FLOW_VELOCITY_X,
        rtol=0,
        atol=_ATOL,
        err_msg="staticFourCellChannel: the mesh-motion terms perturbed a static case",
    )
