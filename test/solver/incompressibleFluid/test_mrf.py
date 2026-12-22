# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MRF (rotating reference frame) zones: detection, wall velocity, Coriolis term.

``simpleFoam``/``pimpleFoam``'s ``UEqn.H`` opens with
``MRF.correctBoundaryVelocity(U)`` and carries ``+ MRF.DDt(U)`` in the momentum
sum. Both are hooked into each algorithm's ``momentum`` operation behind an
optional injected ``mrf_zones``, which the solver only puts on the Context when
the case has ``constant/MRFProperties`` —
so this module pins that the model activates on that file and nothing else, the
rotating patch faces pick up the frame wall velocity, the term the model hands to the
momentum equation is the frame acceleration of each cell's own velocity, *inside the
rotating cell zone only*, and the assembled momentum source contains it.

**Cases.** The ``cases/four_cell_channel`` base — four unit cells in a row along x, the first
two in a ``modelZone`` cellZone, with ``0/U`` a uniform ``(1 0 0)`` (see
``four_cell_channel_cases.py``) — under the ``mrf`` variant, whose
``constant/MRFProperties`` spins that zone at ``omega 2`` about ``(0 0 1)``
through the origin; and the same variant on top of ``transient``, i.e. driven by
PIMPLE instead of SIMPLE, because the two algorithms carry their own copy of the
hook. Every expectation below is then hand-derivable from
``MRFZone::addCoriolis`` / ``MRFZone::correctBoundaryVelocity``:

* wall velocity on a zone face:  ``Omega x Cf`` = ``(-2*Cf_y, 2*Cf_x, 0)``
* frame acceleration in a zone cell: ``Omega x U`` = ``(0, 2, 0)``
* an ``fvMatrix`` takes an explicit vector field into its source as
  ``source -= V*field``, and the cells are unit volume, so the momentum source
  must shift by exactly ``(0, -2, 0)`` — and by nothing at all outside the zone.

``momentumPredictor no`` keeps the operation to assembly, so every matrix
:func:`assemble` returns is built on the same ``U``; the wall velocities below are the
ones the ``momentum`` call itself left behind, and the Coriolis shift is taken
between two assemblies that share that corrected boundary state. Tolerances are
``atol`` only: the quantities are exact in binary, and the comparison is a
difference of two O(1)-magnitude sources, so a few ulp is the whole error budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _helpers import call, run
from pybFoam import fvVectorMatrix

from neofoam.framework.model import BoundExtension
from neofoam.solver.incompressibleFluid.incompressibleFluid import incompressibleFluid
from neofoam.solver.incompressibleFluid.models.mrf import mrf
from neofoam.solver.incompressibleFluid.models.pressure_velocity.extension import (
    momentum_extension,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.pimpleAlgorithm import (
    momentum as pimple_momentum,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.simpleAlgorithm import (
    momentum as simple_momentum,
)
from neofoam.tooling.casebuild import block_mesh, field

from .four_cell_channel_cases import four_cell_channel

#: ``constant/MRFProperties``: ``axis (0 0 1)``, ``omega 2``.
_OMEGA = np.array([0.0, 0.0, 2.0])

#: ``system/blockMeshDict``: the ``modelZone`` block spans ``0 <= x <= 2``.
_ROTOR_X_MAX = 2.0

#: A few ulp on an O(1) source; see the module docstring.
_ATOL = 1e-14


#: The two algorithms that own a momentum hook: SIMPLE on the steady base and PIMPLE on
#: ``transient``. The frame terms do not depend on the time derivative, so both give the
#: same numbers.
_ALGORITHMS = pytest.mark.parametrize(
    "variants",
    [("mrf",), ("transient", "mrf")],
    ids=["steady_simple", "transient_pimple"],
)


@dataclass(frozen=True)
class Momentum:
    """The momentum matrix's source and the wall velocity its assembly left behind."""

    source: np.ndarray
    walls_U: np.ndarray
    cell_centres: np.ndarray
    cell_volumes: np.ndarray
    walls_face_centres: np.ndarray


def assemble(*, mrf: bool, corrected_walls: bool = False) -> Momentum:
    """Assemble the case's production ``momentum`` with its MRF zones or without them.

    An assembly with the zones corrects the rotating wall faces. *corrected_walls* does
    one first, so the sources with and without the zones differ by the frame
    acceleration alone.
    """
    ctx = incompressibleFluid.instantiate(argv=["incompressibleFluid"]).initialize()
    U = ctx.fields["U"]

    def source(extension: BoundExtension) -> np.ndarray:
        # The case's own choice: the SIMPLE or PIMPLE dict of its fvSolution.
        momentum = simple_momentum if "simple_control" in ctx.models else pimple_momentum
        updates = call(momentum, ctx, ext=extension)
        return np.asarray(updates["UEqn"].source()).copy()

    with_zones = momentum_extension.resolve(ctx)
    # Resolved against no Context: what a case without MRFProperties gets.
    without_zones = momentum_extension.resolve(None)
    if corrected_walls:
        source(with_zones)
    return Momentum(
        source=source(with_zones if mrf else without_zones),
        walls_U=np.asarray(U["walls"]).copy(),
        cell_centres=np.asarray(ctx.mesh.C().internalField()).copy(),
        cell_volumes=np.asarray(ctx.mesh.V()).copy(),
        walls_face_centres=np.asarray(ctx.mesh.Cf()["walls"]).copy(),
    )


@dataclass(frozen=True)
class Terms:
    """The source of the terms the models add to the momentum equation, per cell."""

    source: np.ndarray
    cell_centres: np.ndarray
    cell_volumes: np.ndarray


def momentum_terms() -> Terms:
    """The ``ext.terms(U)`` the case's models hand to the momentum equation."""
    ctx = incompressibleFluid.instantiate(argv=["incompressibleFluid"]).initialize()
    terms = fvVectorMatrix(momentum_extension.resolve(ctx).terms(ctx.fields["U"]))
    return Terms(
        source=np.asarray(terms.source()).copy(),
        cell_centres=np.asarray(ctx.mesh.C().internalField()).copy(),
        cell_volumes=np.asarray(ctx.mesh.V()).copy(),
    )


# --- detection -------------------------------------------------------------


@pytest.mark.parametrize(
    ("variants", "active"),
    # The bare base is the same case with only the dictionary missing: nothing
    # else about a case may switch MRF on, because an active model is what
    # changes the assembly.
    [(("mrf",), True), ((), False)],
    ids=["with_MRFProperties", "without_MRFProperties"],
)
def test_only_constant_mrf_properties_activates_the_model(
    variants: tuple[str, ...], active: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(four_cell_channel(*variants).build_at(tmp_path / "case").path)

    assert mrf.run_detect() is active


# --- MRF.correctBoundaryVelocity(U) ---------------------------------------


@_ALGORITHMS
def test_only_the_rotating_wall_faces_get_the_frame_velocity(
    variants: tuple[str, ...], tmp_path: Path
) -> None:
    case = (four_cell_channel(*variants) | block_mesh()).build_at(tmp_path / "case")

    rotating = run(case, assemble, mrf=True)
    plain = run(case, assemble, mrf=False)

    centres = rotating.walls_face_centres
    in_zone = centres[:, 0] < _ROTOR_X_MAX
    frame_velocity = np.cross(_OMEGA, centres[in_zone])
    assert rotating.walls_U[in_zone] == pytest.approx(frame_velocity, rel=0, abs=_ATOL)
    # Outside the zone the faces keep the no-slip value they came in with.
    assert rotating.walls_U[~in_zone] == pytest.approx(plain.walls_U[~in_zone], rel=0, abs=_ATOL)


# --- MRF.DDt(U) --------------------------------------------------------------


def test_the_zone_returns_the_coriolis_term_of_each_cells_velocity(tmp_path: Path) -> None:
    U = np.array([[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    channel = four_cell_channel("mrf") | field("U", internal=U) | block_mesh()
    case = channel.build_at(tmp_path / "case")

    terms = run(case, momentum_terms)

    in_zone = terms.cell_centres[:, 0] < _ROTOR_X_MAX
    coriolis = -terms.cell_volumes[:, None] * np.cross(_OMEGA, U)
    expected = np.where(in_zone[:, None], coriolis, 0.0)
    assert terms.source == pytest.approx(expected, rel=0, abs=_ATOL)


@_ALGORITHMS
def test_the_momentum_source_gains_the_coriolis_term_in_the_zone_only(
    variants: tuple[str, ...], tmp_path: Path
) -> None:
    case = (four_cell_channel(*variants) | block_mesh()).build_at(tmp_path / "case")

    rotating = run(case, assemble, mrf=True, corrected_walls=True)
    plain = run(case, assemble, mrf=False, corrected_walls=True)

    in_zone = rotating.cell_centres[:, 0] < _ROTOR_X_MAX
    shift = rotating.source - plain.source
    # U is the uniform (1 0 0) of 0/U in every cell, so Omega x U is one vector.
    coriolis = -rotating.cell_volumes[in_zone, None] * np.cross(_OMEGA, [1.0, 0.0, 0.0])
    assert shift[in_zone] == pytest.approx(coriolis, rel=0, abs=_ATOL)
    # Outside the zone ``addCoriolis`` writes nothing, which is the same guarantee that
    # keeps a case with no ``MRFProperties`` assembling the matrix it always did.
    assert shift[~in_zone] == pytest.approx(np.zeros((2, 3)), rel=0, abs=_ATOL)
