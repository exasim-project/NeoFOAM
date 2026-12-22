# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoN kEpsilon closure builds on a case whose ``fvSchemes`` has no ``wallDist``.

OpenFOAM's kEpsilon needs no ``wallDist { method … }`` entry — its wall functions
read ``nearWallDist``, which is pure patch geometry — so the tutorials do not ship
one. The NeoN closure used to construct a ``Foam::wallDist`` instead, which reads
that entry and killed a stock case with an uncatchable ``FOAM FATAL IO ERROR``
during initialisation; it now goes through pybFoam's ``nearWallDist``.

The case (:func:`_parity_case.walled_case`, which drops the shared base's ``wallDist``
block) is a unit cube of 4 x 4 x 4 uniform cells whose two z patches are walls, so
every wall face's owner-cell centre sits exactly half a cell — 0.5/4 = 0.125 m — from
its wall, and non-wall patches hold 0 (OpenFOAM's ``nearWallDist`` zeroes them). Those
are the expected values below.

A missing ``wallDist`` entry aborts the process rather than raising, so the regression
shows up as a failed :func:`~_helpers.run`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _helpers import run

from neofoam.tooling.casebuild import block_mesh
from turbulence._correct import build_neon
from turbulence._parity_case import walled_case

#: Half the 0.25 m cell height — the owner-cell centre distance to its wall patch.
NEAR_WALL_DISTANCE = 0.125

#: The distance is mesh geometry, exact up to the round-off of the cell-centre arithmetic.
DISTANCE_RTOL = 1e-12

#: Wall patches of the walled case (the two z faces); the four others are generic.
WALL_PATCHES = ("zMin", "zMax")

#: The boundary faces of the 4 x 4 x 4 cells: 16 on each of the six patches.
BOUNDARY_FACES = 6 * 16


@dataclass(frozen=True)
class NearWallDistance:
    """The near-wall distance of each boundary face, and the name of the face's patch."""

    y: np.ndarray
    patch: np.ndarray


def near_wall_distance() -> NearWallDistance:
    """The distance the NeoN closure's epsilon and nutk wall functions read."""
    neon = build_neon()
    # Through the closure's Context: the handle exposes fields, not models.
    y = neon.closure._ctx.models["kEpsilon_nearWallDist"].boundary_data_value()
    # Boundary values are stored flat, in patch order. The boundary mesh is indexed, not
    # iterated: pybFoam's fvBoundaryMesh.__iter__ aborts the process.
    boundary = neon.runtime.mesh.boundary()
    patches = [boundary[i] for i in range(len(boundary))]
    return NearWallDistance(
        y=np.asarray(y.copy_to_host()).copy(),
        patch=np.repeat([str(p.name()) for p in patches], [p.size() for p in patches]),
    )


def test_kepsilon_near_wall_dist_without_fvschemes_walldist_entry(tmp_path: Path) -> None:
    """kEpsilon initialises without an ``fvSchemes`` ``wallDist`` block, with sane ``y``."""
    case = (walled_case() | block_mesh()).build_at(tmp_path / "case")
    # Guard the case: the point of it is the absent scheme block.
    assert "wallDist\n{" not in (case.path / "system" / "fvSchemes").read_text()

    distance = run(case, near_wall_distance)

    assert len(distance.y) == BOUNDARY_FACES
    on_wall = np.isin(distance.patch, WALL_PATCHES)
    assert on_wall.sum() == 32
    assert distance.y[on_wall] == pytest.approx(
        np.full(32, NEAR_WALL_DISTANCE), rel=DISTANCE_RTOL, abs=0
    )
    assert not distance.y[~on_wall].any()  # a patch that is no wall holds 0
