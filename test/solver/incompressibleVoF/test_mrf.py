# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MRF (rotating reference frame) zones in the VoF momentum equation.

``interFoam``'s ``UEqn.H`` carries ``+ MRF.DDt(rho, U)`` — the *mass-weighted*
frame acceleration, which is where the VoF hook differs from the single-phase
one (``test/solver/incompressibleFluid/test_mrf.py``, which also pins detection
and the wall-velocity correction). This module pins the weighting, in the term the
model returns and in the assembled momentum source: drop the ``rho`` factor and the term
is wrong by three orders of magnitude on the water cells of the case below.

**Case.** The package conftest's ``VOF_FOUR_CELL_CHANNEL`` (four cells across a unit cube, ``0/U`` a
uniform ``(2 0 0)``, ``0/alpha.water`` stepping ``0, 0.25, 0.75, 1``) with the
``rotor`` variant, which names the block so blockMesh puts every cell in a
cellZone and adds a ``constant/MRFProperties`` spinning that zone at ``omega 2``
about ``(0 0 1)``.

Hand-derived expectation, per cell: ``Omega x U = (0, 4, 0)``, the mixture
density is ``alpha*1000 + (1-alpha)*1`` (``constant/transportProperties``), the
cells have volume ``0.25``, and an ``fvMatrix`` takes an explicit vector field
into its source as ``source -= V*field`` — so the source must shift by
``(0, -rho, 0)``.

Tolerance is ``atol`` only: the shift is a difference of two O(1e3) sources, so
a few ulp (~1e-13) is the error floor, while the failure this guards against is
a factor of ~1000.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _helpers import call, run
from pybFoam import fvVectorMatrix

from neofoam.framework.model import BoundExtension
from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.pressure_velocity.extension import momentum_extension
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pimpleAlgorithm import momentum
from neofoam.tooling.casebuild import block_mesh, empty, field, patch, write

from .conftest import VOF_FOUR_CELL_CHANNEL

#: ``constant/MRFProperties``: ``axis (0 0 1)``, ``omega 2``.
_OMEGA = np.array([0.0, 0.0, 2.0])

#: ``0/U`` internal field.
_U = np.array([2.0, 0.0, 0.0])

#: ``0/alpha.water`` internal field, and the two phase densities from
#: ``constant/transportProperties``.
_ALPHA = np.array([0.0, 0.25, 0.75, 1.0])
_RHO_WATER = 1000.0
_RHO_AIR = 1.0

#: The block named ``rotor``, so blockMesh puts every cell in a cellZone of that
#: name, and that zone spinning about ``(0 0 1)``.
_ROTOR = (
    empty()
    | patch(
        "system/blockMeshDict",
        blocks="( hex (0 1 2 3 4 5 6 7) rotor (4 1 1) simpleGrading (1 1 1) )",
    )
    | write(
        "constant/MRFProperties",
        {
            "MRF1": {
                "cellZone": "rotor",
                "active": True,
                "nonRotatingPatches": "()",
                "origin": "(0 0 0)",
                "axis": "(0 0 1)",
                "omega": 2,
            }
        },
    )
)

#: Far above the ulp floor of an O(1e3) source, far below a missing rho factor.
_ATOL = 1e-9


@dataclass(frozen=True)
class Momentum:
    """The momentum matrix's source, the cell volumes and the number of MRF zones."""

    source: np.ndarray
    volumes: np.ndarray
    zones: int


def assemble(*, mrf: bool) -> Momentum:
    """Assemble the production ``momentum`` with the case's MRF zones or without them.

    Both assemble on wall velocities the zones have corrected, so their sources differ by
    the frame acceleration alone. ``momentumPredictor no``: no call solves.
    """
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    ctx = runner.run()

    def source(extension: BoundExtension) -> np.ndarray:
        updates = call(momentum, ctx, ext=extension)
        return np.asarray(updates["UEqn"].source()).copy()

    result = source(momentum_extension.resolve(ctx))  # corrects the wall velocities
    if not mrf:
        # Resolved against no Context: what a case without MRFProperties gets.
        result = source(momentum_extension.resolve(None))
    return Momentum(result, np.asarray(ctx.mesh.V()).copy(), len(ctx.models["mrf_zones"]))


@dataclass(frozen=True)
class Terms:
    """The source of the terms the models add to the momentum equation, per cell."""

    source: np.ndarray
    volumes: np.ndarray


def momentum_terms() -> Terms:
    """The ``ext.terms(rho, U)`` the case's models hand to the momentum equation."""
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    ctx = runner.run()
    terms = fvVectorMatrix(
        momentum_extension.resolve(ctx).terms(ctx.fields["rho"], ctx.fields["U"])
    )
    return Terms(np.asarray(terms.source()).copy(), np.asarray(ctx.mesh.V()).copy())


def test_the_zone_returns_the_mass_weighted_coriolis_term_of_each_cells_velocity(
    tmp_path: Path,
) -> None:
    U = np.array([[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    channel = VOF_FOUR_CELL_CHANNEL | _ROTOR | field("U", internal=U) | block_mesh()
    case = channel.build_at(tmp_path / "case")

    terms = run(case, momentum_terms)

    rho = _ALPHA * _RHO_WATER + (1.0 - _ALPHA) * _RHO_AIR
    expected = -(terms.volumes * rho)[:, None] * np.cross(_OMEGA, U)
    assert terms.source == pytest.approx(expected, rel=0, abs=_ATOL)


def test_the_momentum_source_gains_the_mass_weighted_frame_acceleration(tmp_path: Path) -> None:
    case = (VOF_FOUR_CELL_CHANNEL | _ROTOR | block_mesh()).build_at(tmp_path / "case")

    rotating = run(case, assemble, mrf=True)
    plain = run(case, assemble, mrf=False)

    assert rotating.zones == 1
    rho = _ALPHA * _RHO_WATER + (1.0 - _ALPHA) * _RHO_AIR
    frame_acceleration = -(rotating.volumes * rho)[:, None] * np.cross(_OMEGA, _U)
    assert rotating.source - plain.source == pytest.approx(frame_acceleration, rel=0, abs=_ATOL)
