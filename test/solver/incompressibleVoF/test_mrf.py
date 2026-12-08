# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MRF (rotating reference frame) zones in the VoF momentum equation.

``interFoam``'s ``UEqn.H`` carries ``+ MRF.DDt(rho, U)`` — the *mass-weighted*
frame acceleration, which is where the VoF hook differs from the single-phase
one (``test/solver/incompressibleFluid/test_mrf.py``, which also pins detection
and the wall-velocity correction). This module pins the weighting: drop the
``rho`` factor and the term is wrong by three orders of magnitude on the water
cells of the case below.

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

from pathlib import Path

import numpy as np
import pytest
from _helpers import run_worker

from neofoam.tooling.casebuild import block_mesh, empty, patch, write

from .conftest import VOF_FOUR_CELL_CHANNEL

_HERE = Path(__file__).parent
_WORKER = _HERE / "_mrf_worker.py"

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


@pytest.fixture(scope="module")
def vof_four_cell_channel_rotor(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Mesh the ``rotor`` case and assemble its momentum equation both ways."""
    case = (
        (VOF_FOUR_CELL_CHANNEL | _ROTOR | block_mesh())
        .build_at(tmp_path_factory.mktemp("vofFourCellChannelRotor") / "case")
        .path
    )
    return run_worker(_WORKER, case, str(case))


def test_the_momentum_source_gains_the_mass_weighted_frame_acceleration(
    vof_four_cell_channel_rotor: dict,
) -> None:
    assert vof_four_cell_channel_rotor["zones"] == 1
    volumes = np.asarray(vof_four_cell_channel_rotor["cell_volumes"])[:, None]
    rho = (_ALPHA * _RHO_WATER + (1.0 - _ALPHA) * _RHO_AIR)[:, None]

    # Against the assembly on the *same* corrected boundary state, so the shift
    # is the frame acceleration and nothing else.
    shift = np.asarray(vof_four_cell_channel_rotor["source_with_mrf"]) - np.asarray(
        vof_four_cell_channel_rotor["source_without_mrf_corrected_walls"]
    )
    np.testing.assert_allclose(
        shift,
        -volumes * rho * np.cross(_OMEGA, _U),
        rtol=0,
        atol=_ATOL,
        err_msg="rotor: the momentum source does not carry -V*rho*(Omega x U)",
    )
