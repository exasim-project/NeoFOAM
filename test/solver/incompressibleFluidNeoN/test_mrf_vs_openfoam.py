# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``nfb.MRFNeoN`` against ``Foam::IOMRFZoneList``, operation by operation.

The NeoN rotating-frame handle does not re-implement ``MRFZone``: it probes the
OpenFOAM zone list once and carries the results as constant NeoN fields
(``src/bindings/mrf.cpp``). This is the check that the probing is faithful — the
end-to-end case cannot serve as one, because a wrong Coriolis sign or a
misassigned zone face still produces a plausible-looking flow.

``cases/mrf_rotor_box`` is a two-block box whose first block is the ``rotor`` cellZone,
with ``yMin`` under ``nonRotatingPatches``, so every face class ``MRFZone``
distinguishes is exercised: zone-internal faces, *included* patch faces (which
makeRelative assigns to zero and correctBoundaryVelocity overwrites) and
*excluded* patch faces (which are only shifted by the frame flux).

Both backends act on the velocity read from ``0/U`` and on its flux. That field
is uniform, so ``flux(U)`` is ``U & Sf`` exactly on both sides (linear
interpolation of a uniform field is that field) and the two fluxes entering the
comparison are the same input rather than two approximations of one.

``mrf_worker.py`` explains why each backend needs its own process.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import FPE_TRAP_OFF, run_worker

from neofoam.tooling.casebuild import block_mesh, from_template

_HERE = Path(__file__).parent
_CASE = _HERE / "cases" / "mrf_rotor_box"
_WORKER = _HERE / "mrf_worker.py"

#: The mesh's patches in polyMesh order — the order both backends flatten their
#: boundary values in. Written out rather than queried so the comparison cannot
#: agree by asking one backend how to read the other.
PATCHES = ("xMin", "xMax", "yMin", "yMax", "zMin", "zMax")

#: Only round-off agreement is expected: the two backends reduce the same arithmetic in
#: their own order (Foam ``Field`` loops vs NeoN kernels over the transferred
#: values). Every quantity here is a difference or product of O(1) values, so a
#: faithful transfer agrees to a few ULP.
RTOL = 1e-12
ATOL = 1e-14

QUANTITIES = (
    "acceleration",
    "zero_filter",
    "zero_filter_boundary",
    "relative_flux",
    "relative_flux_boundary",
    # The Python-composed form of makeRelative that the NeoN MRF model contributes:
    # keep * (phi - frameFlux), compared against native's own makeRelative.
    "composed_relative_flux",
    "composed_relative_flux_boundary",
    "boundary_velocity",
)

#: Omega x U on a rotor cell: omega = (0 0 5) about z, U = (1 2 3) — the one
#: quantity with a closed form, pinned so a sign or component swap that both
#: backends could never disagree on still fails.
ROTOR_ACCELERATION = (-10.0, 5.0, 0.0)


def _run(case: Path, backend: str) -> dict[str, np.ndarray]:
    result = run_worker(_WORKER, case, str(case), backend, *PATCHES, env=FPE_TRAP_OFF)
    return {name: np.asarray(values) for name, values in result.items()}


@pytest.fixture(scope="module")
def mrf(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, np.ndarray]]:
    """``{backend: {quantity: array}}`` for one meshed copy of ``cases/mrf_rotor_box``."""
    case = (from_template(_CASE) | block_mesh()).build_at(
        tmp_path_factory.mktemp("mrf_rotor_box") / "case"
    )

    return {backend: _run(case.path, backend) for backend in ("openfoam", "neon")}


@pytest.mark.parametrize("quantity", QUANTITIES)
def test_neon_mrf_matches_openfoam(quantity: str, mrf: dict[str, Any]) -> None:
    np.testing.assert_allclose(
        mrf["neon"][quantity],
        mrf["openfoam"][quantity],
        rtol=RTOL,
        atol=ATOL,
        err_msg=f"mrf_rotor_box: MRF {quantity}",
    )


def test_frame_acceleration_is_the_rotor_zone_coriolis_term(mrf: dict[str, Any]) -> None:
    """Half the cells rotate and carry ``Omega x U``; the other half carry nothing.

    Guards the comparison above against the degenerate agreement in which both
    backends produce zero everywhere — what a zone lookup that silently found no
    cells would look like — and pins the term's sign and component mixing, which
    a shared convention error would hide.
    """
    acceleration = mrf["neon"]["acceleration"]
    rotating = np.any(acceleration != 0.0, axis=1)

    assert np.count_nonzero(rotating) == len(acceleration) // 2
    rotor = acceleration[rotating]
    np.testing.assert_allclose(
        rotor,
        np.broadcast_to(ROTOR_ACCELERATION, rotor.shape),
        rtol=RTOL,
        err_msg="mrf_rotor_box: rotor Coriolis",
    )
