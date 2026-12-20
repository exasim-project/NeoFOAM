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

Each backend runs in its own process: the NeoN runtime's ``MeshAdapter`` takes the same
``region0`` registry slot as a pybFoam ``fvMesh``. :func:`openfoam_mrf` and
:func:`neon_mrf` are the same operations in the same order, so a reader can see that the
comparison is like-for-like.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import FPE_TRAP_OFF, run
from pybFoam import fvc, surfaceScalarField, volVectorField

from neofoam import neofoam_bindings as nfb
from neofoam.solver.neon_runtime import ensure_neon_initialized, requested_executor
from neofoam.tooling.casebuild import block_mesh

from ._mrf_rotor_box import MRF_ROTOR_BOX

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

#: Omega x U on a rotor cell: omega = (0 0 5) about z, U = (1 2 3) — the one
#: quantity with a closed form, pinned so a sign or component swap that both
#: backends could never disagree on still fails.
ROTOR_ACCELERATION = (-10.0, 5.0, 0.0)


@dataclass(frozen=True)
class MRF:
    """Every quantity the frame operations compute, as host arrays."""

    acceleration: np.ndarray
    zero_filter: np.ndarray
    zero_filter_boundary: np.ndarray
    relative_flux: np.ndarray
    relative_flux_boundary: np.ndarray
    #: The Python-composed form of makeRelative that the NeoN MRF model contributes:
    #: keep * (phi - frameFlux), compared against native's own makeRelative.
    composed_relative_flux: np.ndarray
    composed_relative_flux_boundary: np.ndarray
    boundary_velocity: np.ndarray


def openfoam_mrf() -> MRF:
    """The reference: ``Foam::IOMRFZoneList`` on the OpenFOAM mesh."""
    # Foam::Time keeps a raw reference to the argList; letting it be collected
    # corrupts every later dictionary read (see create_fields.py).
    args = pyf.argList(["mrf"])
    runtime = pyf.Time(args)
    mesh = pyf.fvMesh(runtime)
    U = volVectorField.read_field(mesh, "U")
    mrf = pyf.IOMRFZoneList(mesh)

    def boundary(field: Any) -> np.ndarray:
        # Patch order, the order the NeoN boundary ranges are laid out in.
        return np.concatenate([np.asarray(field[patch]) for patch in PATCHES])

    ddt = mrf.DDt(U)  # a tmp: hold it while its internal field is copied
    acceleration = np.asarray(ddt.ref().internalField()).copy()
    filtered = surfaceScalarField(pyf.Word("filtered"), mrf.zeroFilter(fvc.flux(U)))
    phi = surfaceScalarField(pyf.Word("phi"), fvc.flux(U))
    mrf.makeRelative(phi)
    mrf.correctBoundaryVelocity(U)

    return MRF(
        acceleration=acceleration,
        zero_filter=np.asarray(filtered.internalField()).copy(),
        zero_filter_boundary=boundary(filtered),
        relative_flux=np.asarray(phi.internalField()).copy(),
        relative_flux_boundary=boundary(phi),
        # The reference for the Python-composed flux is the same makeRelative.
        composed_relative_flux=np.asarray(phi.internalField()).copy(),
        composed_relative_flux_boundary=boundary(phi),
        boundary_velocity=boundary(U),
    )


def neon_mrf() -> MRF:
    """The subject: ``nfb.MRFNeoN`` on the NeoN mesh."""
    ensure_neon_initialized(["mrf"])
    # As above: the argList must outlive the Time, or the fvSchemes conversion
    # inside create_adapter_run_time reads freed memory.
    args = pyf.argList(["mrf"])
    runtime = pyf.Time(args)
    rt = nfb.create_adapter_run_time(runtime, requested_executor())
    rt.fv_schemes_dict = nfb.map_fv_schemes(rt.fv_schemes_dict)

    U = nfb.read_vector_volume_field(rt, "U")
    mrf = nfb.MRFNeoN(rt)

    def host(vector: Any) -> np.ndarray:
        # Copied: ``copy_to_host`` hands back a temporary NeoN Vector.
        return np.asarray(vector.copy_to_host()).copy()

    acceleration = host(mrf.acceleration(U).internal_vector())
    phi = nfb.create_phi(rt, "U")
    filtered = mrf.zero_filter(phi)
    # The field-arithmetic equivalent of make_relative, on the same flux the kernel
    # below consumes: the contribution calls the kernel, and pinning both against
    # OpenFOAM is what proves composing it by hand would agree.
    composed = (phi - mrf.frame_flux) * mrf.relative_keep
    mrf.make_relative(phi)
    mrf.correct_boundary_velocity(U)

    return MRF(
        acceleration=acceleration,
        zero_filter=host(filtered.internal_vector()),
        zero_filter_boundary=host(filtered.boundary_data_value()),
        relative_flux=host(phi.internal_vector()),
        relative_flux_boundary=host(phi.boundary_data_value()),
        composed_relative_flux=host(composed.internal_vector()),
        composed_relative_flux_boundary=host(composed.boundary_data_value()),
        boundary_velocity=host(nfb.vector_boundary_values(U)),
    )


@pytest.mark.parametrize("quantity", [field.name for field in fields(MRF)])
def test_neon_mrf_matches_openfoam(quantity: str, tmp_path: Path) -> None:
    case = (MRF_ROTOR_BOX | block_mesh()).build_at(tmp_path / "case")

    neon = run(case, neon_mrf, env=FPE_TRAP_OFF)
    openfoam = run(case, openfoam_mrf, env=FPE_TRAP_OFF)

    np.testing.assert_allclose(
        getattr(neon, quantity), getattr(openfoam, quantity), rtol=RTOL, atol=ATOL
    )


def test_frame_acceleration_is_the_rotor_zone_coriolis_term(tmp_path: Path) -> None:
    """Half the cells rotate and carry ``Omega x U``; the other half carry nothing.

    Guards the comparison above against the degenerate agreement in which both
    backends produce zero everywhere — what a zone lookup that silently found no
    cells would look like — and pins the term's sign and component mixing, which
    a shared convention error would hide.
    """
    case = (MRF_ROTOR_BOX | block_mesh()).build_at(tmp_path / "case")

    acceleration = run(case, neon_mrf, env=FPE_TRAP_OFF).acceleration

    rotating = np.any(acceleration != 0.0, axis=1)
    assert np.count_nonzero(rotating) == len(acceleration) // 2
    rotor = acceleration[rotating]
    assert rotor == pytest.approx(np.tile(ROTOR_ACCELERATION, (len(rotor), 1)), rel=RTOL, abs=0)
