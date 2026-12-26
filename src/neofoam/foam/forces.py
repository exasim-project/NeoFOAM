# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The force a flow exerts on a wall, per face, from pybFoam fields."""

from typing import Any, Union

import numpy as np
import pybFoam as pyf
from pybFoam import fvc

__all__ = ["wall_traction"]


def wall_traction(
    U: Any, p: Any, rho: float, patch: str, nu_eff: Union[float, np.ndarray]
) -> np.ndarray:
    """The force per area the flow exerts on each face of ``patch``, ``(n, 3)``.

    ``rho (p n - nu_eff devTwoSymm(grad U) . n)``, with the kinematic pressure ``p``,
    the effective viscosity ``nu_eff`` at the faces (a number or one per face: the
    turbulence model's ``nuEff`` of the patch) and ``n`` the unit normal out of the
    fluid. As OpenFOAM's ``forces`` function object (``rho p Sf + Sf & devRhoReff``
    per area); ``grad U`` is ``fvc::grad(U)`` at the patch, whose normal component
    is the patch's snGrad.

    Example::

        traction = wall_traction(U, p, 1.0, "flap", nu_eff=nu_wall + nut_wall)
    """
    mesh = U.mesh()
    if mesh.boundaryMesh().findPatchID(pyf.Word(patch)) < 0:
        raise KeyError(f"wall_traction: the mesh has no patch {patch!r}")
    grad_U = np.asarray(fvc.grad(U)()[patch], dtype=float).reshape(-1, 3, 3)
    Sf = np.asarray(mesh.Sf()[patch], dtype=float)
    magSf = np.asarray(mesh.magSf()[patch], dtype=float)
    p_wall = np.asarray(p[patch], dtype=float)
    nu = np.broadcast_to(np.asarray(nu_eff, dtype=float), magSf.shape)
    # OpenFOAM's devTwoSymm, A + A^T - 2/3 tr(A) I
    trace = np.trace(grad_U, axis1=1, axis2=2)
    dev_two_symm = (
        grad_U + grad_U.transpose(0, 2, 1) - (2.0 / 3.0) * trace[:, None, None] * np.eye(3)
    )
    # Sf & devRhoReff, devRhoReff = -rho nuEff devTwoSymm(grad U); symmetric, so Sf & T = T & Sf
    viscous = -nu[:, None] * np.einsum("ni,nij->nj", Sf, dev_two_symm)
    traction: np.ndarray = rho * (p_wall[:, None] * Sf + viscous) / magSf[:, None]
    return traction
