# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The interface Courant number on pybFoam fields."""

import numpy as np
import pybFoam as pyf
from pybFoam import fvc, surfaceScalarField, volScalarField

# The interface band of the alpha Courant number, interfaceProperties::nearInterface().
_INTERFACE_LOW = 0.01
_INTERFACE_HIGH = 0.99


def compute_alpha_courant_number(
    phi: surfaceScalarField, alpha1: volScalarField, strict: bool = False
) -> tuple[float, float]:
    """Interface (alpha) Courant number, composed from generic pybFoam primitives.

    A pure-Python transcription of OpenFOAM's ``alphaCourantNo.H``: like the flow
    CFL number but the per-cell face-flux sum is masked to near-interface *cells*
    (``interfaceProperties::nearInterface()``) before the reduction.
    ``strict`` excludes the bounds 0.01 and 0.99 of the band, as advectorVoF does;
    interFoam includes them. For NeoN fields use ``nfb.courant_numbers``.

    Returns ``(alphaCoNum, meanAlphaCo)``.

    Example::

        alpha_co_num, _ = compute_alpha_courant_number(phi, alpha1)
    """
    mesh = phi.mesh()
    if mesh.nInternalFaces() == 0:
        return 0.0, 0.0

    dt = mesh.time().deltaTValue()
    alpha = np.asarray(alpha1.internalField())
    if strict:
        near_interface = (alpha > _INTERFACE_LOW) & (alpha < _INTERFACE_HIGH)
    else:
        near_interface = (alpha >= _INTERFACE_LOW) & (alpha <= _INTERFACE_HIGH)
    sum_phi = volScalarField(pyf.Word("sumPhi"), fvc.surfaceSum(pyf.mag(phi)))
    sum_phi_alpha = pyf.scalarField(np.where(near_interface, sum_phi.internalField(), 0.0))

    volumes = mesh.V()
    alpha_co = 0.5 * pyf.gMax(sum_phi_alpha / volumes) * dt
    mean_alpha_co = 0.5 * (pyf.sum(sum_phi_alpha) / pyf.sum(volumes)) * dt
    return alpha_co, mean_alpha_co
