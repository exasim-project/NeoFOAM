# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The CorrectPhi divergence-free flux projection, composed from primitives.

A faithful port of the incompressible ``CorrectPhi<RAUfType, DivUType>``
(OpenFOAM ``src/finiteVolume/cfdTools/general/CorrectPhi/CorrectPhi.C``) with
its two non-transferable parameters replaced by their only inputs:

* ``pimple`` -> the non-orthogonal corrector count. The template only counts
  0..nNonOrthCorr (``solutionControlI.H``); a negative count runs no solve at
  all, which the ``frozenFlow`` tutorials (``nNonOrthogonalCorrectors -1``)
  rely on.
* ``divU`` -> dropped. Every interFoam/interIsoFoam call site passes
  ``geometricZeroField()``, for which ``fvc::div(phi) - divU`` is the operand
  itself.
"""

from __future__ import annotations

from typing import Any

import pybFoam as pyf
from pybFoam import (
    dimensionedScalar,
    fvc,
    fvm,
    fvScalarMatrix,
    surfaceScalarField,
    volScalarField,
    volVectorField,
)

from neofoam.fields.mixed import update_boundaries
from neofoam.fields.pressure_equation import adjust_phi, fixed_patches, set_foam_patch
from neofoam.framework.context import Context
from neofoam.neofoam_bindings import patch_values

__all__ = ["correct_phi"]


def correct_phi(
    context: Context,
    U: volVectorField,
    phi: surfaceScalarField,
    p: volScalarField,
    rAUf: dimensionedScalar | surfaceScalarField,
    n_non_orthogonal_correctors: int,
) -> None:
    """Project ``phi`` divergence-free by solving for a pressure correction."""
    mesh = U.mesh()

    _correct_boundary_flux(context, U, phi)

    # pcorr fixes its value exactly where p does; zero-gradient everywhere else.
    pcorr_types = ["fixedValue" if fixed else "zeroGradient" for fixed in fixed_patches(context, p)]
    pcorr = volScalarField.uniform(
        "pcorr",
        mesh,
        pyf.dimensionedScalar(pyf.Word("pcorr"), p.dimensions(), 0.0),
        pcorr_types,
    )

    if pcorr.needReference():
        # adjustPhi balances the fluxes the boundary prescribes, which on a
        # moving mesh are the relative ones.
        fvc.makeRelative(phi, U)
        adjust_phi(context, phi, U, pcorr)
        fvc.makeAbsolute(phi, U)

    mesh.setFluxRequired(pyf.Word("pcorr"))

    for non_orth in range(n_non_orthogonal_correctors + 1):
        final_non_orth = non_orth == n_non_orthogonal_correctors
        pcorr_eqn = fvScalarMatrix(fvm.laplacian(rAUf, pcorr) - fvc.div(phi))
        pcorr_eqn.setReference(0, 0.0, False)
        pcorr_eqn.solve(pcorr.select(final_non_orth))
        if final_non_orth:
            phi.assign(phi - pcorr_eqn.flux())


def _correct_boundary_flux(context: Context, U: volVectorField, phi: surfaceScalarField) -> None:
    """``correctUphiBCs``, which would take the flux from ``U`` on every Python patch."""
    if not U.mesh().changing():
        return
    update_boundaries(context, "U")
    free = [i for i, fixed in enumerate(fixed_patches(context, U)) if not fixed]
    kept: dict[int, Any] = {i: patch_values(phi, i) for i in free}
    pyf.correctUphiBCs(U, phi)
    for i, values in kept.items():
        set_foam_patch(phi, i, values)
