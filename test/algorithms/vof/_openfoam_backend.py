# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The openfoam backend: interFoam's alpha equation on pybFoam fields, without the mixture."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

import numpy as np
import pybFoam as pyf
from pybFoam import Word, dimensionedScalar, fvc, surfaceScalarField, volScalarField

from neofoam.algorithms.mules import (
    AlphaFields,
    OpenFOAMMulesOps,
    VolumetricFlux,
    read_alpha_ddt_off_centring,
    read_mules_alpha_controls,
    sub_cycled_alpha_eqn,
)

VelocityFunction = Callable[[np.ndarray, float], np.ndarray]
"""A prescribed velocity ``U(x, t)``: cell centres ``(n, 3)`` and time to ``(n, 3)``."""

_DIM_INVERSE_LENGTH = pyf.dimensionSet(0, -1, 0, 0, 0, 0, 0)


class _InterfaceStandIn:
    """``cAlpha``/``nHatf``/``correct`` of interfaceProperties, for a run without a mixture."""

    def __init__(self, alpha1: volScalarField, c_alpha: float) -> None:
        mesh = alpha1.mesh()
        self._alpha1 = alpha1
        self._c_alpha = c_alpha
        # interfaceProperties' deltaN: 1e-8/cbrt(average(V)).
        mean_volume = float(pyf.sum(mesh.V())) / mesh.nCells()
        self._delta_n = dimensionedScalar(
            Word("deltaN"), _DIM_INVERSE_LENGTH, 1e-8 / np.cbrt(mean_volume)
        )

    def cAlpha(self) -> float:
        return self._c_alpha

    def nHatf(self) -> surfaceScalarField:
        """``interfaceProperties::calculateK``'s nHatf for the current alpha (no contact angle)."""
        mesh = self._alpha1.mesh()
        grad_alpha_f = pyf.surfaceVectorField(
            Word("gradAlphaf"), fvc.interpolate(fvc.grad(self._alpha1, key="nHat"))
        )
        denominator = surfaceScalarField(
            Word("magGradAlphaf"), pyf.mag(grad_alpha_f) + self._delta_n
        )
        n_hat_fv = pyf.surfaceVectorField(Word("nHatfv"), grad_alpha_f / denominator)
        return surfaceScalarField(Word("nHatf"), n_hat_fv & mesh.Sf())

    def correct(self) -> None:
        """Nothing to refresh: nHatf is computed from the current alpha on every call."""


class _OpenFOAMBackend:
    """alpha, the fixed flux and the MULES fluxes as pybFoam fields."""

    def __init__(
        self, runtime: pyf.Time, alpha_name: str, velocity: Optional[VelocityFunction]
    ) -> None:
        self._runtime = runtime
        self._mesh = pyf.fvMesh(runtime)
        self._velocity = velocity
        self._U = pyf.volVectorField.read_field(self._mesh, "U")
        if velocity is not None:
            self._set_velocity(velocity, runtime.value())
        self.phi = pyf.createPhi(self._U)
        # advectorVoF's phi0: the start-time flux that scale_flux modulates.
        self._phi0 = surfaceScalarField(Word("phi0"), self.phi * 1.0)
        self._alpha1 = volScalarField.read_field(self._mesh, alpha_name)
        self._mesh.setFluxRequired(Word(alpha_name))
        self._controls = read_mules_alpha_controls(alpha_name)
        interface = _InterfaceStandIn(self._alpha1, self._controls.cAlpha)
        self._ops = OpenFOAMMulesOps(self._alpha1, interface)
        self._fields = AlphaFields(
            self._alpha1,
            surfaceScalarField(Word("alphaPhiUn"), 0.0 * self.phi),
            surfaceScalarField(Word("alphaPhi10"), self.phi * fvc.interpolate(self._alpha1)),
            alpha2=volScalarField(Word("alpha2"), -self._alpha1 + 1.0),
        )

    def alpha(self) -> np.ndarray:
        return np.asarray(self._alpha1.internalField()).copy()

    def cell_volumes(self) -> np.ndarray:
        return np.asarray(self._mesh.V()).copy()

    def courant_numbers(self) -> tuple[float, float]:
        """advectorVoF's: its interface band excludes the bounds, interFoam's includes them."""
        alpha = self.alpha()
        sum_phi = volScalarField(Word("sumPhi"), fvc.surfaceSum(pyf.mag(self.phi)))
        courant = np.asarray(sum_phi.internalField()) / self.cell_volumes()
        interface = (alpha > 0.01) & (alpha < 0.99)
        alpha_co_num = 0.5 * np.max(interface * courant) * self._runtime.deltaTValue()
        return pyf.computeCFLNumber(self.phi)[0], float(alpha_co_num)

    def scale_flux(self, factor: float) -> None:
        self.phi.assign(self._phi0 * factor)

    def advance(self) -> None:
        if self._velocity is not None:
            mid_step = self._runtime.value() - 0.5 * self._runtime.deltaTValue()
            self._set_velocity(self._velocity, mid_step)
            self.phi.assign(fvc.flux(self._U))
            # Already the mid-step flux: phiCN must not blend it with the previous step's.
            self.phi.oldTime().assign(self.phi)
        oc_coeff = read_alpha_ddt_off_centring(self._mesh, self._controls.nAlphaSubCycles)
        flux = VolumetricFlux(self.phi, self._ops.crank_nicolson_flux(self.phi, oc_coeff))
        sub_cycled_alpha_eqn(self._ops, self._fields, flux, self._controls)

    def _set_velocity(self, velocity: VelocityFunction, time: float) -> None:
        cell_centres = np.asarray(self._mesh.C().internalField()).copy()
        np.asarray(self._U.internalField())[:] = velocity(cell_centres, time)
        self._U.correctBoundaryConditions()
