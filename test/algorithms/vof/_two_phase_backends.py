# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``pyb`` / ``nb`` two-phase mixture and buoyancy operators of the parity tests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from ._parity_backends import _Field, _neon_worker, _of_worker, _Worker

_NEON_SCRIPT = Path(__file__).parent / "_neon_two_phase_worker.py"


def _read_transport_properties(case_dir: Path) -> np.ndarray:
    """``[rho1, nu1, rho2, nu2, sigma]`` as a Serial neon worker on ``case_dir`` reads them."""
    worker = _Worker(_NEON_SCRIPT, case_dir, "neon_properties", argv=["Serial"])
    try:
        return worker.evaluate("twoPhase.properties", ())
    finally:
        worker.close()


def _transport_properties(field: _Field) -> np.ndarray:
    """``[rho1, nu1, rho2, nu2, sigma]`` of ``read_two_phase_transport_properties``."""
    return _neon_worker(field).evaluate("twoPhase.properties", ())


def _phases(field: _Field) -> np.ndarray:
    """``[phase1, phase2]`` of ``read_two_phase_transport_properties``."""
    return _neon_worker(field).evaluate("twoPhase.phases", ())


def _neon_refusal(field: _Field, func: str, arg: str) -> None:
    """Run a neon op that must raise; the worker's error arrives as a RuntimeError."""
    _neon_worker(field).command(func, (arg,))


class _TwoPhaseOps:
    """interFoam's two-phase mixture and buoyancy terms on either backend's worker."""

    def __init__(self, worker: Callable[[_Field], _Worker]) -> None:
        self._worker = worker

    def _face_op(self, func: str, field: _Field, into: bool) -> np.ndarray:
        # into: neon writes through out= into a stale buffer; pybFoam ignores it
        return self._worker(field).evaluate(func, (field.name,), data=np.array([into]))

    def density(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.density", (alpha.name,))

    def viscosity(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.viscosity", (alpha.name,))

    def rho_phi(self, alpha: _Field) -> np.ndarray:
        """``interpolate(rho)*phi``, createFields.H's initial mass flux."""
        return self._worker(alpha).evaluate("twoPhase.rhoPhi", (alpha.name,))

    def interpolate(self, rau: _Field, into: bool = False) -> np.ndarray:
        return self._face_op("twoPhase.interpolate", rau, into)

    def multiply(self, t: _Field, rau: _Field) -> np.ndarray:
        return self._worker(t).evaluate("twoPhase.multiply", (t.name, rau.name))

    def gh(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.gh", ())

    def ghf(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.ghf", ())

    def static_pressure(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.staticPressure", (alpha.name,))

    def gravity_face_force(self, alpha: _Field, into: bool = False) -> np.ndarray:
        return self._face_op("buoyancy.gravityFaceForce", alpha, into)

    def interface_normal(self, alpha: _Field, into: bool = False) -> np.ndarray:
        """interfaceProperties' ``nHatf`` of the current ``alpha.water``."""
        return self._face_op("interface.nHatf", alpha, into)

    def curvature(self, alpha: _Field) -> np.ndarray:
        """calculateK's ``K = -fvc::div(nHatf)``, cell then boundary values (neon: via out=)."""
        return self._worker(alpha).evaluate("interface.curvature", (alpha.name,))

    def surface_tension_force(self, alpha: _Field, into: bool = False) -> np.ndarray:
        """``interpolate(sigma*K)*snGrad(alpha.water)``, the CSF face force."""
        return self._face_op("interface.surfaceTensionForce", alpha, into)

    def buoyancy_flux(self, alpha: _Field, into: bool = False) -> np.ndarray:
        """``phig = gravity_face_force*interpolate(rAU)*magSf``."""
        return self._face_op("buoyancy.flux", alpha, into)

    def constrain_pressure(self, alpha: _Field) -> np.ndarray:
        """p_rgh's boundary values after constraining it with ``phiHbyA = phi + phig``."""
        return self._worker(alpha).evaluate("buoyancy.constrainPressure", (alpha.name,))

    def momentum_flux(self, alpha: _Field, into: bool = False) -> np.ndarray:
        """``(gravity_face_force - snGrad(p_rgh))*magSf`` after ``constrain_pressure``."""
        return self._face_op("buoyancy.momentumFlux", alpha, into)

    def reconstruct(self, phi: _Field) -> np.ndarray:
        return self._worker(phi).evaluate("buoyancy.reconstruct", (phi.name,))

    def momentum_flux_of(self, alpha: _Field, name: str) -> np.ndarray:
        """``(gravity_face_force - snGrad(<name>))*magSf`` of a field on uncorrected snGrad."""
        return self._worker(alpha).evaluate("buoyancy.momentumFluxOf", (name,))

    def buoyancy_flux_with_surface_tension(self, alpha: _Field) -> np.ndarray:
        """``phig`` of ``surface_tension_force + gravity_face_force``."""
        return self._worker(alpha).evaluate("buoyancy.fluxSurfaceTension", (alpha.name,))

    def sn_grad_alpha(self, alpha: _Field) -> np.ndarray:
        """``snGrad(alpha.water)`` (pybFoam only: sizes the surface tension tolerance)."""
        return self._worker(alpha).evaluate("interface.snGradAlpha", (alpha.name,))

    def flux_scale(self, alpha: _Field) -> np.ndarray:
        """``interpolate(rAU)*magSf`` (pybFoam only: sizes the ``phig`` tolerance)."""
        return self._worker(alpha).evaluate("buoyancy.fluxScale", ())

    def buoyant_velocity(self, alpha: _Field) -> np.ndarray:
        """``U + rAU*reconstruct((phig - phi)/rAUf)``: HbyA = U, phi as the pressure flux."""
        return self._worker(alpha).evaluate("buoyancy.velocity", (alpha.name,))

    def correct_with_flux(self, field: _Field) -> np.ndarray:
        """The non-empty patches' values, in NeoN's face order, corrected with the case's phi."""
        return self._worker(field).evaluate("bc.correctWithFlux", (field.name,))


pyb = _TwoPhaseOps(_of_worker)
nb = _TwoPhaseOps(_neon_worker)
