# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The face forces of interFoam's momentum and pressure equations: gravity and surface tension."""

from dataclasses import dataclass
from typing import Any, Protocol

from neofoam import neofoam_bindings as nfb

from ..interface import gradAlphaInterface


def _surface_like(phi: Any, name: str) -> Any:
    """A face field on ``phi``'s mesh, to be overwritten."""
    face_field = phi * 0.0
    face_field.name = name
    return face_field


@dataclass(frozen=True)
class ForceState:
    """What the face forces of one time step read: alpha, rho, the face head and the interface.

    Build one per step after the alpha advection; a force only reads it, so it is frozen.
    Tests of a single force can pass it directly instead of running ``surfaceForces``.

    Example::

        state = ForceState(alpha1, rho, ghf, interface)
    """

    alpha1: Any
    rho: Any
    ghf: Any
    interface: gradAlphaInterface


class FaceForce(Protocol):
    """A face-normal force contribution; ``uses_interface`` asks for ``interface.update``.

    Implement it to add a force to the sum in :class:`surfaceForces`; ``evaluate`` returns
    the force in N/m^3 on internal and boundary faces, in a buffer the force owns, and must
    leave ``state`` unchanged.

    Example::

        force: FaceForce = gravityForce(phi)
        face_force = force.evaluate(state, runtime)
    """

    uses_interface: bool

    def evaluate(self, state: ForceState, runtime: Any) -> Any:
        """The contribution as a face field, valid until the next call."""
        ...


class gravityForce:
    """The buoyancy force ``-ghf*snGrad(rho)``.

    Always part of the sum; :class:`brackbillForce` is the surface tension contribution.
    Owns one face buffer, so an instance serves one ``surfaceForces``.

    Example::

        gravityForce(phi).evaluate(state, runtime)
    """

    uses_interface = False

    def __init__(self, phi: Any) -> None:
        self._force = _surface_like(phi, "gravityFaceForce")

    def evaluate(self, state: ForceState, runtime: Any) -> Any:
        """-ghf*snGrad(rho)."""
        nfb.gravity_face_force(runtime, state.ghf, state.rho, out=self._force)
        return self._force


class brackbillForce:
    """Brackbill's continuum surface force ``interpolate(sigma*K)*snGrad(alpha1)``.

    interfaceProperties::surfaceTensionForce with a constant ``sigma`` and ``K`` the
    interface's curvature; interFoam's only choice. Owns its buffers, and needs
    ``interface.update`` before ``evaluate``.

    Example::

        brackbillForce(0.07, phi, runtime).evaluate(state, runtime)
    """

    uses_interface = True

    def __init__(self, sigma: float, phi: Any, runtime: Any) -> None:
        self._sigma = nfb.create_uniform_volume_field(runtime, "sigma", sigma)
        # The kernel checks interpolate(<name>), so the name is interfaceProperties::sigmaK()'s.
        self._sigma_k = nfb.create_uniform_volume_field(
            runtime, "(sigma*interfaceProperties:K)", 0.0
        )
        self._force = _surface_like(phi, "surfaceTensionForce")

    def evaluate(self, state: ForceState, runtime: Any) -> Any:
        """interpolate(sigma*K)*snGrad(alpha1)."""
        nfb.multiply(self._sigma, state.interface.curvature, out=self._sigma_k)
        nfb.surface_tension_face_force(runtime, self._sigma_k, state.alpha1, out=self._force)
        return self._force


class surfaceForces:
    """The sum of the face forces of a run, recomputed once per time step.

    ``face_force`` holds the sum after :meth:`update`; it feeds ``phig`` and the
    fixedFluxPressure constraint of every pressure corrector. ``uses_interface`` says
    whether any contribution reads the interface, so the caller can skip its update.
    Use :func:`create_surface_forces` to build it from a case. Not thread-safe: ``update``
    overwrites ``face_force``.

    Example::

        forces = surfaceForces([gravityForce(phi)], phi)
        forces.update(ForceState(alpha1, rho, ghf, interface), runtime)
        forces.face_force
    """

    def __init__(self, forces: list[FaceForce], phi: Any) -> None:
        self.forces = forces
        self.face_force = _surface_like(phi, "faceForce")
        self.uses_interface = any(force.uses_interface for force in forces)

    def update(self, state: ForceState, runtime: Any) -> None:
        """face_force = the sum of every contribution, in list order."""
        first, *rest = self.forces
        self.face_force.assign(first.evaluate(state, runtime))
        for force in rest:
            contribution = force.evaluate(state, runtime)
            nfb.linear_combination(1.0, self.face_force, 1.0, contribution, self.face_force)


def create_surface_forces(sigma: float, phi: Any, runtime: Any) -> surfaceForces:
    """Gravity, plus Brackbill's surface tension when ``sigma`` is not zero.

    interFoam requires ``sigma`` in transportProperties; ``sigma 0`` leaves the face force
    gravity alone, the same sum without the zero term. Use it once per run; build
    :class:`surfaceForces` directly for a hand-picked list of forces.

    Example::

        forces = create_surface_forces(0.07, phi, runtime)
    """
    forces: list[FaceForce] = [gravityForce(phi)]
    if sigma != 0.0:
        forces.append(brackbillForce(sigma, phi, runtime))
    return surfaceForces(forces, phi)
