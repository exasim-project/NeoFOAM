# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The face force of interFoam's pEqn.H: gravity and Brackbill's surface tension."""

import neon._neon as nn

import neofoam.neofoam_bindings as nfb

__all__ = ["SurfaceForces"]

_LINEAR = nn.TokenList(["linear"])


class SurfaceForces:
    """``interpolate(sigma*K)*snGrad(alpha1) - ghf*snGrad(rho)``, N/m^3 on every face.

    ``K = -div(nHatf)`` is ``interfaceProperties::calculateK`` without the contact-angle
    correction. Build one per run: it owns its buffers, and ``face_force`` is overwritten by
    every :meth:`update`. ``sigma 0`` skips the surface tension kernels.

    Example::

        forces = SurfaceForces(0.07, phi, runtime)
        forces.update(alpha1, rho, ghf)
        forces.face_force
    """

    def __init__(self, sigma: float, phi: nn.ScalarSurfaceField, runtime: nfb.RunTime) -> None:
        self.face_force = phi * 0.0
        self._sigma = sigma
        self._runtime = runtime
        if sigma != 0:
            self._sigma_k = nfb.create_uniform_volume_field(runtime, "sigmaK", 0.0)
            self._n_hat_f = phi * 0.0
            self._tension = phi * 0.0

    def update(
        self, alpha1: nn.ScalarVolumeField, rho: nn.ScalarVolumeField, ghf: nn.ScalarSurfaceField
    ) -> None:
        """Overwrite ``face_force`` with the force of the current ``alpha1`` and ``rho``."""
        nfb.sn_grad_into(self._runtime, rho, out=self.face_force)
        self.face_force *= ghf
        self.face_force *= -1.0
        if self._sigma == 0:
            return
        nfb.interface_nhatf(alpha1, out=self._n_hat_f)
        nfb.interface_curvature(self._n_hat_f, out=self._sigma_k)
        self._sigma_k *= self._sigma
        nfb.sn_grad_into(self._runtime, alpha1, out=self._tension)
        self._tension *= nn.exp.interpolate(self._sigma_k, _LINEAR)
        self.face_force += self._tension
