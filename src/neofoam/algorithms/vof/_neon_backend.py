# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The neon backend: interFoam's MULES alpha equation on NeoN fields."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.mules import (
    AlphaFluxes,
    PhaseFractions,
    VolumetricFlux,
    read_alpha_ddt_off_centring,
    read_mules_alpha_controls,
    sub_cycled_alpha_eqn,
)
from neofoam.algorithms.mules.neon import NeoNMulesOps, read_neon_mules_controls
from neofoam.solver.neon_runtime import ensure_neon_initialized


class _NeoNBackend:
    """alpha and the fixed flux as NeoN fields on one executor."""

    def __init__(self, runtime: pyf.Time, alpha_name: str, executor: str) -> None:
        ensure_neon_initialized(["advect"])
        self._runtime = runtime
        alpha_controls = read_mules_alpha_controls(alpha_name)
        self._controls = alpha_controls.loop_controls()
        controls = read_neon_mules_controls(alpha_name, alpha_controls)
        self._neon_runtime = nfb.create_adapter_run_time(runtime, executor)
        self._alpha: Any = nfb.read_scalar_volume_field(self._neon_runtime, alpha_name)
        # The kernels derive alpha2 = 1 - alpha itself, so no alpha2 field is kept.
        self._phases = PhaseFractions(self._alpha)
        self._neon_phi: Any = nfb.create_phi(self._neon_runtime, "U")
        self._ops = NeoNMulesOps(runtime, self._neon_runtime, self._alpha, self._neon_phi, controls)
        # advectorVoF's phi0: the start-time flux that scale_flux modulates.
        self._neon_phi0: Any = self._neon_phi * 1.0
        # createAlphaFluxes.H's persistent phase fluxes, overwritten every corrector.
        self._fluxes = AlphaFluxes(self._neon_phi * 0.0, self._neon_phi * 0.0)

    def alpha(self) -> np.ndarray:
        return np.asarray(self._alpha.internal_vector().copy_to_host()).copy()

    def cell_volumes(self) -> np.ndarray:
        return np.asarray(self._neon_runtime.mesh.V()).copy()

    def courant_numbers(self, delta_t: float) -> tuple[float, float]:
        """Flow and interface Courant numbers, computed on the executor."""
        co_num, alpha_co_num = nfb.courant_numbers(self._alpha, self._neon_phi, delta_t)
        return co_num, alpha_co_num

    def write(self) -> None:
        nfb.write_scalar_field(self._alpha, self._neon_runtime)

    def scale_flux(self, factor: float) -> None:
        """``phi = phi0*factor`` on the executor (no host copy)."""
        self._neon_phi.assign(self._neon_phi0 * factor)

    def advance(self) -> None:
        """``alphaEqnSubCycle.H`` minus rho/rhoPhi, at the runtime's current deltaT."""
        oc_coeff = read_alpha_ddt_off_centring(
            self._neon_runtime.mesh, self._controls.n_alpha_sub_cycles
        )
        flux = VolumetricFlux(self._neon_phi, self._ops.crank_nicolson_flux(oc_coeff))
        passes = sub_cycled_alpha_eqn(self._ops, self._phases, flux, self._controls, self._fluxes)
        with closing(passes):
            for _ in passes:
                pass
