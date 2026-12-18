# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The neon backend: interFoam's MULES alpha equation on NeoN fields."""

from __future__ import annotations

from typing import Any

import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.mules import (
    AlphaFields,
    VolumetricFlux,
    read_alpha_ddt_off_centring,
    read_mules_alpha_controls,
    sub_cycled_alpha_eqn,
)
from neofoam.algorithms.mules.neon import NeoNMulesOps
from neofoam.neon_runtime import ensure_neon_initialized


class _NeoNBackend:
    """alpha and the fixed flux as NeoN fields on one executor."""

    def __init__(self, runtime: pyf.Time, alpha_name: str, executor: str) -> None:
        ensure_neon_initialized(["advect"])
        self._runtime = runtime
        self._controls = read_mules_alpha_controls(alpha_name)
        self._neon_runtime = nfb.create_adapter_run_time(runtime, executor)
        self._alpha: Any = nfb.read_scalar_volume_field(self._neon_runtime, alpha_name)
        self._phi: Any = nfb.create_phi(self._neon_runtime, "U")
        # advectorVoF's phi0: the start-time flux that scale_flux modulates.
        self._phi0: Any = self._phi * 1.0
        self._ops = NeoNMulesOps(
            runtime, self._neon_runtime, self._alpha, self._phi, self._controls
        )
        self._fields = AlphaFields(self._alpha, self._phi * 0.0, self._phi * 0.0)

    def alpha(self) -> np.ndarray:
        return np.asarray(self._alpha.internal_vector().copy_to_host()).copy()

    def cell_volumes(self) -> np.ndarray:
        return np.asarray(self._neon_runtime.mesh.V()).copy()

    def courant_numbers(self) -> tuple[float, float]:
        co_num, alpha_co_num = nfb.courant_numbers(
            self._alpha, self._phi, self._runtime.deltaTValue()
        )
        return co_num, alpha_co_num

    def write(self) -> None:
        nfb.write_scalar_field(self._alpha, self._neon_runtime)

    def scale_flux(self, factor: float) -> None:
        self._phi.assign(self._phi0 * factor)

    def advance(self) -> None:
        oc_coeff = read_alpha_ddt_off_centring(
            self._neon_runtime.mesh, self._controls.nAlphaSubCycles
        )
        flux = VolumetricFlux(self._phi, self._ops.crank_nicolson_flux(self._phi, oc_coeff))
        sub_cycled_alpha_eqn(self._ops, self._fields, flux, self._controls)
