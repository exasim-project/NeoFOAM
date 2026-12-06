# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Drive one backend's MULES ops through fixed time-step sequences; save phiCN and alpha1.oldTime().

The ops are built as production builds them: the openfoam ones on the case's
two-phase mixture, the neon ones from the case's MULES controls.

Usage: ``python _old_time_worker.py <case-dir> <openfoam|neon> <out.npz>``
"""

import os
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
import pybFoam.multiphase as multiphase

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.mules import (
    OpenFOAMMulesOps,
    crank_nicolson_flux,
    read_mules_alpha_controls,
)
from neofoam.algorithms.mules.neon import NeoNMulesControls, NeoNMulesOps
from neofoam.solver.neon_runtime import ensure_neon_initialized

# ocCoeff of the sequences: cnCoeff = 1/(1 + 0.5) = 2/3.
OC_COEFF = 0.5


class _OpenFOAMProbe:
    """phi, alpha1 and OpenFOAMMulesOps on pybFoam fields: OpenFOAM's own storeOldTimes."""

    def __init__(self, runtime: pyf.Time) -> None:
        self._mesh = pyf.fvMesh(runtime)
        self._U = pyf.volVectorField.read_field(self._mesh, "U")
        self._phi = pyf.createPhi(self._U)
        self._phi0 = pyf.surfaceScalarField(pyf.Word("phi0"), self._phi * 1.0)
        self._mixture = multiphase.immiscibleIncompressibleTwoPhaseMixture(self._U, self._phi)
        self._alpha = self._mixture.alpha1()
        self._alpha0 = pyf.volScalarField(pyf.Word("alpha0"), self._alpha * 1.0)
        self.ops = OpenFOAMMulesOps(self._alpha, self._mixture)

    def set_flux(self, factor: float) -> None:
        self._phi.assign(self._phi0 * factor)

    def set_alpha(self, factor: float) -> None:
        self._alpha.assign(self._alpha0 * factor)

    def crank_nicolson_flux(self) -> np.ndarray:
        return np.asarray(crank_nicolson_flux(self._phi, OC_COEFF).internalField()).copy()

    def old_alpha(self) -> np.ndarray:
        return np.asarray(self._alpha.oldTime().internalField()).copy()

    def phi0(self) -> np.ndarray:
        return np.asarray(self._phi0.internalField()).copy()

    def alpha0(self) -> np.ndarray:
        return np.asarray(self._alpha0.internalField()).copy()


class _NeoNProbe:
    """phi, alpha1 and NeoNMulesOps on NeoN fields of the Serial executor."""

    def __init__(self, runtime: pyf.Time) -> None:
        ensure_neon_initialized(["oldTimeWorker"])
        self._neon_runtime = nfb.create_adapter_run_time(runtime, "Serial")
        self._alpha: Any = nfb.read_scalar_volume_field(self._neon_runtime, "alpha.water")
        self._alpha0: Any = self._alpha * 1.0
        self._phi: Any = nfb.create_phi(self._neon_runtime, "U")
        self._phi0: Any = self._phi * 1.0
        controls = read_mules_alpha_controls("alpha.water")
        self.ops = NeoNMulesOps(
            runtime,
            self._neon_runtime,
            self._alpha,
            self._phi,
            NeoNMulesControls(controls.cAlpha, controls.nLimiterIter),
        )

    def set_flux(self, factor: float) -> None:
        self._phi.assign(self._phi0 * factor)

    def set_alpha(self, factor: float) -> None:
        self._alpha.assign(self._alpha0 * factor)

    def crank_nicolson_flux(self) -> np.ndarray:
        return _host(self.ops.crank_nicolson_flux(OC_COEFF))

    def old_alpha(self) -> np.ndarray:
        return _host(nn.old_time(self._alpha))

    def phi0(self) -> np.ndarray:
        return _host(self._phi0)

    def alpha0(self) -> np.ndarray:
        return _host(self._alpha0)


def _host(field: Any) -> np.ndarray:
    return np.asarray(field.internal_vector().copy_to_host()).copy()


def _crank_nicolson_sequence(runtime: pyf.Time, probe: Any) -> list[np.ndarray]:
    """phiCN after: a first write, a second write in the same step, a write before the next step."""
    runtime.increment()
    probe.set_flux(3.0)
    fluxes = [probe.crank_nicolson_flux()]
    probe.set_flux(6.0)
    fluxes.append(probe.crank_nicolson_flux())
    probe.set_flux(9.0)
    runtime.increment()
    fluxes.append(probe.crank_nicolson_flux())
    return fluxes


def _old_time_sequence(runtime: pyf.Time, probe: Any) -> list[np.ndarray]:
    """alpha1.oldTime() in each (sub-)step of two passes per step, unsub-cycled then sub-cycled."""
    olds = []
    runtime.increment()
    for factor in (0.5, 0.25):
        for _ in probe.ops.sub_steps(1):
            olds.append(probe.old_alpha())
            probe.set_alpha(factor)
    runtime.increment()
    for factors in ((0.2, 0.1), (0.05, 0.04)):
        for _, factor in zip(probe.ops.sub_steps(2), factors):
            olds.append(probe.old_alpha())
            probe.set_alpha(factor)
        olds.append(probe.old_alpha())
    return olds


def _main(case: Path, backend: str, out: Path) -> None:
    os.chdir(case)
    arg_list = pyf.argList(["oldTimeWorker", "-noFunctionObjects"])
    runtime = pyf.Time(arg_list)
    probe = _OpenFOAMProbe(runtime) if backend == "openfoam" else _NeoNProbe(runtime)
    fluxes = _crank_nicolson_sequence(runtime, probe)
    olds = _old_time_sequence(runtime, probe)
    np.savez(
        out,
        phi0=probe.phi0(),
        phi_cn=np.array(fluxes),
        alpha0=probe.alpha0(),
        old_alpha=np.array(olds),
    )


if __name__ == "__main__":
    _main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
