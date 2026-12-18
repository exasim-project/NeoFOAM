# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Drive one backend's MULES ops through fixed time-step sequences; save phiCN and alpha1.oldTime().

The ops are built as production builds them: the openfoam ones on the case's
two-phase mixture, the neon ones from the case's MULES controls.

Arguments, through ``_helpers.run_worker`` in the meshed case: ``<openfoam|neon>``.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
import pybFoam.multiphase as multiphase
from _worker import emit

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.mules import OpenFOAMMulesOps, read_mules_alpha_controls
from neofoam.algorithms.mules.neon import NeoNMulesOps
from neofoam.neon_runtime import ensure_neon_initialized

# ocCoeff of the sequences: cnCoeff = 1/(1 + 0.5) = 2/3.
OC_COEFF = 0.5


@dataclass
class _Probe:
    """A backend's ops and fields, with the copies its sequences scale."""

    ops: Any
    phi: Any
    phi0: Any
    alpha: Any
    alpha0: Any
    old_alpha: Callable[[], Any]
    values: Callable[[Any], np.ndarray]
    # What the fields refer to (mesh, velocity, mixture or runtime): it must outlive them.
    owners: tuple[Any, ...]

    def set_flux(self, factor: float) -> None:
        self.phi.assign(self.phi0 * factor)

    def set_alpha(self, factor: float) -> None:
        self.alpha.assign(self.alpha0 * factor)

    def phi_cn(self) -> np.ndarray:
        return self.values(self.ops.crank_nicolson_flux(self.phi, OC_COEFF))


def _openfoam_probe(runtime: pyf.Time) -> _Probe:
    """OpenFOAM's own storeOldTimes."""
    mesh = pyf.fvMesh(runtime)
    U = pyf.volVectorField.read_field(mesh, "U")
    phi = pyf.createPhi(U)
    mixture = multiphase.immiscibleIncompressibleTwoPhaseMixture(U, phi)
    alpha = mixture.alpha1()
    return _Probe(
        ops=OpenFOAMMulesOps(alpha, mixture),
        phi=phi,
        phi0=pyf.surfaceScalarField(pyf.Word("phi0"), phi * 1.0),
        alpha=alpha,
        alpha0=pyf.volScalarField(pyf.Word("alpha0"), alpha * 1.0),
        old_alpha=alpha.oldTime,
        values=lambda field: np.asarray(field.internalField()).copy(),
        owners=(mesh, U, mixture),
    )


def _neon_probe(runtime: pyf.Time) -> _Probe:
    """NeoN fields on the Serial executor."""
    ensure_neon_initialized(["oldTimeWorker"])
    neon_runtime = nfb.create_adapter_run_time(runtime, "Serial")
    alpha: Any = nfb.read_scalar_volume_field(neon_runtime, "alpha.water")
    phi: Any = nfb.create_phi(neon_runtime, "U")
    controls = read_mules_alpha_controls("alpha.water")
    return _Probe(
        ops=NeoNMulesOps(runtime, neon_runtime, alpha, phi, controls),
        phi=phi,
        phi0=phi * 1.0,
        alpha=alpha,
        alpha0=alpha * 1.0,
        old_alpha=lambda: nn.old_time(alpha),
        values=lambda field: np.asarray(field.internal_vector().copy_to_host()).copy(),
        owners=(neon_runtime,),
    )


def _crank_nicolson_sequence(runtime: pyf.Time, probe: _Probe) -> list[np.ndarray]:
    """phiCN after: a first write, a second write in the same step, a write before the next step."""
    runtime.increment()
    probe.set_flux(3.0)
    fluxes = [probe.phi_cn()]
    probe.set_flux(6.0)
    fluxes.append(probe.phi_cn())
    probe.set_flux(9.0)
    runtime.increment()
    fluxes.append(probe.phi_cn())
    return fluxes


def _old_time_sequence(runtime: pyf.Time, probe: _Probe) -> list[np.ndarray]:
    """alpha1.oldTime() in each (sub-)step of two passes per step, unsub-cycled then sub-cycled."""
    olds = []
    runtime.increment()
    for factor in (0.5, 0.25):
        for _ in probe.ops.sub_steps(1):
            olds.append(probe.values(probe.old_alpha()))
            probe.set_alpha(factor)
    runtime.increment()
    for factors in ((0.2, 0.1), (0.05, 0.04)):
        for _, factor in zip(probe.ops.sub_steps(2), factors):
            olds.append(probe.values(probe.old_alpha()))
            probe.set_alpha(factor)
        olds.append(probe.values(probe.old_alpha()))
    return olds


def _main(backend: str) -> None:
    arg_list = pyf.argList(["oldTimeWorker", "-noFunctionObjects"])
    runtime = pyf.Time(arg_list)
    probe = _openfoam_probe(runtime) if backend == "openfoam" else _neon_probe(runtime)
    fluxes = _crank_nicolson_sequence(runtime, probe)
    olds = _old_time_sequence(runtime, probe)
    emit(
        {
            "phi0": probe.values(probe.phi0).tolist(),
            "phi_cn": np.array(fluxes).tolist(),
            "alpha0": probe.values(probe.alpha0).tolist(),
            "old_alpha": np.array(olds).tolist(),
        }
    )


if __name__ == "__main__":
    _main(sys.argv[1])
