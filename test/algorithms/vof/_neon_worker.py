# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoFOAM side of the VoF parity tests: the same ops as ``_openfoam_worker``.

Started with the executor as its argument. An op reads its fields from disk, so no op sees
what another one changed. ``into=True`` runs an op through the ``out=`` form of its
bindings, writing into buffers of stale values.
"""

from __future__ import annotations

import gc
import sys
from functools import partial
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from _worker import serve

from neofoam import neofoam_bindings as nfb


def _with_boundary(field: Any) -> np.ndarray:
    parts = (field.internal_vector(), field.boundary_data_value())
    return np.concatenate([np.asarray(part.copy_to_host()) for part in parts])


def _internal(field: Any) -> np.ndarray:
    return np.asarray(field.internal_vector().copy_to_host())


def _alpha(rt: Any, name: str, phi: Any) -> Any:
    alpha = nfb.read_scalar_volume_field(rt, name)
    alpha.correct_boundary_conditions(phi)
    return alpha


def _compute(into: bool, phi: Any, binding: Any, *args: Any) -> Any:
    """``binding(*args)`` as a new face field, or with *into* in a stale buffer like *phi*."""
    if not into:
        return binding(*args)
    out = phi * 7.0
    binding(*args, out=out)
    return out


def _alpha_phi_un(alpha: Any, phi: Any, c_alpha: float, into: bool = False) -> Any:
    compute = partial(_compute, into, phi)
    flux = compute(nfb.vanleer_flux, alpha, phi)
    phic = compute(nfb.interface_compression_velocity, phi, c_alpha)
    nfb.add_interface_compression_flux(alpha, phic, compute(nfb.interface_nhatf, alpha), flux)
    return flux


def phase_flux(rt: Any, field: str, velocity: str, c_alpha: float, into: bool) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    return _with_boundary(_alpha_phi_un(_alpha(rt, field, phi), phi, c_alpha, into))


def compression_velocity(rt: Any, velocity: str, c_alpha: float, into: bool) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    return _with_boundary(_compute(into, phi, nfb.interface_compression_velocity, phi, c_alpha))


def compression_flux(rt: Any, field: str, velocity: str) -> np.ndarray:
    """The compression flux with ``phir = phi``: ``phic = phi`` and a unit ``nhatf``."""
    phi = nfb.create_phi(rt, velocity)
    flux = nfb.create_uniform_surface_field(rt, "compressionFlux", 0.0)
    unit_normal = nfb.create_uniform_surface_field(rt, "unitNormal", 1.0)
    nfb.add_interface_compression_flux(_alpha(rt, field, phi), phi, unit_normal, flux)
    return _with_boundary(flux)


def nhatf(rt: Any, field: str, velocity: str) -> np.ndarray:
    return _with_boundary(nfb.interface_nhatf(_alpha(rt, field, nfb.create_phi(rt, velocity))))


def corrected_walls(rt: Any, field: str, velocity: str) -> np.ndarray:
    alpha = _alpha(rt, field, nfb.create_phi(rt, velocity))
    return np.asarray(alpha.boundary_data_value().copy_to_host())


def courant_numbers(rt: Any, field: str, velocity: str, delta_t: float) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    return np.array(nfb.courant_numbers(_alpha(rt, field, phi), phi, delta_t))


def mules_explicit(
    rt: Any, field: str, velocity: str, delta_t: float, n_steps: int, n_corr: int
) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    alpha, alpha_old = _alpha(rt, field, phi), _alpha(rt, field, phi)
    controls = nfb.MulesControls(delta_t)
    for _ in range(n_steps):
        alpha_old.assign(alpha)
        for _ in range(n_corr):
            alpha_phi = _alpha_phi_un(alpha, phi, 1.0)
            nfb.mules_explicit_solve(alpha, alpha_old, phi, alpha_phi, controls)
    return _internal(alpha)


def mules_correct(
    rt: Any, field: str, base: str, velocity: str, delta_t: float, relax_old: float
) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    alpha = _alpha(rt, field, phi)
    alpha_phi_un = _alpha_phi_un(alpha, phi, 1.0)
    correction = alpha_phi_un - nfb.upwind_flux(_alpha(rt, base, phi), phi)
    controls = nfb.MulesControls(delta_t)
    nfb.mules_correct(alpha, alpha_phi_un, correction, controls, relax_old=relax_old)
    return _internal(alpha)


def transport_properties(rt: Any) -> np.ndarray:
    """Every entry of ``TwoPhaseTransportProperties``, as text."""
    p = nfb.read_two_phase_transport_properties(rt)
    values = (p.phase1, p.phase2, p.rho1, p.nu1, p.rho2, p.nu2, p.sigma)
    return np.array([str(value) for value in values])


def _rho(rt: Any) -> Any:
    properties = nfb.read_two_phase_transport_properties(rt)
    alpha = nfb.read_scalar_volume_field(rt, "alpha.water")
    rho = nfb.create_uniform_volume_field(rt, "rho", 7.0)
    nfb.update_mixture_density(alpha, properties.rho1, properties.rho2, rho)
    return rho


def density(rt: Any) -> np.ndarray:
    return _with_boundary(_rho(rt))


def viscosity(rt: Any) -> np.ndarray:
    alpha = nfb.read_scalar_volume_field(rt, "alpha.water")
    nu = nfb.create_uniform_volume_field(rt, "nuMixture", 7.0)
    nfb.update_mixture_viscosity(alpha, nfb.read_two_phase_transport_properties(rt), nu)
    return _with_boundary(nu)


def rho_phi(rt: Any, velocity: str) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    result = phi * 7.0
    nfb.multiply(nfb.linear_interpolate(_rho(rt)), phi, result)
    return _with_boundary(result)


def interpolate(rt: Any, field: str, into: bool) -> np.ndarray:
    phi = nfb.create_phi(rt, "URotation")
    field_values = nfb.read_scalar_volume_field(rt, field)
    return _with_boundary(_compute(into, phi, nfb.linear_interpolate, field_values))


def multiply(rt: Any, x: str, y: str) -> np.ndarray:
    product = nfb.create_uniform_volume_field(rt, "product", 7.0)
    factors = (nfb.read_scalar_volume_field(rt, name) for name in (x, y))
    nfb.multiply(*factors, product)
    return _with_boundary(product)


def field_algebra(rt: Any, operation: str, on_faces: bool, out: str) -> np.ndarray:
    """``[x, y, result]`` of ``2x - 3y`` or ``x*y``, written into ``new``, ``x`` or ``y``."""
    x, y = (nfb.read_scalar_volume_field(rt, name) for name in ("T", "rAU"))
    if on_faces:
        x, y = nfb.linear_interpolate(x), nfb.linear_interpolate(y)
    inputs = [_with_boundary(x), _with_boundary(y)]
    result = {"new": x * 7.0, "x": x, "y": y}[out]
    if operation == "multiply":
        nfb.multiply(x, y, result)
    else:
        nfb.linear_combination(2.0, x, -3.0, y, result)
    return np.stack([*inputs, _with_boundary(result)])


_OPS = {
    op.__name__: op
    for op in (
        phase_flux,
        compression_velocity,
        compression_flux,
        nhatf,
        corrected_walls,
        courant_numbers,
        mules_explicit,
        mules_correct,
        transport_properties,
        density,
        viscosity,
        rho_phi,
        interpolate,
        multiply,
        field_algebra,
    )
}


def _serve_case(executor: str) -> None:
    # every NeoN object must die with this frame, before _main finalizes Kokkos
    arg_list = pyf.argList(["neonVofWorker"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    serve(lambda request: _OPS[request["func"]](rt, **request["params"]))


if __name__ == "__main__":
    nn.initialize(["neonVofWorker"])
    _serve_case(sys.argv[1])
    gc.collect()  # drop any cyclic refs holding Kokkos views before finalize
    nn.finalize()
