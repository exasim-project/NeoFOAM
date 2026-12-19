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
from _outputs import pack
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
    assert binding(*args, out=out) is None
    return out


def _interpolate(field: Any) -> Any:
    return nn.exp.interpolate(field, nn.TokenList(["linear"]))


def _flux(phi: Any, alpha: Any, scheme: str) -> Any:
    """``fvc::flux(phi, alpha, scheme)``, written into a stale buffer."""
    faces = phi * 7.0
    interpolation = nn.SurfaceInterpolationScalar(phi.exec(), phi.mesh(), nn.TokenList([scheme]))
    interpolation.interpolate_into(phi, alpha, faces)
    faces *= phi
    return faces


def _alpha_phi_un(alpha: Any, phi: Any, c_alpha: float, into: bool = False) -> Any:
    compute = partial(_compute, into, phi)
    flux = _flux(phi, alpha, "vanLeer")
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
    alpha_phi = phi  # what no step at all returns
    controls = nfb.MulesControls(delta_t)
    for _ in range(n_steps):
        alpha_old.assign(alpha)
        for _ in range(n_corr):
            alpha_phi = _alpha_phi_un(alpha, phi, 1.0)
            nfb.mules_explicit_solve(alpha, alpha_old, phi, alpha_phi, controls)
    walls = np.asarray(alpha.boundary_data_value().copy_to_host())
    return pack(alpha=_internal(alpha), walls=walls, flux=_with_boundary(alpha_phi))


def mules_correct(
    rt: Any, field: str, base: str, velocity: str, delta_t: float, relax_old: float
) -> np.ndarray:
    phi = nfb.create_phi(rt, velocity)
    alpha = _alpha(rt, field, phi)
    alpha_phi_un = _alpha_phi_un(alpha, phi, 1.0)
    correction = alpha_phi_un - _flux(phi, _alpha(rt, base, phi), "upwind")
    controls = nfb.MulesControls(delta_t)
    nfb.mules_correct(alpha, alpha_phi_un, correction, controls, relax_old=relax_old)
    return pack(alpha=_internal(alpha), flux=_with_boundary(correction))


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


def _rho_phi(rt: Any) -> Any:
    return _interpolate(_rho(rt)) * nfb.create_phi(rt, "URotation")


def rho_phi(rt: Any) -> np.ndarray:
    return _with_boundary(_rho_phi(rt))


def rauf(rt: Any) -> np.ndarray:
    return _with_boundary(_rauf(rt))


def multiply(rt: Any) -> np.ndarray:
    product = nfb.read_scalar_volume_field(rt, "T")
    product *= nfb.read_scalar_volume_field(rt, "rAU")
    return _with_boundary(product)


def linear_combination(rt: Any, on_faces: bool, out: str) -> np.ndarray:
    """``[x, y, result]`` of ``2x - 3y``, written into ``new``, ``x`` or ``y``."""
    x, y = (nfb.read_scalar_volume_field(rt, name) for name in ("T", "rAU"))
    if on_faces:
        x, y = _interpolate(x), _interpolate(y)
    inputs = [_with_boundary(x), _with_boundary(y)]
    result = {"new": x * 7.0, "x": x, "y": y}[out]
    nfb.linear_combination(2.0, x, -3.0, y, result)
    return np.stack([*inputs, _with_boundary(result)])


def gh(rt: Any) -> np.ndarray:
    return _with_boundary(nfb.create_gh(rt))


def ghf(rt: Any) -> np.ndarray:
    return _with_boundary(nfb.create_ghf(rt))


def static_pressure(rt: Any) -> np.ndarray:
    pressure = nfb.create_uniform_volume_field(rt, "p", 7.0)
    pressure[:] = nfb.read_scalar_volume_field(rt, "p_rgh") + _rho(rt) * nfb.create_gh(rt)
    return _with_boundary(pressure)


def _sn_grad(rt: Any, field: Any) -> Any:
    result = nfb.create_uniform_surface_field(rt, "snGrad", 7.0)
    nfb.sn_grad_into(rt, field, result)
    return result


def _gravity_force(rt: Any) -> Any:
    force = _sn_grad(rt, _rho(rt))
    force *= nfb.create_ghf(rt)
    force *= -1.0
    return force


def _curvature(rt: Any, flux: Any) -> Any:
    result = nfb.create_uniform_volume_field(rt, "K", 7.0)
    nfb.interface_curvature(flux, result)
    return result


def _surface_tension_force(rt: Any) -> Any:
    alpha = nfb.read_scalar_volume_field(rt, "alpha.water")
    sigma_k = _curvature(rt, nfb.interface_nhatf(alpha))
    sigma_k *= nfb.read_two_phase_transport_properties(rt).sigma
    return _interpolate(sigma_k) * _sn_grad(rt, alpha)


def _rauf(rt: Any) -> Any:
    return _interpolate(nfb.read_scalar_volume_field(rt, "rAU"))


def _phig(rt: Any, force: Any) -> Any:
    return force * _rauf(rt) * nfb.mag_sf(rt)


def _constrained_pressure(rt: Any) -> Any:
    pressure = nfb.read_scalar_volume_field(rt, "p_rgh")
    phi_hbya = nfb.create_phi(rt, "URotation") + _phig(rt, _gravity_force(rt))
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    nfb.constrain_pressure(pressure, velocity, phi_hbya, _rauf(rt))
    return pressure


def constrained_pressure(rt: Any) -> np.ndarray:
    return _with_boundary(_constrained_pressure(rt))


def sn_grad(rt: Any, field: str) -> np.ndarray:
    """``p_rgh`` after constrain_pressure has set its wall gradient."""
    if field == "p_rgh":
        return _with_boundary(_sn_grad(rt, _constrained_pressure(rt)))
    return _with_boundary(_sn_grad(rt, nfb.read_scalar_volume_field(rt, field)))


def gravity_force(rt: Any) -> np.ndarray:
    return _with_boundary(_gravity_force(rt))


def phig(rt: Any) -> np.ndarray:
    return _with_boundary(_phig(rt, _gravity_force(rt)))


def curvature_of_rho_phi(rt: Any) -> np.ndarray:
    return _with_boundary(_curvature(rt, _rho_phi(rt)))


def curvature(rt: Any) -> np.ndarray:
    alpha = nfb.read_scalar_volume_field(rt, "alpha.water")
    return _with_boundary(_curvature(rt, nfb.interface_nhatf(alpha)))


def interface_normal(rt: Any, into: bool) -> np.ndarray:
    alpha = nfb.read_scalar_volume_field(rt, "alpha.water")
    phi = nfb.create_phi(rt, "URotation")
    return _with_boundary(_compute(into, phi, nfb.interface_nhatf, alpha))


def surface_tension_force(rt: Any) -> np.ndarray:
    return _with_boundary(_surface_tension_force(rt))


def phig_with_surface_tension(rt: Any) -> np.ndarray:
    return _with_boundary(_phig(rt, _surface_tension_force(rt) + _gravity_force(rt)))


def buoyant_velocity(rt: Any) -> np.ndarray:
    """The velocity corrector with HbyA = U and phi as the pressure flux."""
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    rau = nfb.read_scalar_volume_field(rt, "rAU")
    numerator = _phig(rt, _gravity_force(rt)) - nfb.create_phi(rt, "URotation")
    result = nfb.read_vector_volume_field(rt, "UTranslation")
    nfb.update_velocity_buoyant(velocity, rau, numerator, _rauf(rt), result)
    return _internal(result)


def sn_grad_of_scheme(rt: Any, name: str) -> None:
    """sn_grad_into of a field *name*, which selects its fvSchemes entries."""
    _sn_grad(rt, nfb.create_uniform_volume_field(rt, name, 1.0))


def foreign_mesh(rt: Any, binding: str) -> None:
    """One binding with an operand on another mesh."""
    serial = nn.SerialExecutor()
    mesh = nn.create_single_cell_mesh(serial)
    surface = nn.ScalarSurfaceField(serial, "foreign", mesh)
    volume = nn.ScalarVolumeField(serial, "foreign", mesh)
    phi = nfb.create_phi(rt, "URotation")
    rau = nfb.read_scalar_volume_field(rt, "rAU")
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    arguments = {
        "interface_curvature": (phi, volume),
        "sn_grad_into": (rt, rau, surface),
        "update_velocity_buoyant": (velocity, rau, surface, phi, velocity),
    }
    getattr(nfb, binding)(*arguments[binding])


def _serve_case(executor: str) -> None:
    # every NeoN object must die with this frame, before _main finalizes Kokkos
    arg_list = pyf.argList(["neonVofWorker"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    serve(lambda request: globals()[request["func"]](rt, **request["params"]))


if __name__ == "__main__":
    nn.initialize(["neonVofWorker"])
    _serve_case(sys.argv[1])
    gc.collect()  # drop any cyclic refs holding Kokkos views before finalize
    nn.finalize()
