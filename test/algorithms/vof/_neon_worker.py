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
from _alpha_eqn import AlphaRun, advance, controls_of
from _outputs import pack
from _worker import serve

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.mules import AlphaFields
from neofoam.algorithms.mules.neon import NeoNMulesOps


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
            alpha.correct_boundary_conditions(phi)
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


def alpha_eqn(
    rt: Any, field: str, oc_coeff: float, second_flux: float, delta_t: float, **settings: Any
) -> np.ndarray:
    phi = nfb.create_phi(rt, "UTranslation")
    alpha = _alpha(rt, field, phi)
    runtime = rt.mesh.time()
    runtime.setDeltaT(delta_t, False)
    controls = controls_of(field, settings)
    ops = NeoNMulesOps(runtime, rt, alpha, phi, controls)
    run = AlphaRun(
        runtime, ops, AlphaFields(alpha, phi * 0.0, phi * 0.0), phi, phi * 1.0, second_flux
    )
    flux = advance(run, controls, oc_coeff, _with_boundary)
    walls = np.asarray(alpha.boundary_data_value().copy_to_host())
    return pack(alpha=_internal(alpha), walls=walls, flux=flux)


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


def linear_combination(rt: Any, on_faces: bool, out: str) -> np.ndarray:
    """``[x, y, result]`` of ``2x - 3y``, written into ``new``, ``x`` or ``y``."""
    x, y = (nfb.read_scalar_volume_field(rt, name) for name in ("T", "rAU"))
    if on_faces:
        x, y = _interpolate(x), _interpolate(y)
    inputs = [_with_boundary(x), _with_boundary(y)]
    result = {"new": x * 7.0, "x": x, "y": y}[out]
    nfb.linear_combination(2.0, x, -3.0, y, result)
    return np.stack([*inputs, _with_boundary(result)])


def _rauf(rt: Any) -> Any:
    return _interpolate(nfb.read_scalar_volume_field(rt, "rAU"))


def _phig(rt: Any) -> Any:
    return nfb.sn_grad(rt, _rho(rt)) * nfb.create_ghf(rt) * _rauf(rt) * nfb.mag_sf(rt) * -1.0


def constrained_pressure(rt: Any, field: str) -> np.ndarray:
    pressure = nfb.read_scalar_volume_field(rt, field)
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    phi_hbya = nfb.create_phi(rt, "URotation") + _phig(rt)
    nfb.constrain_pressure(pressure, velocity, phi_hbya, _rauf(rt))
    return _with_boundary(pressure)


def buoyant_velocity(rt: Any) -> np.ndarray:
    """The velocity corrector with HbyA = U and phi as the pressure flux."""
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    rau = nfb.read_scalar_volume_field(rt, "rAU")
    numerator = _phig(rt) - nfb.create_phi(rt, "URotation")
    result = nfb.read_vector_volume_field(rt, "UTranslation")
    nfb.update_velocity_buoyant(velocity, rau, numerator, _rauf(rt), result)
    return _internal(result)


def sn_grad(rt: Any, field: str) -> np.ndarray:
    return _with_boundary(nfb.sn_grad(rt, nfb.read_scalar_volume_field(rt, field)))


def sn_grad_of_scheme(rt: Any, name: str) -> None:
    """sn_grad of a field *name*, which selects its fvSchemes entries."""
    nfb.sn_grad(rt, nfb.create_uniform_volume_field(rt, name, 1.0))


def curvature(rt: Any) -> np.ndarray:
    """Of ``rhoPhi`` in place of nHatf, which keeps the round-off of nHatf out."""
    return _with_boundary(
        nfb.interface_curvature(_interpolate(_rho(rt)) * nfb.create_phi(rt, "URotation"))
    )


def surface_tension_force(rt: Any) -> np.ndarray:
    alpha = nfb.read_scalar_volume_field(rt, "alpha.water")
    sigma_k = nfb.interface_curvature(nfb.interface_nhatf(alpha))
    sigma_k *= nfb.read_two_phase_transport_properties(rt).sigma
    return _with_boundary(_interpolate(sigma_k) * nfb.sn_grad(rt, alpha))


def foreign_mesh(rt: Any, binding: str, operand: str) -> None:
    """*binding* with its *operand* on another mesh."""
    serial = nn.SerialExecutor()
    mesh = nn.create_single_cell_mesh(serial)
    surface = nn.ScalarSurfaceField(serial, "foreign", mesh)
    volume = nn.ScalarVolumeField(serial, "foreign", mesh)
    phi = nfb.create_phi(rt, "URotation")
    rau = nfb.read_scalar_volume_field(rt, "rAU")
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    arguments = {
        ("sn_grad", "field"): (rt, volume),
        ("update_velocity_buoyant", "numerator_flux"): (velocity, rau, surface, phi, velocity),
    }
    getattr(nfb, binding)(*arguments[binding, operand])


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
