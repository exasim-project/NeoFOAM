# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Persistent NeoN worker of the two-phase parity tests, for one staged case and executor."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any, Callable

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from _neon_parity_worker import (
    _Case,
    _read_case,
    _reload_scalar,
    _reload_velocity,
    _stale_buffer,
    _to_numpy,
    _update_flux,
    _with_boundary,
)
from _worker_protocol import _Ops, _serve

from neofoam import neofoam_bindings as nfb

_SCALAR_FIELDS = ("T", "TfixedGradient", "rAU", "alpha.water", "alphaInletOutlet", "p_rgh")
_FOREIGN_MESH_ENTRIES = (
    "interface_curvature",
    "gravity_face_force",
    "surface_tension_face_force",
    "buoyancy_flux",
    "buoyant_momentum_flux",
    "reconstruct",
    "update_velocity_buoyant_split",
    "update_static_pressure",
)


def _transport_properties(case: _Case) -> np.ndarray:
    properties = nfb.read_two_phase_transport_properties(case.rt)
    return np.array(
        [properties.rho1, properties.nu1, properties.rho2, properties.nu2, properties.sigma]
    )


def _into_or_new(case: _Case, data: Any, compute: Callable[..., Any]) -> Any:
    """compute() as a new field, or with ``data[0]`` set into a stale buffer via out=."""
    if data is None or not bool(data[0]):
        return compute()
    out = _stale_buffer(case)
    compute(out=out)
    return out


def _density(case: _Case, properties: Any) -> Any:
    result = nfb.create_uniform_volume_field(case.rt, "rho", 7.0)
    nfb.update_mixture_density(case.fields["alpha.water"], properties.rho1, properties.rho2, result)
    return result


def _viscosity(case: _Case, properties: Any) -> Any:
    result = nfb.create_uniform_volume_field(case.rt, "nuMixture", 7.0)
    nfb.update_mixture_viscosity(case.fields["alpha.water"], properties, result)
    return result


def _product(case: _Case) -> Any:
    result = nfb.create_uniform_volume_field(case.rt, "TrAU", 7.0)
    nfb.multiply(case.fields["T"], case.fields["rAU"], result)
    return result


def _rho_phi(case: _Case, properties: Any) -> Any:
    result = _stale_buffer(case)
    rho_f = nfb.linear_interpolate(case.rt, _density(case, properties))
    nfb.multiply(rho_f, case.fields["phi"], result)
    return result


def _rauf(case: _Case) -> Any:
    return nfb.linear_interpolate(case.rt, case.fields["rAU"])


def _gravity_face_force(case: _Case, properties: Any, data: Any = None) -> Any:
    density = _density(case, properties)
    return _into_or_new(
        case,
        data,
        lambda **out: nfb.gravity_face_force(case.rt, case.fields["ghf"], density, **out),
    )


def _curvature(case: _Case) -> Any:
    result = nfb.create_uniform_volume_field(case.rt, "K", 7.0)
    nfb.interface_curvature(nfb.interface_nhatf(case.rt, case.fields["alpha.water"]), out=result)
    return result


def _surface_tension_force(case: _Case, properties: Any, data: Any) -> Any:
    sigma_k = nfb.create_uniform_volume_field(case.rt, "sigmaK", 7.0)
    interface_k = _curvature(case)
    nfb.linear_combination(properties.sigma, interface_k, 0.0, interface_k, sigma_k)
    return _into_or_new(
        case,
        data,
        lambda **out: nfb.surface_tension_face_force(
            case.rt, sigma_k, case.fields["alpha.water"], **out
        ),
    )


def _phig(case: _Case, properties: Any, data: Any = None) -> Any:
    force = _gravity_face_force(case, properties)
    return _into_or_new(case, data, lambda **out: nfb.buoyancy_flux(force, _rauf(case), **out))


def _constrain_pressure(case: _Case, properties: Any) -> Any:
    fields = case.fields
    phi_hbya = fields["phi"] + _phig(case, properties)
    nfb.constrain_pressure(fields["p_rgh"], fields["U"], phi_hbya, _rauf(case))
    return fields["p_rgh"]


def _momentum_flux(case: _Case, properties: Any, data: Any) -> Any:
    _constrain_pressure(case, properties)
    force = _gravity_face_force(case, properties)
    return _into_or_new(
        case,
        data,
        lambda **out: nfb.buoyant_momentum_flux(case.rt, force, case.fields["p_rgh"], **out),
    )


def _static_pressure(case: _Case, properties: Any) -> Any:
    result = nfb.create_uniform_volume_field(case.rt, "p", 7.0)
    density = _density(case, properties)
    nfb.update_static_pressure(case.fields["p_rgh"], density, case.fields["gh"], result)
    return result


def _reconstructed(case: _Case) -> np.ndarray:
    result = nfb.read_vector_volume_field(case.rt, "U")
    nfb.reconstruct(case.fields["phi"], result)
    return np.concatenate(
        [_to_numpy(result.internal_vector()), _to_numpy(nfb.vector_boundary_values(result))]
    )


def _buoyant_velocity(case: _Case, properties: Any) -> np.ndarray:
    fields = case.fields
    result = nfb.read_vector_volume_field(case.rt, "U")
    numerator = _phig(case, properties)
    nfb.linear_combination(1.0, numerator, -1.0, fields["phi"], numerator)
    nfb.update_velocity_buoyant_split(fields["U"], fields["rAU"], numerator, _rauf(case), result)
    return _to_numpy(result.internal_vector())


def _momentum_flux_of(case: _Case, properties: Any, name: str) -> Any:
    """``(gravity_face_force - snGrad(<name>))*magSf`` of a field on uncorrected snGrad."""
    force = _gravity_face_force(case, properties)
    return nfb.buoyant_momentum_flux(case.rt, force, case.fields[name])


def _phig_with_surface_tension(case: _Case, properties: Any) -> Any:
    """``phig`` of the full face force, surface tension plus gravity."""
    force = _surface_tension_force(case, properties, None) + _gravity_face_force(case, properties)
    return nfb.buoyancy_flux(force, _rauf(case))


def _unsupported_scheme(case: _Case, name: str) -> None:
    """A face force on a field whose fvSchemes entries the kernels refuse: must raise."""
    field = nfb.create_uniform_volume_field(case.rt, name, 1.0)
    if name == "interpolateUpwind":
        nfb.surface_tension_face_force(case.rt, field, case.fields["alpha.water"])
    else:
        nfb.gravity_face_force(case.rt, case.fields["ghf"], field)


def _aliased_out(case: _Case, properties: Any, entry: str) -> None:
    """A face force whose out is also its face-field input: must raise."""
    if entry == "gravity_face_force":
        buffer = case.fields["ghf"] * 1.0
        nfb.gravity_face_force(case.rt, buffer, _density(case, properties), out=buffer)
    else:
        force = _gravity_face_force(case, properties)
        nfb.buoyant_momentum_flux(case.rt, force, case.fields["p_rgh"], out=force)


def _foreign_mesh(case: _Case, properties: Any, entry: str) -> None:
    """One entry point with an operand on another mesh: must raise."""
    rt, fields = case.rt, case.fields
    exec_, mesh = nn.SerialExecutor(), nn.create_single_cell_mesh(nn.SerialExecutor())
    surface = nn.ScalarSurfaceField(exec_, "foreign", mesh)
    volume = nn.ScalarVolumeField(exec_, "foreign", mesh)
    phi, u, rau = fields["phi"], fields["U"], fields["rAU"]
    calls: dict[str, Callable[[], object]] = {
        "interface_curvature": lambda: nfb.interface_curvature(phi, volume),
        "gravity_face_force": lambda: nfb.gravity_face_force(
            rt, surface, _density(case, properties)
        ),
        "surface_tension_face_force": lambda: nfb.surface_tension_face_force(
            rt, volume, fields["alpha.water"]
        ),
        "buoyancy_flux": lambda: nfb.buoyancy_flux(phi, surface),
        "buoyant_momentum_flux": lambda: nfb.buoyant_momentum_flux(rt, surface, fields["p_rgh"]),
        "reconstruct": lambda: nfb.reconstruct(phi, nn.VectorVolumeField(exec_, "foreign", mesh)),
        "update_velocity_buoyant_split": lambda: nfb.update_velocity_buoyant_split(
            u, rau, surface, phi, nfb.read_vector_volume_field(rt, "U")
        ),
        "update_static_pressure": lambda: nfb.update_static_pressure(
            fields["p_rgh"],
            _density(case, properties),
            volume,
            nfb.create_uniform_volume_field(rt, "p", 7.0),
        ),
    }
    calls[entry]()


def _corrected_with_flux(case: _Case, name: str) -> np.ndarray:
    nfb.correct_boundary_conditions_with_flux(case.fields[name], case.fields["phi"])
    return _to_numpy(case.fields[name].boundary_data_value())


def _buoyancy_ops(case: _Case, properties: Any) -> _Ops:
    """gh.H, the face forces, the pressure constraint and the velocity update."""
    alpha_water = ("alpha.water",)
    ops: _Ops = {
        ("twoPhase.gh", ()): lambda d: _with_boundary(case.fields["gh"]),
        ("twoPhase.ghf", ()): lambda d: _with_boundary(case.fields["ghf"]),
        ("twoPhase.staticPressure", alpha_water): lambda d: _with_boundary(
            _static_pressure(case, properties)
        ),
        ("buoyancy.gravityFaceForce", alpha_water): lambda d: _with_boundary(
            _gravity_face_force(case, properties, d)
        ),
        ("buoyancy.flux", alpha_water): lambda d: _with_boundary(_phig(case, properties, d)),
        ("interface.nHatf", alpha_water): lambda d: _with_boundary(
            _into_or_new(
                case,
                d,
                lambda **out: nfb.interface_nhatf(case.rt, case.fields["alpha.water"], **out),
            )
        ),
        ("interface.curvature", alpha_water): lambda d: _with_boundary(_curvature(case)),
        ("interface.surfaceTensionForce", alpha_water): lambda d: _with_boundary(
            _surface_tension_force(case, properties, d)
        ),
        ("buoyancy.constrainPressure", alpha_water): lambda d: _to_numpy(
            _constrain_pressure(case, properties).boundary_data_value()
        ),
        ("buoyancy.momentumFlux", alpha_water): lambda d: _with_boundary(
            _momentum_flux(case, properties, d)
        ),
        ("buoyancy.reconstruct", ("phi",)): lambda d: _reconstructed(case),
        ("buoyancy.velocity", alpha_water): lambda d: _buoyant_velocity(case, properties),
        ("buoyancy.fluxSurfaceTension", alpha_water): lambda d: _with_boundary(
            _phig_with_surface_tension(case, properties)
        ),
    }
    for name in ("T", "TfixedGradient"):
        ops[("buoyancy.momentumFluxOf", (name,))] = lambda d, name=name: _with_boundary(
            _momentum_flux_of(case, properties, name)
        )
    for name in ("snGradLimited", "gradLeastSquares", "interpolateUpwind"):
        ops[("buoyancy.unsupportedScheme", (name,))] = lambda d, name=name: _unsupported_scheme(
            case, name
        )
    for entry in ("gravity_face_force", "buoyant_momentum_flux"):
        ops[("buoyancy.aliasedOut", (entry,))] = lambda d, entry=entry: _aliased_out(
            case, properties, entry
        )
    for entry in _FOREIGN_MESH_ENTRIES:
        ops[("buoyancy.foreignMesh", (entry,))] = lambda d, entry=entry: _foreign_mesh(
            case, properties, entry
        )
    return ops


def _ops(case: _Case) -> _Ops:
    """The op table of the ``twoPhase`` case."""
    properties = nfb.read_two_phase_transport_properties(case.rt)
    case.fields |= {"gh": nfb.create_gh(case.rt), "ghf": nfb.create_ghf(case.rt)}
    alpha_water = ("alpha.water",)
    ops: _Ops = {
        ("twoPhase.properties", ()): lambda d: _transport_properties(case),
        ("twoPhase.phases", ()): lambda d: np.array([properties.phase1, properties.phase2]),
        ("twoPhase.density", alpha_water): lambda d: _with_boundary(_density(case, properties)),
        ("twoPhase.viscosity", alpha_water): lambda d: _with_boundary(_viscosity(case, properties)),
        ("twoPhase.rhoPhi", alpha_water): lambda d: _with_boundary(_rho_phi(case, properties)),
        ("twoPhase.interpolate", ("rAU",)): lambda d: _with_boundary(
            _into_or_new(
                case, d, lambda **out: nfb.linear_interpolate(case.rt, case.fields["rAU"], **out)
            )
        ),
        ("twoPhase.multiply", ("T", "rAU")): lambda d: _with_boundary(_product(case)),
        ("field.reload", ("U",)): lambda d: _reload_velocity(case),
        ("flux.update", ("U",)): lambda d: _update_flux(case),
    }
    for name in _SCALAR_FIELDS:
        ops[("field.reload", (name,))] = lambda d, name=name: _reload_scalar(case, name)
    ops[("bc.correctWithFlux", ("alphaInletOutlet",))] = lambda d: _corrected_with_flux(
        case, "alphaInletOutlet"
    )
    return ops | _buoyancy_ops(case, properties)


def _serve_case(case_dir: Path, executor: str) -> None:
    """Read the case once, then serve requests."""
    os.chdir(case_dir)
    # pybFoam holds raw references, and every NeoN object must die with this frame, before
    # _main finalizes Kokkos
    arg_list = pyf.argList(["neonTwoPhaseParityWorker"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    _serve(_ops(_read_case(rt, _SCALAR_FIELDS)))


def _main() -> None:
    nn.initialize(["neonTwoPhaseParityWorker"])
    _serve_case(Path(sys.argv[1]).resolve(), sys.argv[2])
    gc.collect()  # drop any cyclic refs holding Kokkos views before finalize
    nn.finalize()


if __name__ == "__main__":
    _main()
