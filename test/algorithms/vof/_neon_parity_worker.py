# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Persistent NeoN worker of the VoF parity tests, for one staged case and executor.

Started as ``python _neon_parity_worker.py <case_dir> <executor>``; owns the
one ``Foam::Time`` and the Kokkos runtime of its process, reads the staged
fields once, then serves JSON-line requests from stdin (``{"func", "args",
"out", "data"?}``), saving each result as ``<out>.npy`` and replying
``#RESULT {...}`` on stdout.

After the pybFoam worker persists ``0/<name>``, a ``field.reload`` request
re-reads the field from disk into a fresh NeoN field on this worker's executor
(host to device copy on GPU). ``flux.update`` rebuilds ``phi`` from the on-disk
``U`` exactly like startup (``nfb.create_phi`` runs OpenFOAM's ``fvc::flux``),
so both backends consume a bit-identical flux. The live fields are looked up
per request from the case's ``fields`` dict, never captured in the op closures.

Operator notes:
- ``vof.*`` / ``mules.*`` run the NeoFOAM VoF bindings (``vanleer_flux``,
  ``interface_compression_velocity``, ``interface_nhatf``,
  ``add_interface_compression_flux``, ``upwind_flux``, ``courant_numbers``,
  ``mules_explicit_solve``, ``mules_correct``) with the same data payloads as
  the pybFoam worker; the MULES ops return the new internal field and then
  restore the case's one, boundary values included. With the ``into`` flag the
  flux ops use the ``out=`` variants, writing into a buffer of stale values.
  ``vof.alphaPhaseFlux`` is interFoam's alphaPhiUn as the NeoN MULES ops compose
  it: ``vanleer_flux``, then ``add_interface_compression_flux`` of
  ``interface_compression_velocity`` and ``interface_nhatf``.
  ``vof.compressionFlux`` adds the compression flux with ``phir = phi`` (``phic
  = phi``, ``nhatf = 1``, both exact) to a zero flux.
- ``vof.nHatf`` and ``field.correctedBoundary`` work on a fresh copy of the
  field whose boundary ``correct_boundary_conditions_with_flux`` (``phi``) has
  corrected, as the pybFoam worker's ``correctBoundaryConditions`` does;
  ``field.correctBoundary`` corrects the case's field itself.
- all results are copied to host; every NeoN object stays local to
  ``_serve_case`` so teardown happens before ``nn.finalize()``.
"""

from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from _worker_protocol import _ALPHA_FIELDS, _Ops, _serve

from neofoam import neofoam_bindings as nfb


@dataclass
class _Case:
    """The NeoN runtime and the live fields the operators read."""

    rt: Any
    fields: dict[str, Any]


def _to_numpy(vec: Any) -> np.ndarray:
    return np.asarray(vec.copy_to_host())


def _with_boundary(field: Any) -> np.ndarray:
    return np.concatenate(
        [_to_numpy(field.internal_vector()), _to_numpy(field.boundary_data_value())]
    )


def _read_case(rt: Any, scalar_fields: tuple[str, ...]) -> _Case:
    """``U``, its ``phi`` and the scalar fields as the staged case holds them."""
    fields = {"U": nfb.read_vector_volume_field(rt, "U"), "phi": nfb.create_phi(rt, "U")}
    for name in scalar_fields:
        fields[name] = nfb.read_scalar_volume_field(rt, name)
    return _Case(rt, fields)


def _reload_scalar(case: _Case, name: str) -> None:
    case.fields[name] = nfb.read_scalar_volume_field(case.rt, name)


def _reload_velocity(case: _Case) -> None:
    case.fields["U"] = nfb.read_vector_volume_field(case.rt, "U")


def _update_flux(case: _Case) -> None:
    case.fields["phi"] = nfb.create_phi(case.rt, "U")


def _stale_buffer(case: _Case) -> Any:
    """A face field of stale non-zero values for an ``out=`` variant to overwrite."""
    return case.fields["phi"] * 7.0


def _compression_velocity(case: _Case, data: Any) -> np.ndarray:
    c_alpha, into = float(data[0]), bool(data[1])
    phi = case.fields["phi"]
    if not into:
        return _with_boundary(nfb.interface_compression_velocity(phi, c_alpha))
    out = _stale_buffer(case)
    nfb.interface_compression_velocity(phi, c_alpha, out=out)
    return _with_boundary(out)


def _phase_flux(case: _Case, name: str, c_alpha: float, into: bool = False) -> Any:
    """alphaPhiUn from new fields, or (``into``) from the out= bindings into stale buffers."""
    rt, alpha, phi = case.rt, case.fields[name], case.fields["phi"]
    if not into:
        flux = nfb.vanleer_flux(rt, alpha, phi)
        phic = nfb.interface_compression_velocity(phi, c_alpha)
        nfb.add_interface_compression_flux(rt, alpha, phic, nfb.interface_nhatf(rt, alpha), flux)
        return flux
    flux, phic, nhatf = _stale_buffer(case), _stale_buffer(case), _stale_buffer(case)
    nfb.vanleer_flux(rt, alpha, phi, out=flux)
    nfb.interface_compression_velocity(phi, c_alpha, out=phic)
    nfb.interface_nhatf(rt, alpha, out=nhatf)
    nfb.add_interface_compression_flux(rt, alpha, phic, nhatf, flux)
    return flux


def _compression_flux(case: _Case, name: str) -> np.ndarray:
    rt, phi = case.rt, case.fields["phi"]
    flux = nfb.create_uniform_surface_field(rt, "compressionFlux", 0.0)
    unit_normal = nfb.create_uniform_surface_field(rt, "unitNormal", 1.0)
    nfb.add_interface_compression_flux(rt, case.fields[name], phi, unit_normal, flux)
    return _with_boundary(flux)


def _corrected(case: _Case, name: str) -> Any:
    """A fresh copy of the field, its boundary corrected with phi."""
    alpha = nfb.read_scalar_volume_field(case.rt, name)
    nfb.correct_boundary_conditions_with_flux(alpha, case.fields["phi"])
    return alpha


def _restoring(case: _Case, name: str, step: Callable[[Any], None]) -> np.ndarray:
    """Run ``step`` on the field, return the result, restore the field's previous values."""
    previous = nfb.read_scalar_volume_field(case.rt, name)
    previous.assign(case.fields[name])  # boundary values too: a reload would re-evaluate them
    step(case.fields[name])
    result = _to_numpy(case.fields[name].internal_vector())
    case.fields[name] = previous
    return result


def _mules_explicit(case: _Case, name: str, data: Any) -> np.ndarray:
    delta_t, c_alpha, n_steps, n_corr = data
    alpha_old = nfb.read_scalar_volume_field(case.rt, name)
    controls = nfb.MulesControls(float(delta_t))

    def steps(alpha: Any) -> None:
        for _ in range(int(n_steps)):
            alpha_old.assign(alpha)
            for _ in range(int(n_corr)):
                alpha_phi = _phase_flux(case, name, float(c_alpha))
                nfb.mules_explicit_solve(alpha, alpha_old, case.fields["phi"], alpha_phi, controls)

    return _restoring(case, name, steps)


def _mules_correct(case: _Case, name: str, base: str, data: Any) -> np.ndarray:
    delta_t, c_alpha, relax_old = data
    controls = nfb.MulesControls(float(delta_t))

    def step(alpha: Any) -> None:
        alpha_phi_un = _phase_flux(case, name, float(c_alpha))
        corr = alpha_phi_un - nfb.upwind_flux(case.fields[base], case.fields["phi"])
        nfb.mules_correct(alpha, alpha_phi_un, corr, controls, relax_old=float(relax_old))

    return _restoring(case, name, step)


def _alpha_ops(case: _Case, name: str) -> _Ops:
    """The VoF/MULES ops of one phase-fraction field."""
    fields = case.fields
    ops: _Ops = {
        ("field.reload", (name,)): lambda d: _reload_scalar(case, name),
        ("vof.alphaPhaseFlux", (name,)): lambda d: _to_numpy(
            _phase_flux(case, name, float(d[0]), bool(d[1])).internal_vector()
        ),
        ("vof.compressionFlux", (name,)): lambda d: _compression_flux(case, name),
        ("mules.explicitSolve", (name,)): lambda d: _mules_explicit(case, name, d),
        ("vof.courantNumbers", (name,)): lambda d: np.array(
            nfb.courant_numbers(fields[name], fields["phi"], float(d[0]))
        ),
        ("field.correctBoundary", (name,)): lambda d: (
            nfb.correct_boundary_conditions_with_flux(fields[name], fields["phi"])
        ),
        ("vof.nHatf", (name,)): lambda d: _with_boundary(
            nfb.interface_nhatf(case.rt, _corrected(case, name))
        ),
        ("field.correctedBoundary", (name,)): lambda d: _to_numpy(
            _corrected(case, name).boundary_data_value()
        ),
    }
    for base in _ALPHA_FIELDS:
        ops[("mules.correct", (name, base))] = lambda d, base=base: _mules_correct(
            case, name, base, d
        )
    return ops


def _ops(case: _Case) -> _Ops:
    """The op table of the ``sharpSphere`` case."""
    ops: _Ops = {
        ("field.reload", ("U",)): lambda d: _reload_velocity(case),
        ("flux.update", ("U",)): lambda d: _update_flux(case),
        ("vof.compressionVelocity", ("phi",)): lambda d: _compression_velocity(case, d),
    }
    for name in _ALPHA_FIELDS:
        ops |= _alpha_ops(case, name)
    return ops


def _serve_case(case_dir: Path, executor: str) -> None:
    """Read the case once, then serve requests."""
    os.chdir(case_dir)
    # pybFoam holds raw references, and every NeoN object must die with this frame, before
    # _main finalizes Kokkos
    arg_list = pyf.argList(["neonVofParityWorker"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    _serve(_ops(_read_case(rt, _ALPHA_FIELDS)))


def _main() -> None:
    nn.initialize(["neonVofParityWorker"])
    _serve_case(Path(sys.argv[1]).resolve(), sys.argv[2])
    gc.collect()  # drop any cyclic refs holding Kokkos views before finalize
    nn.finalize()


if __name__ == "__main__":
    _main()
