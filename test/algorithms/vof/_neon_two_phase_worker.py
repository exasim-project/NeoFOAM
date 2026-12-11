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
    _update_flux,
    _with_boundary,
)
from _worker_protocol import _Ops, _serve

from neofoam import neofoam_bindings as nfb

_SCALAR_FIELDS = ("T", "rAU", "alpha.water")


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


def _ops(case: _Case) -> _Ops:
    """The op table of the ``twoPhase`` case."""
    properties = nfb.read_two_phase_transport_properties(case.rt)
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
    return ops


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
