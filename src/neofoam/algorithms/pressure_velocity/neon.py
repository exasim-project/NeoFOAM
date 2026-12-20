# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The steps of pEqn.H that the buoyant PIMPLE solvers on NeoN share."""

from typing import Optional

import neon._neon as nn
from pybFoam import Info

import neofoam.neofoam_bindings as nfb
from neofoam.algorithms.pressure_reference import PressureReference

__all__ = ["hydrostatic_pressure", "p_rgh_equation", "report_continuity_errors"]


def p_rgh_equation(
    p_rgh: nn.ScalarVolumeField,
    rAUf: nn.ScalarSurfaceField,
    phiHbyA: nn.ScalarSurfaceField,
    runtime: nfb.RunTime,
    reference: Optional[PressureReference] = None,
) -> nfb.PDESolverScalar:
    """The p_rgh equation of pEqn.H, pinned in the reference cell when p needs a reference.

    Build a new one per non-orthogonal corrector: it holds the correction ``nfb.flux`` adds back.

    Example::

        equation = p_rgh_equation(p_rgh, rAUf, phiHbyA, runtime)
        equation.solve()
    """
    equation = nfb.PDESolverScalar(
        nn.imp.laplacian(rAUf, p_rgh) - nn.exp.div(phiHbyA), p_rgh, runtime
    )
    equation.keep_face_flux_correction()
    if reference is not None and reference.needs_ref:
        # as pEqn.H: the reference value is p_rgh's own current value there
        equation.set_reference(reference.cell, nfb.cell_value(p_rgh, reference.cell))
    return equation


def hydrostatic_pressure(
    p: nn.ScalarVolumeField,
    p_rgh: nn.ScalarVolumeField,
    rho: nn.ScalarVolumeField,
    gh: nn.ScalarVolumeField,
    reference: Optional[PressureReference] = None,
) -> None:
    """``p = p_rgh + rho*gh``, shifted to ``pRefValue`` (and ``p_rgh`` with it) when referenced.

    Overwrites ``p`` in place; ``rho`` is ``rhok`` in a Boussinesq solver.

    Example::

        hydrostatic_pressure(p, p_rgh, rho, gh)
    """
    p.assign(rho)
    p *= gh
    p += p_rgh
    if reference is not None and reference.needs_ref:
        p += reference.value - nfb.cell_value(p, reference.cell)
        p_rgh[:] = p - rho * gh


def report_continuity_errors(
    phi: nn.ScalarSurfaceField, runtime: nfb.RunTime, cumulative: float
) -> float:
    """continuityErrs.H: print the errors of ``phi`` and return the new cumulative error.

    Example::

        cumulative = report_continuity_errors(phi, runtime, cumulative)
    """
    sum_local, global_err = nfb.compute_continuity_error(phi, runtime)
    cumulative += global_err
    Info(
        f"time step continuity errors : sum local = {sum_local}, "
        f"global = {global_err}, cumulative = {cumulative}"
    )
    return float(cumulative)
