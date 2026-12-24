# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The steps of the pressure equation that depend on what a velocity patch does.

OpenFOAM and NeoN ask the C++ patch, and every Python boundary condition is a ``mixed`` one there.
These functions ask the condition itself and leave the native patches to the native functions.
Without Python conditions the result is the native one.
"""

from typing import Any, Callable

import neon
import numpy as np
import pybFoam as foam

import neofoam.neofoam_bindings as neofoam_bindings
from neofoam.fields.boundary.condition import Value, assignable, return_type
from neofoam.fields.mixed import active_patches
from neofoam.framework.context import Context

__all__ = [
    "adjust_phi",
    "constrain_hbya",
    "ddt_corr",
    "fixed_patches",
    "neon_ddt_corr",
    "relax",
    "set_foam_patch",
]


def _free_patches(context: Context, is_free: Callable[[Any], bool]) -> list[int]:
    """The patches of ``U`` with a Python condition for which ``is_free`` holds."""
    return [
        patch.index(context.mesh)
        for patch in active_patches(context, "U")
        if is_free(patch.condition)
    ]


def fixed_patches(context: Context, field: Any) -> list[bool]:
    """Whether each patch of a pybFoam field fixes the value, as ``fixesValue`` of OpenFOAM.

    Example::

        types = ["fixedValue" if fixed else "zeroGradient" for fixed in fixed_patches(ctx, p)]
    """
    conditions = {
        patch.patch: patch.condition for patch in active_patches(context, str(field.name()))
    }
    return [
        return_type(conditions[patch.name()]).fixes_value
        if patch.name() in conditions
        else bool(patch.fixesValue())
        for patch in field.boundaryFieldRef()
    ]


def set_foam_patch(field: Any, index: int, values: Any) -> None:
    """Assign a NeoN vector on the host to a patch of a pybFoam field.

    Example::

        set_foam_patch(phi, index, patch_values(phi, index) * scale)
    """
    field.boundaryFieldRef()[index] == np.asarray(values)  # noqa: B015


def constrain_hbya(context: Context, HbyA: Any, U: Any, p: Any) -> Any:
    """OpenFOAM's ``constrainHbyA`` for a velocity with Python boundary conditions.

    ``HbyA`` takes the velocity on the patches that fix it and keeps the value of the cell on the
    others. OpenFOAM and NeoN decide it for their own patches, but would fix every Python one.
    ``HbyA`` is a ``tmp`` for pybFoam; use the returned field.

    Example::

        HbyA = constrain_hbya(ctx, rAU * UEqn.H(), U, p)
    """
    free = _free_patches(context, assignable)
    if hasattr(U, "exec"):
        kept = {i: 1.0 * HbyA.boundary_field[i] for i in free}
        neofoam_bindings.constrain_hbya(U, p, HbyA)
        for i, values in kept.items():
            HbyA.boundary_field[i][:] = values
        return HbyA
    HbyA = foam.volVectorField(foam.constrainHbyA(HbyA, U, p))
    for i in free:
        set_foam_patch(HbyA, i, neofoam_bindings.patch_cell_values(HbyA, i))
    return HbyA


def ddt_corr(context: Context, U: Any, flux: Any) -> Any:
    """OpenFOAM's ``fvc::ddtCorr`` for a velocity with Python boundary conditions, for pybFoam.

    OpenFOAM leaves the correction out on patches that fix the value, and would do so on every
    Python one. Here a :class:`Gradient` patch keeps it. ``flux`` is ``phi``, or ``Uf`` on a
    moving mesh.

    Example::

        phiHbyA = fvc.flux(HbyA) + fvc.interpolate(rAU) * ddt_corr(ctx, U, phi)
    """
    correction = foam.surfaceScalarField(foam.fvc.ddtCorr(U, flux))
    free = _free_patches(context, lambda condition: not return_type(condition).fixes_value)
    if free:
        # The same velocities on patches that fix nothing
        zero = foam.dimensionedVector(foam.Word("U"), U.dimensions(), foam.vector(0, 0, 0))
        types = ["zeroGradient"] * len(U.boundaryFieldRef())
        velocity = foam.volVectorField.uniform(str(U.name()), U.mesh(), zero, types)
        velocity.oldTime().oldTime().assign(U.oldTime().oldTime())
        velocity.oldTime().assign(U.oldTime())
        everywhere = foam.surfaceScalarField(foam.fvc.ddtCorr(velocity, flux))
        for i in free:
            set_foam_patch(correction, i, neofoam_bindings.patch_values(everywhere, i))
    return correction


def neon_ddt_corr(context: Context, U: Any, phi: Any, scheme: Any) -> Any:
    """:func:`ddt_corr` for NeoN fields; ``scheme`` is the ``DdtScheme`` of the momentum equation.

    Example::

        phiHbyA = flux(hByA) + rAUf * neon_ddt_corr(ctx, U, phi, UEqn.ddt_scheme())
    """
    dt = context.models["neon_runtime"].dt
    correction = neofoam_bindings.exp.ddt_corr(U, phi, dt, context.models["schemes"])
    free = _free_patches(context, lambda condition: not return_type(condition).fixes_value)
    if not free:
        return correction

    # NeoN's formula: a limited difference of the old fluxes, for one or two old times
    time = context.mesh.time()
    second_order = (
        scheme == neofoam_bindings.DdtScheme.BDF2 and time.timeIndex() - time.startTimeIndex() > 1
    )
    old_U, old_phi = neon.old_time(U), neon.old_time(phi)
    levels = [(2.0 if second_order else 1.0, old_phi, neofoam_bindings.flux(old_U))]
    if second_order:
        older_flux = neofoam_bindings.flux(neon.old_time(old_U))
        levels.append((-0.5, neon.old_time(old_phi), older_flux))

    values = neon.ScalarVolumeField(
        U.exec(), "ddtCorr", U.mesh(), _mixed_patches(U.mesh(), context.mesh.boundary().size())
    )
    for i in free:
        terms = [
            weight
            / dt
            * _limited_difference(
                neofoam_bindings.patch_values(flux, i),
                neofoam_bindings.patch_values(interpolated, i),
            )
            for weight, flux, interpolated in levels
        ]
        neofoam_bindings.set_patch(values, i, sum(terms), 0.0, 1.0)
    values.correct_boundary_conditions()
    for i in free:
        correction.boundary_field[i][:] = values.boundary_field[i]
    return correction


def _mixed_patches(mesh: Any, count: int) -> list[Any]:
    """Patches that take any values from ``set_patch``."""
    entries = neon.Dictionary()
    entries.insert_string("type", "mixed")
    return [neon.ScalarVolumeBoundary(mesh, entries, i) for i in range(count)]


def _limited_difference(flux: Any, interpolated: Any) -> Any:
    """The difference, less the larger it is relative to ``flux``, and none beyond ``flux``."""
    difference = flux - interpolated
    limiter = 1.0 - _magnitude(difference) / (_magnitude(flux) + 1e-30)
    return limiter * (1.0 - neofoam_bindings.inflow(limiter)) * difference


def _magnitude(values: Any) -> Any:
    return values * (1.0 - 2.0 * neofoam_bindings.inflow(values))


def adjust_phi(context: Context, phi: Any, U: Any, p: Any) -> None:
    """OpenFOAM's ``adjustPhi`` for a pressure without a fixed level and Python conditions.

    It scales the outflow of the patches that do not fix the velocity, so that the fluxes of the
    closed system balance. For pybFoam fields.

    Example::

        if pressure_reference.needs_ref:
            adjust_phi(ctx, phiHbyA, U, p)
    """
    conditions = {patch.patch: patch.condition for patch in active_patches(context, "U")}
    if not conditions and not active_patches(context, str(p.name())):
        foam.adjustPhi(phi, U, p)
        return
    balance = total = adjustable_outflow = 0.0
    adjustable = []
    fixed = fixed_patches(context, U)
    for i, patch in enumerate(U.boundaryFieldRef()):
        if patch.coupled():
            continue
        flux = neofoam_bindings.patch_values(phi, i)
        inward = flux * neofoam_bindings.inflow(flux)
        outflow = neofoam_bindings.patch_sum(flux - inward)
        inflow = -neofoam_bindings.patch_sum(inward)
        total += inflow + outflow
        balance += inflow
        condition = conditions.get(patch.name())
        kind = condition.model_type if condition else patch.type()
        if fixed[i] and kind != "inletOutlet":
            balance -= outflow
        else:
            adjustable_outflow += outflow
            adjustable.append((i, inward, flux - inward))
    if adjustable_outflow > 1e-15 * total:
        for i, inward, outward in adjustable:
            set_foam_patch(phi, i, inward + outward * (balance / adjustable_outflow))
    elif abs(balance) > 1e-8 * total:
        raise ValueError(f"The boundary fluxes of the closed domain do not balance: {balance}")


def relax(context: Context, field: Any) -> None:
    """``field.relax()`` for a pybFoam field with Python boundary conditions.

    OpenFOAM relaxes the values on the patches as well, and takes the surface normal gradient on
    a patch with a fixed value from them. A Python patch would take it from the unrelaxed value.

    Example::

        relax(ctx, p)
    """
    field.relax()
    for patch in active_patches(context, str(field.name())):
        if return_type(patch.condition) is Value:
            i = patch.index(context.mesh)
            neofoam_bindings.set_patch(field, i, neofoam_bindings.patch_values(field, i), 0.0, 1.0)
