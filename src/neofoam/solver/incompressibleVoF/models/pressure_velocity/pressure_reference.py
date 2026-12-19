# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Closed-domain pressure reference for the VoF PIMPLE algorithm.

Reproduces the tail of interFoam's ``pEqn.H``, which pins the free pressure
level of a closed domain against ``pRefCell``/``pRefValue``.
"""

import pybFoam as pyf
from pybFoam import volScalarField

from neofoam.algorithms.pressure_reference import PressureReference


def update_absolute_pressure(
    p: volScalarField,
    p_rgh: volScalarField,
    rho: volScalarField,
    gh: volScalarField,
    reference: PressureReference,
) -> None:
    """Rebuild ``p`` from ``p_rgh`` and, on a closed domain, fix its level.

    The tail of interFoam's ``pEqn.H``: ``p == p_rgh + rho*gh``, then — only when
    the domain is closed — shift ``p`` to the reference value at the reference cell and
    re-level ``p_rgh`` from the shifted ``p``.
    """
    p.assign(p_rgh + rho * gh)
    if reference.needs_ref:
        p.assign(p + (reference.value - pyf.getRefCellValue(p, reference.cell)))
        p_rgh.assign(p - rho * gh)


__all__: list[str] = [
    "update_absolute_pressure",
]
