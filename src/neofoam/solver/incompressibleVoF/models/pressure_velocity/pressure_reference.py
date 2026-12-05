# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Closed-domain pressure reference for the VoF PIMPLE algorithm.

Reproduces the tail of interFoam's ``pEqn.H``, which pins the free pressure
level of a closed domain against ``pRefCell``/``pRefValue``.
"""

import pybFoam as pyf
from pybFoam import volScalarField


def update_absolute_pressure(
    p: volScalarField,
    p_rgh: volScalarField,
    rho: volScalarField,
    gh: volScalarField,
    *,
    ref_cell: int,
    ref_value: float,
    needs_reference: bool,
) -> None:
    """Rebuild ``p`` from ``p_rgh`` and, on a closed domain, fix its level.

    The tail of interFoam's ``pEqn.H``: ``p == p_rgh + rho*gh``, then — only when
    the domain is closed — shift ``p`` so ``p[ref_cell] == ref_value`` and
    re-level ``p_rgh`` from the shifted ``p``.
    """
    p.assign(p_rgh + rho * gh)
    if needs_reference:
        p.assign(p + (ref_value - pyf.getRefCellValue(p, ref_cell)))
        p_rgh.assign(p - rho * gh)


__all__: list[str] = [
    "update_absolute_pressure",
]
