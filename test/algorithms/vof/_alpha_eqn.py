# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The time steps both workers' ``alpha_eqn`` takes, on the backend's own ops and fields."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from neofoam.algorithms.mules import (
    AlphaFields,
    MulesAlphaControls,
    MulesOps,
    VolumetricFlux,
    read_mules_alpha_controls,
    sub_cycled_alpha_eqn,
)

N_STEPS = 3


@dataclass(frozen=True)
class AlphaRun:
    """One backend's alpha equation; ``phi`` starts as ``phi0``.

    ``second_flux`` is ``phi/phi0`` in the second of a step's two alpha solves, as two outer
    correctors change it: that solve starts from the old-time alpha again, and phiCN blends both.
    """

    runtime: Any
    ops: MulesOps
    fields: AlphaFields
    phi: Any
    phi0: Any
    second_flux: float


def controls_of(field: str, settings: dict[str, Any]) -> MulesAlphaControls:
    """The case's controls of *field* with *settings* on top."""
    case = read_mules_alpha_controls(field).model_dump()
    return MulesAlphaControls.model_validate(case | settings)


def _step_flux(step: int) -> float:
    """``phi/phi0`` at the start of a step: a new one each time, so an old phi is noticed."""
    return 1.0 + 0.25 * step


def advance(
    run: AlphaRun,
    controls: MulesAlphaControls,
    oc_coeff: float,
    values: Callable[[Any], np.ndarray],
) -> np.ndarray:
    """Advance alpha; return the ``alphaPhi10`` of the last solve, averaged over its sub-cycles."""
    for step in range(N_STEPS):
        run.runtime.increment()
        for factor in (_step_flux(step), run.second_flux):
            run.phi.assign(run.phi0 * factor)
            sub_fluxes: list[np.ndarray] = []
            flux = VolumetricFlux(run.phi, run.ops.crank_nicolson_flux(run.phi, oc_coeff))
            sub_cycled_alpha_eqn(
                run.ops,
                run.fields,
                flux,
                controls,
                lambda fraction, alpha_phi10: sub_fluxes.append(fraction * values(alpha_phi10)),
            )
        # NeoNMulesOps takes phi's old time at its first use in a step, OpenFOAM at its first write
        run.phi.assign(run.phi0 * _step_flux(step + 1))
    # one step back to time 0, where the next op reads its fields
    run.runtime.setDeltaT(-run.runtime.value(), False)
    run.runtime.increment()
    return np.sum(sub_fluxes, axis=0)
