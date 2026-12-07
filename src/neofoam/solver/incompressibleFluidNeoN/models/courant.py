# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NOTE: no `from __future__ import annotations` — keep annotations live so the
# contribution's `phi` / `deltaT` / config params resolve by name.

"""courant — the CFL deltaT limit as a timeStepConstraint contribution (NeoN).

NeoN flavor of the pybFoam solver's ``courant`` model: the contributions
inject the live NeoN ``phi`` surface field and compute the classic CFL
limit ``deltaT * maxCo / Co`` from ``nn.compute_co_num`` — one for
``setDeltaT.H``'s per-step limit, one for ``setInitialDeltaT.H``'s undamped
first-step limit. Together with the ``RunTimeSync`` loop backend this
replaces the legacy ``nfb.sync_run_times`` CFL-adjust half (the
``SolutionLoop`` growth cap of 1.2 matches OpenFOAM's ``setDeltaT.H``).

The model registers with the NeoN family (so it is discoverable case-free) and
the contribution is bound to the model via
``@courant.contributes(timeStepConstraint)`` — it participates iff the model is
active for the case (``adjustTimeStep`` + ``maxCo`` in ``controlDict``).
"""

from pathlib import Path

import neon._neon as nn  # NeoN Python bindings
from pydantic import Field

from neofoam.algorithms.solution_loop.config import AdjustTimeStepConfig
from neofoam.algorithms.solution_loop.interfaces import (
    VGREAT,
    initialTimeStepConstraint,
    timeStepConstraint,
)
from neofoam.io import OF, BaseConfig, IOStrategy

from .incompressibleFluidNeoNModel import Model, incompressibleFluidNeoNModel

SMALL = 1e-15


@IOStrategy(OF("system/controlDict"))
class CourantConfig(BaseConfig):
    """The CFL ceiling read from ``system/controlDict``."""

    maxCo: float = Field(gt=0.0)


courant = (
    Model("courant")
    .register_with(incompressibleFluidNeoNModel)
    .labeled("Adaptive time step (Courant)")
)
courant.config(CourantConfig)


@courant.detect
def detect_model(case_dir: Path, mesh_region: str = "region0") -> bool:
    """Active iff ``system/controlDict`` enables adaptive stepping with a ``maxCo``.

    OpenFOAM only honours ``maxCo`` when ``adjustTimeStep`` is on; mirror that so a
    fixed-step case (``adjustTimeStep no``) keeps a fixed step. Every mesh region
    reads the case's ``controlDict``.
    """
    control_dict = case_dir / "system" / "controlDict"
    if not control_dict.is_file():
        return False
    step = AdjustTimeStepConfig.load(case_dir=case_dir)
    return step.adjustTimeStep and step.maxCo is not None


@courant.contributes(timeStepConstraint)
def courant_limit(phi: nn.ScalarSurfaceField, deltaT: float, cfg: CourantConfig) -> float:
    """Largest deltaT the CFL condition permits on the live NeoN ``phi``.

    ``SMALL`` is ``setDeltaT.H``'s denominator epsilon, never a cut-off: a
    quiescent start (``Co == 0``) grows by the loop's 1.2 cap instead of
    freezing.
    """
    max_co, _mean_co = nn.compute_co_num(phi, float(deltaT))
    co = float(max_co)
    return cfg.maxCo / (co + SMALL) * float(deltaT)


@courant.contributes(initialTimeStepConstraint)
def courant_initial_limit(phi: nn.ScalarSurfaceField, deltaT: float, cfg: CourantConfig) -> float:
    """The undamped first-step CFL limit of ``setInitialDeltaT.H`` (NeoN ``phi``).

    Gated on ``Co > SMALL`` like that file, so a quiescent flow yields no opinion
    and the initial pass is skipped entirely.
    """
    max_co, _mean_co = nn.compute_co_num(phi, float(deltaT))
    co = float(max_co)
    if co <= SMALL:
        return VGREAT
    return cfg.maxCo * float(deltaT) / co
