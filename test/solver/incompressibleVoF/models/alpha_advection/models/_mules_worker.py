# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Run the VoF staged init in the case, then one MULES scenario on it.

Run as ``python _mules_worker.py <scenario>`` in the case directory; emits the scenario's
result through ``_worker.emit``. Each scenario runs in a process of its own on a real
initialised case. The pipeline is driven as production does it
(``create_init(case_dir)`` -> ``runner.argv`` -> ``runner.run()``), then
``alpha_advection`` is called directly with the context's own fields and models (the
``@mules.operation``/``@...FvSchemes.add``/``@...FvSolution.add`` decorators are
identity decorators: ``alpha_advection`` is still the plain function). The scenarios
differ only in what they record; each function's docstring says what and why.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

from _worker import emit, internal

from neofoam.algorithms.mules import OpenFOAMMulesOps, equation
from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.alpha_advection.models import mules


def _advect(ctx: Any, *, mixture: Any = None) -> None:
    """One ``alpha_advection`` call on the context's fields, with *mixture* if given."""
    fields = ctx.fields
    mules.alpha_advection(
        fields["alpha1"],
        fields["alpha2"],
        fields["phi"],
        fields["rhoPhi"],
        fields["rho"],
        fields["alphaPhiUn"],
        fields["alphaPhi10"],
        mixture or ctx.models["mixture"],
        ctx.models["alphaPhi1Corr0"],
    )


def _time_state(runtime: Any) -> dict[str, Any]:
    return {
        "time": runtime.value(),
        "deltaT": runtime.deltaTValue(),
        "timeIndex": runtime.timeIndex(),
    }


def alpha_phi_un(ctx: Any) -> dict[str, Any]:
    """``alphaPhiUn`` before and after one alpha solve.

    BUILD only zero-initialises and registers ``alphaPhiUn`` (``shared_field_build_steps``):
    it never solves, so ``conftest.py``'s fixture alone cannot show the "updated after an
    alpha solve" half of the spec.
    """
    result: dict[str, Any] = {
        "registered_name": ctx.fields["alphaPhiUn"].name(),
        "before": internal(ctx.fields["alphaPhiUn"]),
    }
    _advect(ctx)
    result["after"] = internal(ctx.fields["alphaPhiUn"])
    # Still the very same registered object: ``.assign`` in place, not a fresh
    # same-named field that would have deregistered the original.
    result["still_registered_name"] = ctx.fields["alphaPhiUn"].name()
    return result


def sub_cycle(ctx: Any) -> dict[str, Any]:
    """The ``Foam::Time`` state every alpha sub-cycle pass sees.

    ``neofoam.algorithms.mules.equation.alpha_eqn`` (one pass) is wrapped with a recorder:
    it is the one place per sub-step where the time-dependent boundary conditions are
    evaluated, so what it sees is exactly what a ``waveAlpha``/``waveVelocity`` patch would.
    """
    runtime = ctx.models["runtime"]
    runtime.increment()  # one real time step, as the solver's time loop does

    seen: list[dict[str, Any]] = []
    real_alpha_eqn = equation.alpha_eqn

    def recording_alpha_eqn(*args: Any, **kwargs: Any) -> Any:
        seen.append(_time_state(runtime))
        return real_alpha_eqn(*args, **kwargs)

    before = _time_state(runtime)
    equation.alpha_eqn = recording_alpha_eqn
    try:
        _advect(ctx)
    finally:
        equation.alpha_eqn = real_alpha_eqn
    return {"before": before, "sub_steps": seen, "after": _time_state(runtime)}


class _CorrectRecorder:
    """The real mixture, with every ``correct()`` call timestamped by deltaT."""

    def __init__(self, mixture: Any, runtime: Any) -> None:
        self._mixture = mixture
        self._runtime = runtime
        self.delta_t_at_each_correct: list[float] = []

    def correct(self) -> None:
        self.delta_t_at_each_correct.append(self._runtime.deltaTValue())
        self._mixture.correct()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mixture, name)


def mixture_correct(ctx: Any) -> dict[str, Any]:
    """Every ``mixture.correct()`` one alpha advection makes, and when.

    The context's own mixture is handed to ``alpha_advection`` behind a delegating proxy
    that logs ``Foam::Time``'s current ``deltaT`` on every ``correct()``. That one number
    says which side of the sub-cycle the call is on: inside, ``Time`` is sub-cycled and
    reads ``deltaT/nAlphaSubCycles``; after ``endSubCycle()`` it is back to the real time
    step.
    """
    runtime = ctx.models["runtime"]
    runtime.increment()  # one real time step, as the solver's time loop does
    mixture = _CorrectRecorder(ctx.models["mixture"], runtime)
    _advect(ctx, mixture=mixture)
    return {"delta_t_at_each_correct": mixture.delta_t_at_each_correct}


def _cache(slot: list[Optional[Any]]) -> Optional[list[float]]:
    return None if slot[0] is None else internal(slot[0])


def prev_corr(ctx: Any) -> dict[str, Any]:
    """The ``talphaPhi1Corr0`` compression-flux cache over three time steps.

    The whole point of the cache is that it survives *between* alpha passes. Three steps,
    not two: this case's first pass is Courant-limited to a zero correction, so a cached
    correction only becomes non-zero, and only starts changing anything, from the third.

    ``OpenFOAMMulesOps.implicit_upwind_predictor`` is wrapped so each
    pass's pure upwind flux is captured as well: it is the base ``alphaEqn.H:230`` measures
    the cached correction against, and the only way to check that identity from outside.
    """
    runtime = ctx.models["runtime"]
    slot = ctx.models["alphaPhi1Corr0"]

    upwind: list[list[float]] = []
    real_predictor = OpenFOAMMulesOps.implicit_upwind_predictor

    def recording_predictor(*args: Any, **kwargs: Any) -> Any:
        flux = real_predictor(*args, **kwargs)
        upwind.append(internal(flux))
        return flux

    OpenFOAMMulesOps.implicit_upwind_predictor = recording_predictor  # type: ignore[method-assign]
    passes: list[dict[str, Any]] = []
    try:
        for _ in range(3):
            runtime.increment()
            cache_before = _cache(slot)
            _advect(ctx)
            passes.append(
                {
                    "cache_before": cache_before,
                    "cache_after": _cache(slot),
                    "alphaPhi10": internal(ctx.fields["alphaPhi10"]),
                    "upwind": upwind[-1],
                }
            )
    finally:
        OpenFOAMMulesOps.implicit_upwind_predictor = real_predictor  # type: ignore[method-assign]
    return {"passes": passes}


def crank_nicolson(ctx: Any) -> dict[str, Any]:
    """The alpha off-centring a Crank-Nicolson case produces over two time steps.

    The off-centring depends on how far the run has advanced. ``alpha_advection`` is
    called on each step so the run is the one the solver would do; ``error`` is what it
    raises for a rejected scheme combination, before the coefficient is read here.
    """
    runtime = ctx.models["runtime"]
    alpha1 = ctx.fields["alpha1"]
    n_alpha_sub_cycles = mules.read_mules_alpha_controls(alpha1.name()).nAlphaSubCycles

    oc_coeffs: list[float] = []
    for _ in range(2):
        runtime.increment()
        try:
            _advect(ctx)
        except ValueError as err:
            return {"oc_coeffs": oc_coeffs, "error": str(err)}
        oc_coeffs.append(mules.read_alpha_ddt_off_centring(alpha1.mesh(), n_alpha_sub_cycles))
    return {"oc_coeffs": oc_coeffs, "error": None}


SCENARIOS = {
    scenario.__name__: scenario
    for scenario in (alpha_phi_un, sub_cycle, mixture_correct, prev_corr, crank_nicolson)
}


if __name__ == "__main__":
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    emit(SCENARIOS[sys.argv[1]](runner.run()))
