# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for MULES ``alphaPhiUn``, sub-cycling, the flux cache and the off-centring read.

The controls and the off-centring decision table are unit-tested with their code
in ``test/algorithms/mules/test_controls.py``.

The ``alphaPhiUn`` tests exercise ``cases/vof_four_cell_channel/common``'s executed pipeline
plus one live ``alpha_advection`` call, through ``alpha_phi_un``.

The sub-cycle tests do the same with ``nAlphaSubCycles 3`` written into the case
(the package conftest's ``alpha_controls`` step) through ``sub_cycle``,
and assert on the ``Foam::Time`` state each sub-step is solved at — the thing
``alphaEqnSubCycle.H`` actually manipulates, and what every time-dependent
boundary condition reads.

The ``mixture.correct()`` test runs both cases through
``mixture_correct``, which logs ``Foam::Time``'s ``deltaT`` on each
call: inside the sub-cycle that is ``deltaT/nAlphaSubCycles``, after it the real
time step, so the log shows both how many corrections happen and on which side
of ``alphaEqnSubCycle.H`` each one falls.

The ``alphaApplyPrevCorr`` tests run the base case over three time steps through
``prev_corr``, with and without that one entry written into
``system/fvSolution``, and assert on the ``talphaPhi1Corr0`` slot itself —
whether it carries anything, and whether what it carries is
``alphaPhi10 - talphaPhi1UD`` as ``alphaEqn.H:230`` defines it. What the seeded
correction then *does* to the solution is the ``alphaApplyPrevCorr_on`` entry of
``test/solver/incompressibleVoF/test_mules_regimes.py``, against native interFoam.

The off-centring runs ``read_alpha_ddt_off_centring`` on a real ``CrankNicolson 0.5``
``system/fvSchemes`` through ``crank_nicolson``, which is what pins
the ``system/fvSchemes`` read and the rejection to the code the solver actually
calls. What the off-centring then *does* to the solution is a different
question, answered against native interFoam in
``test/solver/incompressibleVoF/test_cranknicolson_alpha_ddt.py``.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from _helpers import run as run_case

from neofoam.algorithms.mules import OpenFOAMMulesOps, equation
from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.alpha_advection.models import mules
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, empty, patch

from ....conftest import VOF_FOUR_CELL_CHANNEL, alpha_controls

#: The case variants this module runs, as casebuild steps on ``vofFourCellChannel/common``.
_SUB_CYCLE = empty() | alpha_controls(nAlphaSubCycles=3)
_CRANK_NICOLSON = empty() | patch("system/fvSchemes", {"ddtSchemes.default": "CrankNicolson 0.5"})
_CRANK_NICOLSON_SUB_CYCLE = _CRANK_NICOLSON | alpha_controls(nAlphaSubCycles=2)
_PREV_CORR = empty() | alpha_controls(alphaApplyPrevCorr=True)


def internal(field: Any | None) -> list[Any] | None:
    if field is None:
        return None
    values: list[Any] = np.asarray(field.internalField()).tolist()
    return values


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

    ``equation.alpha_eqn`` (one pass) is wrapped with a recorder: it is the one place per
    sub-step where the time-dependent boundary conditions are evaluated, so what it sees is
    exactly what a ``waveAlpha``/``waveVelocity`` patch would.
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

    ``OpenFOAMMulesOps.implicit_upwind_predictor`` is wrapped so each pass's pure upwind
    flux is captured as well: it is the base ``alphaEqn.H:230`` measures the cached
    correction against, and the only way to check that identity from outside.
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


def sample_mules(*, sample: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    return sample(runner.run())


@pytest.fixture(scope="module")
def alpha_phi_un_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the VoF pipeline on the base case and one ``alpha_advection`` call."""
    case = (
        (VOF_FOUR_CELL_CHANNEL | block_mesh())
        .build_at(tmp_path_factory.mktemp("vofFourCellChannel_alphaPhiUn") / "case")
        .path
    )
    return run_case(CaseDir(case), sample_mules, sample=alpha_phi_un)


def test_alpha_phi_un_is_filled_in_place_by_the_alpha_solve(
    alpha_phi_un_run: dict,
) -> None:
    """It is built zero, registered under its final name, and MULES fills it.

    ``still_registered_name`` proves the fix: a fresh same-named field would
    have self-deregistered from the objectRegistry (the ``failed lookup of
    alphaPhiUn`` bug); the solve must assign into the persistent one instead.
    The filled value is not just "changed" — on vofFourCellChannel's real
    rho1=1000/rho2=1/g=(0 -9.81 0) damBreak setup it is a fixed, hand-verified
    number.
    """
    assert alpha_phi_un_run["registered_name"] == "alphaPhiUn"
    assert alpha_phi_un_run["before"] == [0.0, 0.0, 0.0]
    assert alpha_phi_un_run["after"] == pytest.approx(
        [0.6223526056240543, 1.5471535801518843, 1.7421947126197908]
    )
    assert alpha_phi_un_run["still_registered_name"] == "alphaPhiUn"


# --- alphaEqnSubCycle.H: the sub-cycle runs on a real Foam::Time -----------
#
# ``nAlphaSubCycles 3`` on the base case (deltaT 0.25, adjustTimeStep off), so
# the expected sub-times are exact thirds of one step and can be written down.


@pytest.fixture(scope="module")
def sub_cycle_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One ``alpha_advection`` call on a 3-sub-cycle case; the Time state it saw."""
    case = (
        (VOF_FOUR_CELL_CHANNEL | _SUB_CYCLE | block_mesh())
        .build_at(tmp_path_factory.mktemp("vofFourCellChannelSubCycle") / "case")
        .path
    )
    return run_case(CaseDir(case), sample_mules, sample=sub_cycle)


def test_the_sub_cycle_advances_a_real_foam_time_once_per_sub_step(
    sub_cycle_run: dict,
) -> None:
    """Time, deltaT and time index all move per sub-step, and are put back after.

    The defect this replaces scaled the flux instead and left Time frozen, so
    every sub-step saw the same end-of-step time — and a time-driven patch
    field fired once per step instead of once per sub-step. A fresh time index
    per sub-step is what makes fvPatchField::updateCoeffs() re-evaluate
    (Foam::Time::subCycle scales the index by nSubCycles first), and
    endSubCycle() restores all three so the momentum/pressure stage after the
    alpha solve runs on the real time step.
    """
    steps = sub_cycle_run["sub_steps"]
    assert [step["time"] for step in steps] == pytest.approx([0.25 / 3, 0.5 / 3, 0.25])
    assert [step["deltaT"] for step in steps] == pytest.approx([0.25 / 3] * 3)
    assert [step["timeIndex"] for step in steps] == [1, 2, 3]
    assert sub_cycle_run["after"] == pytest.approx(sub_cycle_run["before"], rel=1e-12)


# --- interFoam.C:154: one more mixture.correct() after the alpha block -----


@pytest.mark.parametrize(
    "variant, expected_delta_t_at_each_correct",
    [
        # Both cases run nAlphaCorr 2 with MULESCorr on, so one alpha_eqn pass
        # corrects the mixture three times (the implicit-upwind predictor plus
        # the two correctors); the trailing entry at the *undivided* deltaT is
        # interFoam.C:154, issued once for the whole alpha block.
        pytest.param(empty(), [0.25] * 3 + [0.25], id="nAlphaSubCycles_1"),
        pytest.param(_SUB_CYCLE, [0.25 / 3] * 9 + [0.25], id="nAlphaSubCycles_3"),
    ],
)
def test_the_mixture_is_corrected_once_more_after_the_alpha_block(
    tmp_path: Path,
    variant: Pipeline,
    expected_delta_t_at_each_correct: list[float],
) -> None:
    """interFoam calls ``mixture.correct()`` once after ``alphaEqnSubCycle.H``.

    Idempotent for these two cases — ``interfaceProperties::correct()`` is a pure
    function of alpha1 without an ``alphaContactAngle`` patch, which is why the
    omission was invisible in the field values — so the call is counted rather
    than measured. It is not once *per* sub-cycle: nine inner corrections at
    ``deltaT/3``, then a single one back on the real time step.
    """
    case = (VOF_FOUR_CELL_CHANNEL | variant | block_mesh()).build_at(tmp_path / "case").path
    run = run_case(CaseDir(case), sample_mules, sample=mixture_correct)

    assert run["delta_t_at_each_correct"] == pytest.approx(expected_delta_t_at_each_correct)


# --- alphaEqn.H:133-150 and 228-236: the alphaApplyPrevCorr flux cache -----


@pytest.fixture(scope="module")
def prev_corr_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[dict]]:
    """The base case with and without ``alphaApplyPrevCorr``, three time steps each.

    The ``on`` run is the ``off`` one plus that single fvSolution entry, so the
    pair provably differs in it and nothing else.
    """
    runs: dict[str, list[dict]] = {}
    for label, variant in (("off", empty()), ("on", _PREV_CORR)):
        case = (
            (VOF_FOUR_CELL_CHANNEL | variant | block_mesh())
            .build_at(tmp_path_factory.mktemp(f"vofFourCellChannelPrevCorr_{label}") / "case")
            .path
        )
        runs[label] = run_case(CaseDir(case), sample_mules, sample=prev_corr)["passes"]
    return runs


def test_the_compression_flux_cache_stays_empty_without_alphaApplyPrevCorr(
    prev_corr_runs: dict[str, list[dict]],
) -> None:
    # alphaEqn.H:233-236 — the ``else`` branch clears the cache on every pass, so
    # a case that never asks for it can never be seeded by it.
    assert [step["cache_after"] for step in prev_corr_runs["off"]] == [None, None, None]


def test_the_cache_is_seeded_from_the_previous_pass_with_the_correction_it_applied(
    prev_corr_runs: dict[str, list[dict]],
) -> None:
    """alphaEqn.H:133 and :230, the two halves of the cache's contract.

    ``alphaApplyPrevCorr && talphaPhi1Corr0.valid()``: there is nothing to apply
    until a pass has filled the slot, and what each pass applies is exactly what
    the pass before it left there. What it left is
    ``talphaPhi1Corr0 = alphaPhi10 - talphaPhi1Corr0`` — checked as the identity
    native writes it (against the pass's own upwind predictor flux) rather than
    against recorded numbers, so it pins the meaning of the cache and not just
    its value.
    """
    passes = prev_corr_runs["on"]
    assert passes[0]["cache_before"] is None
    assert all(step["cache_after"] is not None for step in passes)
    for before, after in zip(passes[1:], passes[:-1]):
        assert before["cache_before"] == pytest.approx(after["cache_after"], rel=1e-12)
    for index, step in enumerate(passes):
        expected = [
            alpha_phi10 - upwind
            for alpha_phi10, upwind in zip(step["alphaPhi10"], step["upwind"])  # type: ignore[call-overload]
        ]
        assert step["cache_after"] == pytest.approx(expected), f"pass {index}"


# --- alphaEqn.H: the ddt(alpha) off-centring coefficient ------------------


@pytest.fixture(scope="module")
def crank_nicolson_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Two time steps under ``CrankNicolson 0.5``; the ocCoeff each one read."""
    case = (
        (VOF_FOUR_CELL_CHANNEL | _CRANK_NICOLSON | block_mesh())
        .build_at(tmp_path_factory.mktemp("vofFourCellChannelCrankNicolson") / "case")
        .path
    )
    return run_case(CaseDir(case), sample_mules, sample=crank_nicolson)


def test_the_first_time_step_of_a_crank_nicolson_run_is_off_centred_as_euler(
    crank_nicolson_run: dict,
) -> None:
    # ``CrankNicolson 0.5`` in the case's fvSchemes, but the alpha flux it would
    # off-centre against does not exist until a step has been taken — and a
    # single alpha sub-cycle is not itself a reason to reject the run.
    assert crank_nicolson_run["oc_coeffs"] == [0.0, 0.5]
    assert crank_nicolson_run["error"] is None


def test_alpha_advection_rejects_sub_cycling_a_crank_nicolson_case(
    tmp_path: Path,
) -> None:
    """The rejection reaches the solve, not just the helper it is written in.

    The same case with ``nAlphaSubCycles 2``; the very first alpha solve must
    refuse it rather than silently integrate the sub-steps as Euler (which is
    what makes the combination look like it works).
    """
    pipeline = VOF_FOUR_CELL_CHANNEL | _CRANK_NICOLSON_SUB_CYCLE | block_mesh()
    case = pipeline.build_at(tmp_path / "case").path
    run = run_case(CaseDir(case), sample_mules, sample=crank_nicolson)

    assert run["oc_coeffs"] == []
    assert "Sub-cycling is not supported" in run["error"]
