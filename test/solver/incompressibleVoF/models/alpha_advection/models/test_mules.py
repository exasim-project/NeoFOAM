# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the MULES controls, ``alphaPhiUn`` and the alpha ddt off-centring.

``read_alpha_controls`` re-reads ``system/fvSolution`` from the cwd on every
call and resolves ``alpha_name`` against the ``solvers`` sub-dict keys using
OpenFOAM's own regex dict-key matching (``found``/``subDict`` default to
``keyType::REGEX`` — see ``dictionary.H``), so the real damBreak
``"alpha.water.*"`` entry is found for ``alpha_name="alpha.water"``.

- ``cases/damBreak_mules/system/fvSolution`` is the real interFoam damBreak
  fvSolution (``nAlphaCorr 2; nAlphaSubCycles 1; MULESCorr yes;``) — used
  as-is for the all-keys-present case and to prove the regex resolution.
- The keys-absent cases are derived from that same real file at test time via
  pybFoam's own ``dictionary.read``/``remove``/``write`` (TEST_STYLE rule 3:
  vary content through the format's reader/writer, never text-patch a copy),
  mirroring ``test_selection.py``'s technique.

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

The off-centring is covered twice: ``alpha_ddt_off_centring``'s decision table
directly (it takes only the values a case would supply, so it needs no mesh),
and then ``read_alpha_ddt_off_centring`` on a real ``CrankNicolson 0.5``
``system/fvSchemes`` through ``crank_nicolson``, which is what pins
the ``system/fvSchemes`` read and the rejection to the code the solver actually
calls. What the off-centring then *does* to the solution is a different
question, answered against native interFoam in
``test/solver/incompressibleVoF/test_cranknicolson_alpha_ddt.py``.
"""

import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from _helpers import run as run_case
from pybFoam import dictionary

from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.alpha_advection.models import mules
from neofoam.solver.incompressibleVoF.models.alpha_advection.models.mules import (
    alpha_ddt_off_centring,
    read_alpha_controls,
)
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, empty, patch, write

from ....conftest import VOF_FOUR_CELL_CHANNEL, alpha_controls

#: The case variants this module runs, as casebuild steps on ``vofFourCellChannel/common``.
_SUB_CYCLE = empty() | alpha_controls(nAlphaSubCycles=3)
_CRANK_NICOLSON = empty() | patch("system/fvSchemes", {"ddtSchemes.default": "CrankNicolson 0.5"})
_CRANK_NICOLSON_SUB_CYCLE = _CRANK_NICOLSON | alpha_controls(nAlphaSubCycles=2)
_PREV_CORR = empty() | alpha_controls(alphaApplyPrevCorr=True)


_CASES = Path(__file__).parent.parent / "cases"


def test_read_alpha_controls_resolves_the_regex_key_and_defaults_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keys the real file sets -> its values, not the defaults.

    ``alphaApplyPrevCorr`` is not one of them: the damBreak tutorial leaves it
    out, so it comes back at alphaControls.H's ``false``. ``alpha.oil`` doesn't
    match the ``"alpha.water.*"`` regex key at all -> the 'no solver dict'
    branch -> the documented defaults.
    """
    monkeypatch.chdir(_CASES / "damBreak_mules")
    assert read_alpha_controls("alpha.water") == (2, 1, True, False)
    assert read_alpha_controls("alpha.oil") == (1, 1, False, False)


@pytest.mark.parametrize(
    "entries_to_set, keys_to_remove, expected",
    [
        pytest.param({}, ["nAlphaCorr"], (1, 1, True, False), id="nAlphaCorr_absent"),
        pytest.param({}, ["MULESCorr"], (2, 1, False, False), id="MULESCorr_absent"),
        pytest.param(
            {},
            ["nAlphaCorr", "nAlphaSubCycles", "MULESCorr"],
            (1, 1, False, False),
            id="all_keys_absent",
        ),
        # The only key the tutorial never sets, so it is read rather than
        # defaulted only when a case adds it (floatingObject, DTCHull*).
        pytest.param(
            {"alphaApplyPrevCorr": True}, [], (2, 1, True, True), id="alphaApplyPrevCorr_present"
        ),
    ],
)
def test_read_alpha_controls_falls_back_to_defaults_for_missing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entries_to_set: dict[str, bool],
    keys_to_remove: list[str],
    expected: tuple[int, int, bool, bool],
) -> None:
    """Per-key defaulting: each key removed from a copy of the real
    ``"alpha.water.*"`` entry (via pybFoam's own reader/writer) falls back to
    its documented default while the remaining, still-present keys keep the
    file's values."""
    shutil.copytree(_CASES / "damBreak_mules", tmp_path, dirs_exist_ok=True)
    fv_solution_path = tmp_path / "system" / "fvSolution"

    fv_solution = dictionary.read(str(fv_solution_path))
    alpha_dict = fv_solution.subDict("solvers").subDict("alpha.water")
    for key, value in entries_to_set.items():
        alpha_dict.set(key, value)
    for key in keys_to_remove:
        alpha_dict.remove(key)
    fv_solution.write(str(fv_solution_path))

    monkeypatch.chdir(tmp_path)
    assert read_alpha_controls("alpha.water") == expected


@pytest.mark.parametrize("word", ["y", "t", "on", "true"])
def test_read_alpha_controls_accepts_every_switch_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    """``MULESCorr`` is a ``Foam::Switch``: every spelling OpenFOAM accepts reads as on."""
    case = (
        empty()
        | write(
            "system/fvSolution",
            {"solvers": {'"alpha.water.*"': {"nAlphaCorr": 2, "MULESCorr": word}}},
        )
    ).build_at(tmp_path / "case")
    text = (case.path / "system" / "fvSolution").read_text()
    assert re.search(rf"\bMULESCorr\s+{word}\s*;", text)

    monkeypatch.chdir(case.path)
    assert read_alpha_controls("alpha.water") == (2, 1, True, False)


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

    ``mules.alpha_eqn`` is wrapped with a recorder: it is the one place per sub-step where
    the time-dependent boundary conditions are evaluated, so what it sees is exactly what a
    ``waveAlpha``/``waveVelocity`` patch would.
    """
    runtime = ctx.models["runtime"]
    runtime.increment()  # one real time step, as the solver's time loop does

    seen: list[dict[str, Any]] = []
    real_alpha_eqn = mules.alpha_eqn

    def recording_alpha_eqn(*args: Any, **kwargs: Any) -> Any:
        seen.append(_time_state(runtime))
        return real_alpha_eqn(*args, **kwargs)

    before = _time_state(runtime)
    mules.alpha_eqn = recording_alpha_eqn
    try:
        _advect(ctx)
    finally:
        mules.alpha_eqn = real_alpha_eqn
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

    ``mules_implicit_predictor`` is wrapped so each pass's pure upwind flux is captured as
    well: it is the base ``alphaEqn.H:230`` measures the cached correction against, and the
    only way to check that identity from outside.
    """
    runtime = ctx.models["runtime"]
    slot = ctx.models["alphaPhi1Corr0"]

    upwind: list[list[float]] = []
    real_predictor = mules.mules_implicit_predictor

    def recording_predictor(*args: Any, **kwargs: Any) -> Any:
        flux = real_predictor(*args, **kwargs)
        upwind.append(internal(flux))
        return flux

    mules.mules_implicit_predictor = recording_predictor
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
        mules.mules_implicit_predictor = real_predictor
    return {"passes": passes}


def crank_nicolson(ctx: Any) -> dict[str, Any]:
    """The alpha off-centring a Crank-Nicolson case produces over two time steps.

    The off-centring depends on how far the run has advanced. ``alpha_advection`` is
    called on each step so the run is the one the solver would do; a rejected scheme
    combination surfaces as ``error`` instead of a second ``oc_coeff`` entry.
    """
    runtime = ctx.models["runtime"]
    alpha1 = ctx.fields["alpha1"]
    _, n_alpha_sub_cycles, _, _ = mules.read_alpha_controls(alpha1.name())

    oc_coeffs: list[float] = []
    for _ in range(2):
        runtime.increment()
        try:
            oc_coeffs.append(mules.read_alpha_ddt_off_centring(alpha1.mesh(), n_alpha_sub_cycles))
            _advect(ctx)
        except ValueError as err:
            return {"oc_coeffs": oc_coeffs, "error": str(err)}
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


def test_the_cached_correction_changes_the_flux_once_it_is_non_zero(
    prev_corr_runs: dict[str, list[dict]],
) -> None:
    """The behavioural statement of the whole cache, on this case's own timeline.

    Passes 1 and 2 must agree with the flag off: pass 1 has nothing cached, and
    what it caches is exactly zero (this case's Courant number limits the whole
    compression correction away on the first step). Pass 3 is the first one
    seeded with a non-zero correction, and it moves the flux the momentum
    equation is then fed.
    """
    off, on = prev_corr_runs["off"], prev_corr_runs["on"]
    assert on[0]["cache_after"] == [0.0, 0.0, 0.0]
    for step_on, step_off in zip(on[:2], off[:2]):
        assert step_on["alphaPhi10"] == pytest.approx(step_off["alphaPhi10"], rel=1e-12)
    assert on[2]["alphaPhi10"] != off[2]["alphaPhi10"]


# --- alphaEqn.H: the ddt(alpha) off-centring coefficient ------------------


@pytest.mark.parametrize(
    "scheme_name, scheme_coefficient, n_alpha_sub_cycles, after_first_time_step, expected",
    [
        pytest.param("Euler", 0.0, 1, True, 0.0, id="Euler"),
        pytest.param("localEuler", 0.0, 1, True, 0.0, id="localEuler"),
        # An Euler ddt(alpha) is never off-centred, so sub-cycling it is fine.
        pytest.param("Euler", 0.0, 4, True, 0.0, id="Euler_sub_cycled"),
        pytest.param("CrankNicolson", 0.5, 1, True, 0.5, id="CrankNicolson"),
        pytest.param("CrankNicolson", 0.9, 1, True, 0.9, id="CrankNicolson_0_9"),
        # No old-time alpha flux to off-centre against yet.
        pytest.param("CrankNicolson", 0.5, 1, False, 0.0, id="CrankNicolson_first_step"),
    ],
)
def test_alpha_ddt_off_centring_of_a_supported_scheme(
    scheme_name: str,
    scheme_coefficient: float,
    n_alpha_sub_cycles: int,
    after_first_time_step: bool,
    expected: float,
) -> None:
    """ocCoeff is the scheme's coefficient only once Crank-Nicolson has started."""
    assert (
        alpha_ddt_off_centring(
            scheme_name, scheme_coefficient, n_alpha_sub_cycles, after_first_time_step
        )
        == expected
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        # The combination interFoam calls a FatalError, not something to approximate.
        pytest.param(
            ("CrankNicolson", 0.5, 2, True), "Sub-cycling is not supported", id="sub_cycled_CN"
        ),
        # ``backward`` parses and runs elsewhere, but MULES has no branch for it.
        pytest.param(
            ("backward", 0.0, 1, True), "only Euler and CrankNicolson", id="unsupported_scheme"
        ),
    ],
)
def test_alpha_ddt_off_centring_rejects_what_mules_has_no_branch_for(
    arguments: tuple[str, float, int, bool], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        alpha_ddt_off_centring(*arguments)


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
