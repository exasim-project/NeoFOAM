# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the MULES controls and the alpha ddt off-centring decision table.

``read_alpha_controls`` re-reads ``system/fvSolution`` from the cwd on every
call and resolves ``alpha_name`` against the ``solvers`` sub-dict keys using
OpenFOAM's own regex dict-key matching (``found``/``subDict`` default to
``keyType::REGEX`` — see ``dictionary.H``), so the real damBreak
``"alpha.water.*"`` entry is found for ``alpha_name="alpha.water"``.

- The ``system/fvSolution`` of ``incompressibleVoF``'s damBreak template is the real
  interFoam damBreak fvSolution (``nAlphaCorr 2; nAlphaSubCycles 1; MULESCorr yes;``) —
  read as-is for the all-keys-present case and to prove the regex resolution.
- The other cases are copies of that template with entries set or removed by casebuild's
  ``patch`` (TEST_STYLE rule 3: vary content through the format's reader/writer).

``alpha_ddt_off_centring`` takes only the values a case would supply, so its
decision table needs no mesh. The live ``system/fvSchemes`` read is covered in
``test/solver/incompressibleVoF/models/alpha_advection/models/test_mules.py``.
"""

from pathlib import Path

import pytest
from solver.incompressibleVoF.dam_break import alpha_controls

from neofoam.algorithms.mules import AlphaControls, alpha_ddt_off_centring, read_alpha_controls
from neofoam.tooling.casebuild import Step, from_template, patch

_DAM_BREAK = Path(__file__).parents[2] / "solver" / "incompressibleVoF" / "cases" / "damBreak"


def _case_with(*edits: Step, tmp_path: Path) -> Path:
    """The damBreak template with *edits*, built in *tmp_path*."""
    pipeline = from_template(_DAM_BREAK)
    for edit in edits:
        pipeline = pipeline | edit
    return pipeline.build_at(tmp_path / "case").path


def test_read_alpha_controls_resolves_the_regex_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The keys the real file sets -> its values, not the defaults.

    ``alphaApplyPrevCorr`` is not one of them: the damBreak tutorial leaves it
    out, so it comes back at alphaControls.H's ``false``.
    """
    monkeypatch.chdir(_DAM_BREAK)

    assert read_alpha_controls("alpha.water") == AlphaControls(2, 1, True, False)


def test_read_alpha_controls_defaults_a_phase_without_a_solver_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``alpha.oil`` doesn't match the ``"alpha.water.*"`` regex key at all -> the
    'no solver dict' branch -> the documented defaults."""
    monkeypatch.chdir(_DAM_BREAK)

    assert read_alpha_controls("alpha.oil") == AlphaControls(1, 1, False, False)


@pytest.mark.parametrize(
    "entries_to_set, keys_to_remove, expected",
    [
        pytest.param({}, ["nAlphaCorr"], AlphaControls(1, 1, True, False), id="nAlphaCorr_absent"),
        pytest.param({}, ["MULESCorr"], AlphaControls(2, 1, False, False), id="MULESCorr_absent"),
        pytest.param(
            {},
            ["nAlphaCorr", "nAlphaSubCycles", "MULESCorr"],
            AlphaControls(1, 1, False, False),
            id="all_keys_absent",
        ),
        # The only key the tutorial never sets, so it is read rather than
        # defaulted only when a case adds it (floatingObject, DTCHull*).
        pytest.param(
            {"alphaApplyPrevCorr": True},
            [],
            AlphaControls(2, 1, True, True),
            id="alphaApplyPrevCorr_present",
        ),
        # DTCHull's explicit zero: no compression term to implement.
        pytest.param({"icAlpha": 0.0}, [], AlphaControls(2, 1, True, False), id="icAlpha_zero"),
    ],
)
def test_read_alpha_controls_falls_back_to_defaults_for_missing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entries_to_set: dict[str, bool],
    keys_to_remove: list[str],
    expected: AlphaControls,
) -> None:
    """Per-key defaulting: each key removed from a copy of the real
    ``"alpha.water.*"`` entry (casebuild's ``patch``) falls back to
    its documented default while the remaining, still-present keys keep the
    file's values."""
    removed = [f'solvers."alpha.water.*".{key}' for key in keys_to_remove]
    case = _case_with(
        alpha_controls(**entries_to_set),
        patch("system/fvSolution", remove=removed),
        tmp_path=tmp_path,
    )

    monkeypatch.chdir(case)
    assert read_alpha_controls("alpha.water") == expected


@pytest.mark.parametrize("word", ["y", "t", "on", "true"])
def test_read_alpha_controls_accepts_every_switch_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    """``MULESCorr`` is a ``Foam::Switch``: every spelling OpenFOAM accepts reads as on."""
    monkeypatch.chdir(_case_with(alpha_controls(MULESCorr=word), tmp_path=tmp_path))
    assert read_alpha_controls("alpha.water") == AlphaControls(2, 1, True, False)


@pytest.mark.parametrize("key", ["icAlpha", "scAlpha"])
def test_read_alpha_controls_rejects_compression_it_does_not_implement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """A nonzero isotropic or shear compression coefficient is an error, not ignored."""
    monkeypatch.chdir(_case_with(alpha_controls(**{key: 0.5}), tmp_path=tmp_path))

    with pytest.raises(NotImplementedError, match=key):
        read_alpha_controls("alpha.water")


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
