# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The typed MULES controls of an alpha solver dict, and the off-centring of ``ddt(alpha)``.

The case is the ``system/fvSolution`` of ``incompressibleVoF``'s damBreak template, interFoam's
damBreak, whose alpha dict is the regex key ``"alpha.water.*"`` (``nAlphaCorr 2``,
``nAlphaSubCycles 1``, ``cAlpha 1``, ``MULESCorr yes``, ``nLimiterIter 5``), so reading
``alpha.water`` proves OpenFOAM's key selection. Each variant sets or removes entries of a
copy with casebuild's ``patch``. The expected values are OpenFOAM's:
``alphaControls.H`` requires ``nAlphaCorr`` and ``nAlphaSubCycles``, ``interfaceProperties``
requires ``cAlpha``, ``MULESTemplates.C`` defaults ``boundaryExtremaCoeff`` to ``extremaCoeff``,
and the rest default to 0, ``no`` or MULES' ``nLimiterIter 3``. The declared
``MulesAlphaControlsConfig`` loads the same regex key and starts the case wizard.

``alpha_ddt_off_centring`` takes the values a case would supply, so its decision table needs no
mesh; ``test_mules.py`` of ``incompressibleVoF`` covers the live ``system/fvSchemes`` read.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError
from solver.incompressibleVoF.dam_break import alpha_controls

from neofoam.algorithms.mules import (
    MulesAlphaControlsConfig,
    alpha_ddt_off_centring,
    read_mules_alpha_controls,
)
from neofoam.tooling.casebuild import Pipeline, Step, empty, from_template, patch

_DAM_BREAK = Path(__file__).parents[2] / "solver" / "incompressibleVoF" / "cases" / "damBreak"
_ALPHA = 'solvers."alpha.water.*"'


def _without(*keys: str) -> Step:
    """Remove *keys* from the ``"alpha.water.*"`` solver dict."""
    return patch("system/fvSolution", remove=[f"{_ALPHA}.{key}" for key in keys])


# Every key damBreak sets, or leaves at its default.
_DAMBREAK = {
    "nAlphaCorr": 2,
    "nAlphaSubCycles": 1,
    "cAlpha": 1.0,
    "MULESCorr": True,
    "alphaApplyPrevCorr": False,
    "nLimiterIter": 5,
    "extremaCoeff": 0.0,
    "boundaryExtremaCoeff": 0.0,
    "nAlphaSmoothCurvature": 0,
}

#: The edits, and the values in which the controls then differ from damBreak's.
ACCEPTED: dict[str, tuple[Pipeline | Step, dict[str, float]]] = {
    "damBreak": (empty(), {}),
    "defaults": (_without("MULESCorr", "nLimiterIter"), {"MULESCorr": False, "nLimiterIter": 3}),
    "alphaApplyPrevCorr": (alpha_controls(alphaApplyPrevCorr="yes"), {"alphaApplyPrevCorr": True}),
    # DTCHull's explicit zero: no compression term to implement.
    "icAlpha_zero": (alpha_controls(icAlpha=0), {}),
    "boundaryExtremaCoeff_from_extremaCoeff": (
        alpha_controls(extremaCoeff=0.5),
        {"extremaCoeff": 0.5, "boundaryExtremaCoeff": 0.5},
    ),
    "boundaryExtremaCoeff_set": (
        alpha_controls(extremaCoeff=0.5, boundaryExtremaCoeff=0.2),
        {"extremaCoeff": 0.5, "boundaryExtremaCoeff": 0.2},
    ),
    "nAlphaSmoothCurvature": (
        alpha_controls(nAlphaSmoothCurvature=2),
        {"nAlphaSmoothCurvature": 2},
    ),
    # MULESCorr is a Foam::Switch: every spelling OpenFOAM accepts reads as on.
    **{f"MULESCorr_{on}": (alpha_controls(MULESCorr=on), {}) for on in ("y", "t", "on", "true")},
}

#: The edits, the phase read, and the error, which names the entry.
REFUSED: dict[str, tuple[Pipeline | Step, str, type[Exception], str]] = {
    "nAlphaCorr_missing": (_without("nAlphaCorr"), "alpha.water", ValueError, "nAlphaCorr"),
    "nAlphaSubCycles_missing": (
        _without("nAlphaSubCycles"),
        "alpha.water",
        ValueError,
        "nAlphaSubCycles",
    ),
    "nAlphaSubCycles_zero": (
        alpha_controls(nAlphaSubCycles=0),
        "alpha.water",
        ValueError,
        "nAlphaSubCycles",
    ),
    "cAlpha_missing": (_without("cAlpha"), "alpha.water", ValueError, "cAlpha"),
    "alpha_dict_missing": (
        patch("system/fvSolution", remove=[_ALPHA]),
        "alpha.water",
        KeyError,
        "alpha.water",
    ),
    # "alpha.water.*" does not answer for another phase.
    "other_phase": (empty(), "alpha.oil", KeyError, "alpha.oil"),
    # alphaEqn.H's isotropic and shear compression, which the alpha equation does not implement.
    "icAlpha": (alpha_controls(icAlpha=0.5), "alpha.water", ValueError, "icAlpha"),
    "scAlpha": (alpha_controls(scAlpha=0.5), "alpha.water", ValueError, "scAlpha"),
}


def _case_with(edits: Pipeline | Step, tmp_path: Path) -> Path:
    return (from_template(_DAM_BREAK) | edits).build_at(tmp_path / "case").path


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_read_mules_alpha_controls_returns_the_case_controls(name: str, tmp_path: Path) -> None:
    edits, changed = ACCEPTED[name]
    case = _case_with(edits, tmp_path)

    controls = read_mules_alpha_controls("alpha.water", case)

    assert {key: getattr(controls, key) for key in _DAMBREAK} == {**_DAMBREAK, **changed}


@pytest.mark.parametrize("name", list(REFUSED))
def test_read_mules_alpha_controls_refuses_an_unusable_dict(name: str, tmp_path: Path) -> None:
    edits, phase, error, entry = REFUSED[name]
    case = _case_with(edits, tmp_path)

    with pytest.raises(error, match=entry):
        read_mules_alpha_controls(phase, case)


def test_declared_controls_load_from_the_regex_key() -> None:
    controls = MulesAlphaControlsConfig.load(case_dir=_DAM_BREAK).alpha_water

    assert (controls.nAlphaCorr, controls.cAlpha, controls.nLimiterIter) == (2, 1.0, 5)


@pytest.mark.parametrize("limit", [{"nAlphaSubCycles": 0}, {"icAlpha": 0.5}, {"scAlpha": 0.5}])
def test_declared_controls_refuse_what_a_run_refuses(limit: dict[str, float]) -> None:
    """The case wizard and the MCP validate with the config alone, without the run's reader."""
    controls = {"nAlphaCorr": 1, "nAlphaSubCycles": 1, "cAlpha": 1.0} | limit

    with pytest.raises(ValidationError, match=next(iter(limit))):
        MulesAlphaControlsConfig.model_validate({"alpha.water": controls})


def test_declared_controls_starter_is_a_valid_dict() -> None:
    starter = MulesAlphaControlsConfig.model_validate(MulesAlphaControlsConfig.form_defaults())

    controls = starter.alpha_water
    assert (controls.nAlphaCorr, controls.nAlphaSubCycles) == (1, 1)
    assert (controls.MULESCorr, controls.alphaApplyPrevCorr) == (False, False)


def test_declared_controls_validate_their_own_dump() -> None:
    """The MCP's load_case dumps the field by name and save_case validates that dump."""
    loaded = MulesAlphaControlsConfig.load(case_dir=_DAM_BREAK)

    revalidated = MulesAlphaControlsConfig.model_validate(loaded.model_dump())

    assert revalidated == loaded


# alpha_ddt_off_centring's scheme name and coefficient, nAlphaSubCycles, and whether the first
# time step is over.
@pytest.mark.parametrize(
    "arguments, expected",
    [
        pytest.param(("Euler", 0.0, 1, True), 0.0, id="Euler"),
        pytest.param(("localEuler", 0.0, 1, True), 0.0, id="localEuler"),
        # An Euler ddt(alpha) is never off-centred, so sub-cycling it is fine.
        pytest.param(("Euler", 0.0, 4, True), 0.0, id="Euler_sub_cycled"),
        pytest.param(("CrankNicolson", 0.5, 1, True), 0.5, id="CrankNicolson"),
        pytest.param(("CrankNicolson", 0.9, 1, True), 0.9, id="CrankNicolson_0_9"),
        # No old-time alpha flux to off-centre against yet.
        pytest.param(("CrankNicolson", 0.5, 1, False), 0.0, id="CrankNicolson_first_step"),
    ],
)
def test_alpha_ddt_off_centring_of_a_supported_scheme(
    arguments: tuple[str, float, int, bool], expected: float
) -> None:
    """ocCoeff is the scheme's coefficient only once Crank-Nicolson has started."""
    assert alpha_ddt_off_centring(*arguments) == expected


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
