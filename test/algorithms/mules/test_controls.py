# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``read_mules_alpha_controls``: the typed MULES controls of an alpha solver dict.

The case is the ``system/fvSolution`` of ``incompressibleVoF``'s damBreak template, interFoam's
damBreak, whose alpha dict is the regex key ``"alpha.water.*"`` (``nAlphaCorr 2``,
``nAlphaSubCycles 1``, ``cAlpha 1``, ``MULESCorr yes``, ``nLimiterIter 5``), so reading
``alpha.water`` proves OpenFOAM's key selection. Each variant sets or removes entries of a
copy with casebuild's ``patch``. The expected values are OpenFOAM's:
``alphaControls.H`` requires ``nAlphaCorr`` and ``nAlphaSubCycles``, ``interfaceProperties``
requires ``cAlpha``, ``MULESTemplates.C`` defaults ``boundaryExtremaCoeff`` to ``extremaCoeff``,
and the rest default to 0, ``no`` or MULES' ``nLimiterIter 3``. The declared
``MulesAlphaControlsConfig`` loads the same regex key and starts the case wizard.
"""

from pathlib import Path

import pytest
from solver.incompressibleVoF.dam_break import alpha_controls

from neofoam.algorithms.mules import (
    AlphaControls,
    MulesAlphaControlsConfig,
    read_mules_alpha_controls,
)
from neofoam.tooling.casebuild import Pipeline, Step, empty, from_template, patch

_DAM_BREAK = Path(__file__).parents[2] / "solver" / "incompressibleVoF" / "cases" / "damBreak"
_ALPHA = 'solvers."alpha.water.*"'


def _without(*keys: str) -> Step:
    """Remove *keys* from the ``"alpha.water.*"`` solver dict."""
    return patch("system/fvSolution", remove=[f"{_ALPHA}.{key}" for key in keys])


# damBreak's values of the keys a variant does not change.
_DAMBREAK = {"cAlpha": 1.0, "nLimiterIter": 5}

ACCEPTED: dict[str, tuple[Pipeline | Step, AlphaControls, dict[str, float]]] = {
    "damBreak": (empty(), AlphaControls(2, 1, True, False), _DAMBREAK),
    "defaults": (
        _without("MULESCorr", "nLimiterIter"),
        AlphaControls(2, 1, False, False),
        {"cAlpha": 1.0, "nLimiterIter": 3, "boundaryExtremaCoeff": 0.0, "nAlphaSmoothCurvature": 0},
    ),
    "alphaApplyPrevCorr": (
        alpha_controls(alphaApplyPrevCorr="yes"),
        AlphaControls(2, 1, True, True),
        _DAMBREAK,
    ),
    # DTCHull's explicit zero: no compression term to implement.
    "icAlpha_zero": (alpha_controls(icAlpha=0), AlphaControls(2, 1, True, False), _DAMBREAK),
    "boundaryExtremaCoeff_from_extremaCoeff": (
        alpha_controls(extremaCoeff=0.5),
        AlphaControls(2, 1, True, False),
        {**_DAMBREAK, "extremaCoeff": 0.5, "boundaryExtremaCoeff": 0.5},
    ),
    "boundaryExtremaCoeff_set": (
        alpha_controls(extremaCoeff=0.5, boundaryExtremaCoeff=0.2),
        AlphaControls(2, 1, True, False),
        {**_DAMBREAK, "extremaCoeff": 0.5, "boundaryExtremaCoeff": 0.2},
    ),
    "nAlphaSmoothCurvature": (
        alpha_controls(nAlphaSmoothCurvature=2),
        AlphaControls(2, 1, True, False),
        {**_DAMBREAK, "nAlphaSmoothCurvature": 2},
    ),
}

INCOMPLETE: dict[str, tuple[Step, type[Exception], str]] = {
    "nAlphaCorr_missing": (_without("nAlphaCorr"), ValueError, "nAlphaCorr"),
    "nAlphaSubCycles_missing": (
        _without("nAlphaSubCycles"),
        ValueError,
        "nAlphaSubCycles",
    ),
    "cAlpha_missing": (_without("cAlpha"), ValueError, "cAlpha"),
    "alpha_dict_missing": (patch("system/fvSolution", remove=[_ALPHA]), KeyError, "alpha.water"),
}

# alphaEqn.H's isotropic and shear compression, which the alpha equation does not implement.
UNSUPPORTED: dict[str, Step] = {
    "icAlpha": alpha_controls(icAlpha=0.5),
    "scAlpha": alpha_controls(scAlpha=0.5),
}


def _case_with(edits: Pipeline | Step, tmp_path: Path) -> Path:
    return (from_template(_DAM_BREAK) | edits).build_at(tmp_path / "case").path


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_read_mules_alpha_controls_returns_the_case_controls(name: str, tmp_path: Path) -> None:
    edits, loop_controls, values = ACCEPTED[name]
    case = _case_with(edits, tmp_path)

    controls = read_mules_alpha_controls("alpha.water", case)

    assert controls.loop_controls() == loop_controls
    assert {key: getattr(controls, key) for key in values} == values


@pytest.mark.parametrize("name", list(INCOMPLETE))
def test_read_mules_alpha_controls_refuses_an_incomplete_dict(name: str, tmp_path: Path) -> None:
    edits, error, entry = INCOMPLETE[name]
    case = _case_with(edits, tmp_path)

    with pytest.raises(error, match=entry):
        read_mules_alpha_controls("alpha.water", case)


@pytest.mark.parametrize("name", list(UNSUPPORTED))
def test_read_mules_alpha_controls_refuses_extra_compression(name: str, tmp_path: Path) -> None:
    case = _case_with(UNSUPPORTED[name], tmp_path)

    with pytest.raises(NotImplementedError, match=name):
        read_mules_alpha_controls("alpha.water", case)


def test_declared_controls_load_from_the_regex_key() -> None:
    controls = MulesAlphaControlsConfig.load(case_dir=_DAM_BREAK).alpha_water

    assert (controls.nAlphaCorr, controls.cAlpha, controls.nLimiterIter) == (2, 1.0, 5)


def test_declared_controls_starter_is_a_valid_dict() -> None:
    starter = MulesAlphaControlsConfig.model_validate(MulesAlphaControlsConfig.form_defaults())

    assert starter.alpha_water.loop_controls() == AlphaControls(1, 1, False, False)


def test_declared_controls_validate_their_own_dump() -> None:
    """The MCP's load_case dumps the field by name and save_case validates that dump."""
    loaded = MulesAlphaControlsConfig.load(case_dir=_DAM_BREAK)

    revalidated = MulesAlphaControlsConfig.model_validate(loaded.model_dump())

    assert revalidated == loaded
