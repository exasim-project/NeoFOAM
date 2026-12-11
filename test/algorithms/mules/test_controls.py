# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``read_mules_alpha_controls``: the typed MULES controls of an alpha solver dict.

``cases/damBreak_mules/system/fvSolution`` is interFoam's damBreak, whose alpha dict is the
regex key ``"alpha.water.*"`` (``nAlphaCorr 2``, ``nAlphaSubCycles 1``, ``cAlpha 1``,
``MULESCorr yes``, ``nLimiterIter 5``), so reading ``alpha.water`` proves OpenFOAM's key
selection. Each variant changes one entry of a copy through ``DictFile``, OpenFOAM's own
reader/writer; an entry set to ``None`` is removed. The expected values are OpenFOAM's:
``alphaControls.H`` requires ``nAlphaCorr`` and ``nAlphaSubCycles``, ``interfaceProperties``
requires ``cAlpha``, ``MULESTemplates.C`` defaults ``boundaryExtremaCoeff`` to ``extremaCoeff``,
and the rest default to 0, ``no`` or MULES' ``nLimiterIter 3``. The declared
``MulesAlphaControlsConfig`` loads the same regex key and starts the case wizard.
"""

import shutil
from pathlib import Path
from typing import Any

import pytest

from neofoam.algorithms.mules import (
    AlphaControls,
    MulesAlphaControlsConfig,
    read_mules_alpha_controls,
)
from neofoam.io import DictFile

_CASE = Path(__file__).parent / "cases" / "damBreak_mules"
_ALPHA = ("solvers", '"alpha.water.*"')

# (entry, value) edits of system/fvSolution per variant; None removes the entry.
_Edits = list[tuple[tuple[str, ...], Any]]

# damBreak's values of the keys a variant does not change.
_DAMBREAK = {"cAlpha": 1.0, "nLimiterIter": 5}

ACCEPTED: dict[str, tuple[_Edits, AlphaControls, dict[str, float]]] = {
    "damBreak": ([], AlphaControls(2, 1, True, False), _DAMBREAK),
    "defaults": (
        [((*_ALPHA, "MULESCorr"), None), ((*_ALPHA, "nLimiterIter"), None)],
        AlphaControls(2, 1, False, False),
        {"cAlpha": 1.0, "nLimiterIter": 3, "boundaryExtremaCoeff": 0.0, "nAlphaSmoothCurvature": 0},
    ),
    "alphaApplyPrevCorr": (
        [((*_ALPHA, "alphaApplyPrevCorr"), "yes")],
        AlphaControls(2, 1, True, True),
        _DAMBREAK,
    ),
    # DTCHull's explicit zero: no compression term to implement.
    "icAlpha_zero": ([((*_ALPHA, "icAlpha"), 0)], AlphaControls(2, 1, True, False), _DAMBREAK),
    "boundaryExtremaCoeff_from_extremaCoeff": (
        [((*_ALPHA, "extremaCoeff"), 0.5)],
        AlphaControls(2, 1, True, False),
        {**_DAMBREAK, "extremaCoeff": 0.5, "boundaryExtremaCoeff": 0.5},
    ),
    "boundaryExtremaCoeff_set": (
        [((*_ALPHA, "extremaCoeff"), 0.5), ((*_ALPHA, "boundaryExtremaCoeff"), 0.2)],
        AlphaControls(2, 1, True, False),
        {**_DAMBREAK, "extremaCoeff": 0.5, "boundaryExtremaCoeff": 0.2},
    ),
    "nAlphaSmoothCurvature": (
        [((*_ALPHA, "nAlphaSmoothCurvature"), 2)],
        AlphaControls(2, 1, True, False),
        {**_DAMBREAK, "nAlphaSmoothCurvature": 2},
    ),
}

INCOMPLETE: dict[str, tuple[_Edits, type[Exception], str]] = {
    "nAlphaCorr_missing": ([((*_ALPHA, "nAlphaCorr"), None)], ValueError, "nAlphaCorr"),
    "nAlphaSubCycles_missing": (
        [((*_ALPHA, "nAlphaSubCycles"), None)],
        ValueError,
        "nAlphaSubCycles",
    ),
    "cAlpha_missing": ([((*_ALPHA, "cAlpha"), None)], ValueError, "cAlpha"),
    "alpha_dict_missing": ([(_ALPHA, None)], KeyError, "alpha.water"),
}

# alphaEqn.H's isotropic and shear compression, which the alpha equation does not implement.
UNSUPPORTED: dict[str, _Edits] = {
    "icAlpha": [((*_ALPHA, "icAlpha"), 0.5)],
    "scAlpha": [((*_ALPHA, "scAlpha"), 0.5)],
}


def _case_with(edits: _Edits, tmp_path: Path) -> Path:
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    solution = DictFile(case / "system" / "fvSolution")
    for entry, value in edits:
        if value is None:
            solution.remove(entry)
        else:
            solution.set(entry, value)
    solution.write()
    return case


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


def test_declared_controls_load_from_the_regex_key(tmp_path: Path) -> None:
    case = _case_with([], tmp_path)

    controls = MulesAlphaControlsConfig.load(case_dir=case).alpha_water

    assert (controls.nAlphaCorr, controls.cAlpha, controls.nLimiterIter) == (2, 1.0, 5)


def test_declared_controls_starter_is_a_valid_dict() -> None:
    starter = MulesAlphaControlsConfig.model_validate(MulesAlphaControlsConfig.form_defaults())

    assert starter.alpha_water.loop_controls() == AlphaControls(1, 1, False, False)
