# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The optional time-step models incompressibleVoFNeoN's init loads (``create_fields.py``).

The base case is damBreak's dictionaries (``DAM_BREAK_DICTS``: ``adjustTimeStep yes``,
``maxCo 1``, ``maxAlphaCo 1``, ``maxDeltaT 1``); the variants patch or remove one
``system/controlDict`` entry. Only the controlDict is read.
"""

from pathlib import Path

import pytest

from neofoam.solver.incompressibleVoFNeoN.create_fields import _time_step_models
from neofoam.tooling.casebuild import Pipeline, empty, patch

from ..incompressibleVoF.dam_break import DAM_BREAK_DICTS

# The controlDict edit -> the names of the models loaded.
LOADED: dict[str, tuple[Pipeline, list[str]]] = {
    "adjustable": (empty(), ["adaptiveTimeStepNeoN", "maxDeltaT"]),
    "adjustable_without_maxDeltaT": (
        empty() | patch("system/controlDict", remove=["maxDeltaT"]),
        ["adaptiveTimeStepNeoN"],
    ),
    "fixed": (empty() | patch("system/controlDict", adjustTimeStep="no"), []),
}


@pytest.mark.parametrize("name", list(LOADED))
def test_time_step_models_follow_the_control_dict(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, expected = LOADED[name]
    case = (DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path
    monkeypatch.chdir(case)

    assert [model.name for model in _time_step_models(case)] == expected


def test_time_step_models_refuse_an_adjustable_step_without_maxAlphaCo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (DAM_BREAK_DICTS | patch("system/controlDict", remove=["maxAlphaCo"])).build_at(
        tmp_path / "case"
    )
    monkeypatch.chdir(case.path)

    with pytest.raises(ValueError, match="maxAlphaCo"):
        _time_step_models(case.path)
