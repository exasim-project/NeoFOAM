# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The optional models incompressibleVoFNeoN's init loads (``create_fields.py``).

The base case is damBreak's dictionaries (``DAM_BREAK_DICTS``: ``adjustTimeStep yes``,
``maxCo 1``, ``maxAlphaCo 1``, ``maxDeltaT 1``).
"""

from pathlib import Path

import pytest

from neofoam.solver.incompressibleVoFNeoN.create_fields import _optional_models
from neofoam.tooling.casebuild import Pipeline, empty, patch, write

from ..incompressibleVoF.dam_break import DAM_BREAK_DICTS

_TABLE = "table ( ( 0 ( 0 0 0 ) ) ( 1 ( -3 0 0 ) ) )"
_FRAME = write("constant/frameAcceleration", {"acceleration": _TABLE})

# The edit -> the names of the models loaded.
LOADED: dict[str, tuple[Pipeline, list[str]]] = {
    "adjustable": (empty(), ["adaptiveTimeStepNeoN", "maxDeltaT"]),
    "adjustable_without_maxDeltaT": (
        empty() | patch("system/controlDict", remove=["maxDeltaT"]),
        ["adaptiveTimeStepNeoN"],
    ),
    "fixed": (empty() | patch("system/controlDict", adjustTimeStep="no"), []),
    "fixed_in_an_accelerating_frame": (
        empty() | patch("system/controlDict", adjustTimeStep="no") | _FRAME,
        ["frameAcceleration"],
    ),
}


@pytest.mark.parametrize("name", list(LOADED))
def test_optional_models_follow_the_control_dict(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, expected = LOADED[name]
    case = (DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path
    monkeypatch.chdir(case)

    assert [model.name for model in _optional_models(case)] == expected


def test_frame_acceleration_is_read_as_the_function_OpenFOAM_evaluates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (DAM_BREAK_DICTS | _FRAME).build_at(tmp_path / "case").path
    monkeypatch.chdir(case)

    frame = _optional_models(case)[0]

    assert frame.config.acceleration == _TABLE


def test_optional_models_refuse_an_adjustable_step_without_maxAlphaCo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (DAM_BREAK_DICTS | patch("system/controlDict", remove=["maxAlphaCo"])).build_at(
        tmp_path / "case"
    )
    monkeypatch.chdir(case.path)

    with pytest.raises(ValueError, match="maxAlphaCo"):
        _optional_models(case.path)
