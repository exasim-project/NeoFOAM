# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The optional time-step models incompressibleVoFNeoN's init loads (``create_fields.py``).

The base case is ``tutorials/damBreak`` (``adjustTimeStep yes``, ``maxCo 1``, ``maxAlphaCo
1``, ``maxDeltaT 1``); the variants change one ``system/controlDict`` entry of a copy through
pybFoam's dictionary reader/writer. Only the controlDict is read.
"""

import shutil
from pathlib import Path
from typing import Any, Optional

import pytest
from pybFoam import dictionary

from neofoam.solver.incompressibleVoFNeoN.create_fields import _time_step_models

_CASE = Path(__file__).parents[3] / "tutorials" / "damBreak"

# (entry to set or, with None, remove; value) -> the names of the models loaded.
LOADED: dict[str, tuple[Optional[tuple[str, Any]], list[str]]] = {
    "adjustable": (None, ["adaptiveTimeStepNeoN", "maxDeltaT"]),
    "adjustable_without_maxDeltaT": (("maxDeltaT", None), ["adaptiveTimeStepNeoN"]),
    "fixed": (("adjustTimeStep", "no"), []),
}


def _case_with(edit: Optional[tuple[str, Any]], tmp_path: Path) -> Path:
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    if edit is not None:
        path = case / "system" / "controlDict"
        control = dictionary.read(str(path))
        key, value = edit
        if value is None:
            control.remove(key)
        else:
            control.set(key, value)
        control.write(str(path))
    return case


@pytest.mark.parametrize("name", list(LOADED))
def test_time_step_models_follow_the_control_dict(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, expected = LOADED[name]
    case = _case_with(edit, tmp_path)
    monkeypatch.chdir(case)

    assert [model.name for model in _time_step_models(case)] == expected


def test_time_step_models_refuse_an_adjustable_step_without_maxAlphaCo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case_with(("maxAlphaCo", None), tmp_path)
    monkeypatch.chdir(case)

    with pytest.raises(ValueError, match="maxAlphaCo"):
        _time_step_models(case)
