# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The curvature-smoothing refusal of incompressibleVoFNeoN's interface (``grad_alpha.py``).

The case is the solver suite's ``stationaryDroplet``; the variant sets
``solvers/alpha.water/nAlphaSmoothCurvature`` in a copy of its ``system/fvSolution`` through
pybFoam's dictionary reader/writer. Only the fvSolution is read.
"""

import shutil
from pathlib import Path

import pytest
from pybFoam import dictionary

from neofoam.solver.incompressibleVoFNeoN.models.interface.grad_alpha import (
    _check_no_curvature_smoothing,
)

_CASE = Path(__file__).parents[2] / "cases" / "stationaryDroplet"


def _case_with_smoothing(n_smooth: int, tmp_path: Path) -> Path:
    shutil.copytree(_CASE, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "system" / "fvSolution"
    solution = dictionary.read(str(path))
    solution.subDict("solvers").subDict("alpha.water").set("nAlphaSmoothCurvature", n_smooth)
    solution.write(str(path))
    return tmp_path


def test_grad_alpha_accepts_the_case_without_curvature_smoothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(_CASE)

    _check_no_curvature_smoothing("alpha.water")


def test_grad_alpha_refuses_curvature_smoothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case_with_smoothing(2, tmp_path))

    with pytest.raises(NotImplementedError, match="nAlphaSmoothCurvature"):
        _check_no_curvature_smoothing("alpha.water")
