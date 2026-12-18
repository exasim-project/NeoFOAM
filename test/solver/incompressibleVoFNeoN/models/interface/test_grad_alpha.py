# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The curvature-smoothing refusal of incompressibleVoFNeoN's interface (``grad_alpha.py``).

The case is the solver suite's ``cases/stationaryDroplet`` template; the variant patches
``nAlphaSmoothCurvature`` into its alpha solver dict. Only the fvSolution is read.
"""

from pathlib import Path

import pytest

from neofoam.solver.incompressibleVoFNeoN.models.interface.grad_alpha import (
    _check_no_curvature_smoothing,
)
from neofoam.tooling.casebuild import from_template, patch

_CASE = Path(__file__).parents[2] / "cases" / "stationaryDroplet"


def test_grad_alpha_accepts_the_case_without_curvature_smoothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(_CASE)

    _check_no_curvature_smoothing("alpha.water")


def test_grad_alpha_refuses_curvature_smoothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (
        from_template(_CASE)
        | patch("system/fvSolution", {'solvers."alpha.water.*".nAlphaSmoothCurvature': 2})
    ).build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)

    with pytest.raises(NotImplementedError, match="nAlphaSmoothCurvature"):
        _check_no_curvature_smoothing("alpha.water")
