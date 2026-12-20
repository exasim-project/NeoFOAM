# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: the ``residuals`` source against a real solverPerformanceDict.

**Integration, real OpenFOAM.** ``test_residuals.py`` pins the row layout against
a faked dictionary; only a solved case can pin what OpenFOAM actually records —
that ``p`` is a scalar solve repeated once per pressure corrector and ``U`` a
single vector solve reported per component. The case is
:func:`solver.incompressibleFluid.solved_case.cavity`, the same cavity
``test/solver/incompressibleFluid/test_post_process.py`` runs.

**No numeric expectation.** A residual is solver- and machine-dependent, so the
assertions are the ones that hold for every run: the header, non-negativity, and
which fields OpenFOAM names.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import run_solver
from solver.incompressibleFluid.solved_case import cavity

from neofoam.tooling.casebuild import copy

#: The cavity solved for three steps with the ``residuals`` table declared.
_CAVITY = cavity() | copy(Path(__file__).parents[1] / "cases" / "residuals", ".")


def test_the_table_is_written_in_long_format(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    header = list(solved.table("residuals"))
    assert header == ["time", "field", "solver", "metric", "iteration", "value"]


def test_every_write_step_contributes_rows(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    times = np.unique(solved.table("residuals")["time"])
    assert times == pytest.approx(np.array([0.001, 0.002, 0.003]))


def test_every_residual_is_non_negative(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    assert np.all(solved.table("residuals")["value"] >= 0.0)


def test_the_pressure_and_every_velocity_component_are_reported(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    assert set(solved.table("residuals")["field"]) == {"p", "Ux", "Uy", "Uz"}


def test_both_metrics_are_recorded_for_every_inner_iteration(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    residuals = solved.table("residuals")
    pressure = (residuals["field"] == "p") & (residuals["time"] == 0.003)
    assert residuals["metric"][pressure].tolist() == ["initial", "final", "initial", "final"]
    assert residuals["iteration"][pressure].tolist() == [0, 0, 1, 1]
