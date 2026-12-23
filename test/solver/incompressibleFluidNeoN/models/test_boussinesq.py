# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoN Boussinesq model is detected from ``beta`` and ``TRef`` of the case it runs in."""

from pathlib import Path
from typing import Any

import pytest

from neofoam.solver.incompressibleFluidNeoN.models import incompressibleFluidNeoNModel
from neofoam.tooling.casebuild import Pipeline

from ..hotroom_cases import hotroom
from ..turbulent_box_case import turbulent_box


def _detected(case: Pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The optional models detected in ``case``, run from its directory, by name."""
    monkeypatch.chdir(case.build_at(tmp_path / "case").path)
    return {m.spec.name: m for m in incompressibleFluidNeoNModel.detect_models()}


def test_boussinesq_is_detected_from_beta_and_tref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boussinesq = _detected(hotroom("hotRoomLaminar"), tmp_path, monkeypatch)["boussinesq"]

    assert (boussinesq.config.beta, boussinesq.config.TRef) == (3e-3, 300.0)


def test_boussinesq_is_not_detected_without_beta_and_tref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "boussinesq" not in _detected(turbulent_box("kEpsilon"), tmp_path, monkeypatch)


def test_boussinesq_is_detected_and_loaded_from_the_case_dir_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the working directory is elsewhere, so the detection must read the case directory it is given
    hotroom("hotRoomLaminar").build_at(tmp_path / "fluid")
    monkeypatch.chdir(tmp_path)
    detected = {m.spec.name: m for m in incompressibleFluidNeoNModel.detect_models(Path("fluid"))}

    assert (detected["boussinesq"].config.beta, detected["boussinesq"].config.TRef) == (3e-3, 300.0)
