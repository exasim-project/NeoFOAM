# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``neofoam.solver.regions`` on the ``participants`` of a ``system/controlDict.yaml``.

A plain name is the entry without an executor of its own.
"""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from neofoam.solver.regions import ControlDictConfig
from neofoam.tooling.casebuild import Pipeline, empty, write


def _participants(**participants: Any) -> Pipeline:
    """A case whose controlDict.yaml runs ``participants``; one step of 1."""
    control = {"endTime": 1.0, "deltaT": 1.0, "participants": participants}
    return empty() | write("system/controlDict.yaml", control)


ENTRIES = _participants(left="a", right={"solver": "b", "executor": "CPU"})


def _load(case: Pipeline, tmp_path: Path) -> ControlDictConfig:
    return ControlDictConfig.load(case_dir=case.build_at(tmp_path / "case").path)


def test_participants_name_each_region_s_solver(tmp_path: Path) -> None:
    config = _load(ENTRIES, tmp_path)

    assert config.solvers() == {"left": "a", "right": "b"}


def test_participants_take_a_plain_name_without_an_executor_of_its_own(tmp_path: Path) -> None:
    config = _load(ENTRIES, tmp_path)

    assert {region: entry.executor for region, entry in config.participants.items()} == {
        "left": None,
        "right": "CPU",
    }


@pytest.mark.parametrize(
    "case",
    [
        _participants(left={"solver": "a", "threads": 1}),
        _participants(left={"executor": "CPU"}),
    ],
    ids=["unknown_entry", "no_solver"],
)
def test_participants_reject_an_invalid_entry(case: Pipeline, tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        _load(case, tmp_path)
