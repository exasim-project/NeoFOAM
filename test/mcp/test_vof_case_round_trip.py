# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The MCP's load_case -> save_case -> validate_case round trip of the VoF solvers' damBreak.

The case is the casebuild damBreak of the VoF comparisons, meshed and with its fields, so
validate_case sees a complete case. A round trip may add the defaults of keys the case leaves
out, but every setting the source loads with must load back unchanged, and the saved case
must raise no finding the source does not. The source's own findings are not judged here.
"""

from pathlib import Path
from typing import Any

import pytest
from solver.incompressibleVoF.dam_break import DAM_BREAK

from neofoam.framework.solver.registry import resolve_solver
from neofoam.mcp import tools


def _lost_settings(before: Any, after: Any, path: str = "") -> list[str]:
    """The paths of the leaves of ``before`` that ``after`` lacks or holds another value at."""
    if not isinstance(before, dict):
        return [] if before == after else [f"{path}: {before!r} -> {after!r}"]
    if not isinstance(after, dict):
        return [f"{path}: {before!r} -> {after!r}"]
    return [
        lost
        for key, value in before.items()
        for lost in _lost_settings(value, after.get(key), f"{path}/{key}")
    ]


@pytest.fixture(scope="module", params=["incompressibleVoF", "incompressibleVoFNeoN"])
def round_trip(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Any, Path, Path]:
    """The solver, its damBreak and what save_case writes of the loaded case."""
    solver = resolve_solver(request.param)
    work_dir = tmp_path_factory.mktemp(request.param)
    source, saved = DAM_BREAK.build_at(work_dir / "source").path, work_dir / "saved"
    loaded = tools.load_case(solver, str(source)).values
    tools.save_case(solver, loaded, str(saved), source_dir=str(source))
    return solver, source, saved


def test_save_case_keeps_every_loaded_setting(round_trip: tuple[Any, Path, Path]) -> None:
    solver, source, saved = round_trip

    before, after = (tools.load_case(solver, str(case)).values for case in (source, saved))

    assert _lost_settings(before, after) == []


def test_save_case_adds_no_validation_finding(round_trip: tuple[Any, Path, Path]) -> None:
    solver, source, saved = round_trip

    before, after = (tools.validate_case(solver, str(case)).findings for case in (source, saved))

    assert [finding for finding in after if finding not in before] == []
