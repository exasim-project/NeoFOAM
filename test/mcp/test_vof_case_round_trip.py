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

SOLVERS = ["incompressibleVoF", "incompressibleVoFNeoN"]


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


@pytest.mark.parametrize("solver_name", SOLVERS)
def test_save_case_keeps_every_loaded_setting(solver_name: str, tmp_path: Path) -> None:
    solver = resolve_solver(solver_name)
    source = DAM_BREAK.build_at(tmp_path / "source").path
    loaded = tools.load_case(solver, str(source)).values

    tools.save_case(solver, loaded, str(tmp_path / "saved"), source_dir=str(source))

    reloaded = tools.load_case(solver, str(tmp_path / "saved")).values
    assert _lost_settings(loaded, reloaded) == []


@pytest.mark.parametrize("solver_name", SOLVERS)
def test_save_case_adds_no_validation_finding(solver_name: str, tmp_path: Path) -> None:
    solver = resolve_solver(solver_name)
    source = DAM_BREAK.build_at(tmp_path / "source").path
    loaded = tools.load_case(solver, str(source)).values

    tools.save_case(solver, loaded, str(tmp_path / "saved"), source_dir=str(source))

    source_findings = tools.validate_case(solver, str(source)).findings
    saved_findings = tools.validate_case(solver, str(tmp_path / "saved")).findings
    assert [finding for finding in saved_findings if finding not in source_findings] == []
