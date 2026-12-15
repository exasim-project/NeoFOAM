# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The MCP's validate_case on the VoF solvers' damBreak, meshed and with its fields.

The case runs as is (interFoam's tutorial, ``momentumPredictor no``, so no ``UFinal``), and
it must fail when its ``adjustTimeStep yes`` loses ``maxAlphaCo``, which
``alphaCourantNo.H`` reads without a default.
"""

from pathlib import Path

import pytest
from solver.incompressibleVoF.dam_break import DAM_BREAK

from neofoam.framework.solver.registry import resolve_solver
from neofoam.mcp import tools
from neofoam.tooling.casebuild import patch

SOLVERS = ["incompressibleVoF", "incompressibleVoFNeoN"]


@pytest.mark.parametrize("solver_name", SOLVERS)
def test_validate_case_accepts_the_dam_break(solver_name: str, tmp_path: Path) -> None:
    case = DAM_BREAK.build_at(tmp_path / "case").path

    report = tools.validate_case(resolve_solver(solver_name), str(case))

    assert report.findings == []


@pytest.mark.parametrize("solver_name", SOLVERS)
def test_validate_case_reports_a_missing_max_alpha_co(solver_name: str, tmp_path: Path) -> None:
    case = (DAM_BREAK | patch("system/controlDict", remove=["maxAlphaCo"])).build_at(
        tmp_path / "case"
    )

    report = tools.validate_case(resolve_solver(solver_name), str(case.path))

    assert [(f.level, f.file) for f in report.findings] == [("error", "system/controlDict")]
    assert "maxAlphaCo" in report.findings[0].message
