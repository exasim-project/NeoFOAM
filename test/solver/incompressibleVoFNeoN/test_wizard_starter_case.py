# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A case whose fvSolution and fvSchemes are the declared configs' starters passes the build.

The case wizard prefills every config of ``configurations(incompressibleVoFNeoN)`` with
``default_values``. The rest of the case is ``DAM_BREAK_DICTS``; only dictionaries are read.
"""

from pathlib import Path

import pytest

from neofoam.algorithms.mules import read_mules_alpha_controls
from neofoam.algorithms.mules.neon import check_neon_mules_case
from neofoam.framework.solver.configurations import configurations
from neofoam.io import default_values
from neofoam.solver.incompressibleVoFNeoN.incompressibleVoFNeoN import incompressibleVoFNeoN
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    _check_case_and_read_controls,
)
from neofoam.tooling.casebuild import CaseDir, configs

from ..incompressibleVoF.dam_break import DAM_BREAK_DICTS

_PREFILLED = ("system/fvSolution", "system/fvSchemes")


def _without_prefilled(case: CaseDir) -> None:
    for name in _PREFILLED:
        (case.path / name).unlink()


@pytest.fixture
def starter_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """damBreak with fvSolution and fvSchemes written from the declared configs' starters."""
    starters = [
        cls.model_validate(default_values(cls))
        for cls in configurations(incompressibleVoFNeoN)
        if cls.io_config is not None and cls.io_config.file in _PREFILLED
    ]
    case = (DAM_BREAK_DICTS | _without_prefilled | configs(*starters)).build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)
    return case.path


def test_starter_pimple_block_and_schemes_pass_the_build(starter_case: Path) -> None:
    controls = _check_case_and_read_controls()

    assert (controls.nCorrectors, controls.nNonOrthogonalCorrectors) == (1, 0)


def test_starter_alpha_controls_select_the_neon_kernels(starter_case: Path) -> None:
    controls = read_mules_alpha_controls("alpha.water")

    check_neon_mules_case("alpha.water", controls)

    assert (controls.cAlpha, controls.nLimiterIter) == (1.0, 3)
