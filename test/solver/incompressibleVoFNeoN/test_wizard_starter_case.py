# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A case whose fvSolution and fvSchemes are the declared configs' starters passes the build.

The case wizard prefills every config of ``configurations(incompressibleVoFNeoN)`` with
``default_values`` and writes them with ``write_configs``. The starters must hold what the
solver requires and refuses: ``momentumPredictor no``, the alpha controls with ``cAlpha``,
the Gauss vanLeer/linear alpha schemes and a linear interpolation. The rest of the case is
``DAM_BREAK_DICTS``. Only dictionaries are read; the checks that need the mesh are the
solver runs' (``test_closedTank_frame_acceleration``, ``test_damBreak_comparison``).
"""

from pathlib import Path

import pytest

from neofoam.algorithms.mules import read_mules_alpha_controls
from neofoam.algorithms.mules.neon import NeoNMulesControls, read_neon_mules_controls
from neofoam.framework.solver.configurations import configurations
from neofoam.io import default_values
from neofoam.solver.incompressibleVoFNeoN.incompressibleVoFNeoN import incompressibleVoFNeoN
from neofoam.solver.incompressibleVoFNeoN.models._schemes import _check_linear_interpolation
from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection.mules import MulesFvSchemes
from neofoam.solver.incompressibleVoFNeoN.models.interface.grad_alpha import (
    _check_no_curvature_smoothing,
)
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleVoFControls,
    _read_controls,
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


def test_starter_pimple_block_runs_the_corrector_counts(starter_case: Path) -> None:
    assert _read_controls() == PimpleVoFControls(n_correctors=1, n_non_orthogonal_correctors=0)


def test_starter_alpha_controls_select_the_neon_kernels(starter_case: Path) -> None:
    controls = read_mules_alpha_controls("alpha.water")

    assert read_neon_mules_controls("alpha.water", controls) == NeoNMulesControls(1.0, 3)


def test_starter_alpha_dict_has_no_curvature_smoothing(starter_case: Path) -> None:
    _check_no_curvature_smoothing("alpha.water")


def test_starter_rho_interpolation_is_linear(starter_case: Path) -> None:
    _check_linear_interpolation(MulesFvSchemes.load(), ["interpolate(rho)"])
