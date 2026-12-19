# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The solver's own build refuses a setting it does not run, before the time loop.

The unit tests judge the settings on the dictionaries alone (``test_pimpleAlgorithm``,
``test/algorithms/mules/test_neon``); this run proves the build calls those checks.
"""

from pathlib import Path

from _helpers import run_solver
from _templates.control import run_for

from neofoam.tooling.casebuild import patch

from .dam_break import DAM_BREAK


def test_solver_start_up_refuses_an_interfaceCompression_alpha_scheme(tmp_path: Path) -> None:
    scheme = {("divSchemes", "div(phi,alpha)"): "Gauss interfaceCompression vanLeer 1"}
    case = (DAM_BREAK | run_for(0.01) | patch("system/fvSchemes", scheme)).build_at(
        tmp_path / "case"
    )

    run = run_solver("incompressibleVoFNeoN", case, check=False, timeout=300)

    output = run.stdout + run.stderr
    assert run.returncode != 0, "the solver ran instead of refusing"
    assert "NotImplementedError: system/fvSchemes: divSchemes/div(phi,alpha)" in output
