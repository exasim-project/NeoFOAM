# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN stops at start-up, naming the entry, on a setting it does not run.

``DAM_BREAK`` (the tutorial meshed and set, ``endTime 0.01``) with one entry patched. The unit
tests judge these settings on the dictionaries alone (``test_pimpleAlgorithm``,
``models/test_schemes``); this proves that the solver's own build
refuses one of them, an alpha scheme the typed fvSchemes cannot parse. Without the check the run
goes on into the time loop (where the tutorial's DIC preconditioner trips OpenFOAM's FPE trap
in Ginkgo's IC set-up), so the test asserts the refusal's own text. The solver runs in its own
process, as every NeoN run.
"""

from pathlib import Path

import pytest
from _helpers import run_solver
from _templates.control import run_for

from neofoam.tooling.casebuild import Step, patch

from .dam_break import DAM_BREAK

# The patched entry and the text the refusal must contain.
REFUSED: dict[str, tuple[Step, str]] = {
    "interfaceCompression_alpha": (
        patch(
            "system/fvSchemes",
            {("divSchemes", "div(phi,alpha)"): "Gauss interfaceCompression vanLeer 1"},
        ),
        "system/fvSchemes names a scheme it does not implement: divSchemes/div(phi,alpha)",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_solver_start_up_refuses_the_setting(name: str, tmp_path: Path) -> None:
    setting, refusal = REFUSED[name]
    case = (DAM_BREAK | run_for(0.01) | setting).build_at(tmp_path / name)

    run = run_solver("incompressibleVoFNeoN", case, check=False, timeout=300)

    output = run.stdout + run.stderr
    assert run.returncode != 0, f"{name}: the solver ran instead of refusing"
    assert "NotImplementedError" in output, output[-2000:]
    assert refusal in " ".join(output.split()), output[-2000:]
