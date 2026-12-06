# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN stops at start-up, naming the entry, on a setting it does not run.

``tutorials/damBreak`` (blockMesh + setFields, ``endTime 0.01``) with one entry changed through
``DictFile``. The unit tests judge these settings on the dictionaries alone
(``test_pimpleAlgorithm``, ``models/test_schemes``); this proves that the solver's own build
refuses one of them, an alpha scheme the typed fvSchemes cannot parse. Without the check the run
goes on into the time loop (where the tutorial's DIC preconditioner trips OpenFOAM's FPE trap
in Ginkgo's IC set-up), so the test asserts the refusal's own text. The solver runs in its own
process, as every NeoN run.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from neofoam.io import DictFile

from ..incompressibleFluid.comparison_helpers import setup_case

_TUTORIAL = Path(__file__).parents[3] / "tutorials" / "damBreak"

# (file under the case, entry, value) and the text the refusal must contain.
REFUSED: dict[str, tuple[str, tuple[str, ...], Any, str]] = {
    "interfaceCompression_alpha": (
        "system/fvSchemes",
        ("divSchemes", "div(phi,alpha)"),
        "Gauss interfaceCompression vanLeer 1",
        "system/fvSchemes names a scheme it does not implement: divSchemes/div(phi,alpha)",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_solver_start_up_refuses_the_setting(name: str, tmp_path: Path) -> None:
    file_name, entry, value, refusal = REFUSED[name]
    case = tmp_path / name
    setup_case(_TUTORIAL, case, run_setfields=True)
    dict_file = DictFile(case / file_name)
    dict_file.set(entry, value)
    dict_file.write()

    completed = subprocess.run(
        [sys.executable, "-m", "neofoam.cli.app", "solver", "incompressiblevofneon"],
        cwd=case,
        capture_output=True,
        text=True,
        timeout=300,
    )

    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, f"{name}: the solver ran instead of refusing"
    assert "NotImplementedError" in output, output[-2000:]
    assert refusal in " ".join(output.split()), output[-2000:]
