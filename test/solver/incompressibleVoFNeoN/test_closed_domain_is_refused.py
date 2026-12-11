# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN refuses a closed domain, whose p_rgh would need a reference level.

``tutorials/damBreak`` (blockMesh + setFields, ``sigma 0``, fixed deltaT) with its open
``atmosphere`` patch closed: ``p_rgh`` fixedFluxPressure and ``U`` noSlip, so no patch fixes
the pressure level and ``p_rghRefCell 0`` names the reference cell. pEqn.H's
``setReference`` is not ported, so the run must stop at start-up naming the cause rather
than solve a singular pressure system. Deciding it needs the mesh (``setRefCell``), so the
solver runs, in its own process as every NeoN run.
"""

import subprocess
import sys
from pathlib import Path

from neofoam.io import DictFile

from ..incompressibleFluid.comparison_helpers import setup_case

_TUTORIAL = Path(__file__).parents[3] / "tutorials" / "damBreak"
_CLOSED_ATMOSPHERE = {
    "p_rgh": {"type": "fixedFluxPressure", "value": "uniform 0"},
    "U": {"type": "noSlip"},
}


def test_closed_damBreak_stops_naming_the_missing_pressure_reference(tmp_path: Path) -> None:
    case = tmp_path / "closedDamBreak"
    setup_case(_TUTORIAL, case, run_setfields=True)
    for field_name, patch in _CLOSED_ATMOSPHERE.items():
        field_file = DictFile(case / "0" / field_name)
        field_file.set(("boundaryField", "atmosphere"), patch)
        field_file.write()
    transport = DictFile(case / "constant" / "transportProperties")
    transport.set("sigma", 0)
    transport.write()
    control = DictFile(case / "system" / "controlDict")
    control.set("adjustTimeStep", "no")
    control.write()
    # Without a reference cell OpenFOAM's setRefCell exits by itself; with one, levelling is
    # what the solver would have to do.
    solution = DictFile(case / "system" / "fvSolution")
    solution.set(("PIMPLE", "p_rghRefCell"), 0)
    solution.set(("PIMPLE", "p_rghRefValue"), 0)
    solution.write()

    completed = subprocess.run(
        [sys.executable, "-m", "neofoam.cli.app", "solver", "incompressiblevofneon"],
        cwd=case,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert completed.returncode != 0, "a closed damBreak ran instead of being refused"
    assert "closed domains are not implemented" in completed.stdout + completed.stderr
