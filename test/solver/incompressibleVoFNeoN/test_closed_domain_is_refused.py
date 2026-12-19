# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN refuses a closed domain, whose p_rgh would need a reference level.

``DAM_BREAK`` with its ``atmosphere`` closed. ``p_rghRefCell`` is set because OpenFOAM's
``setRefCell`` exits by itself without one. Deciding it needs the mesh, so the solver runs.
"""

from pathlib import Path

from _helpers import run_solver

from neofoam.fields.bc import FixedFluxPressureBC, NoSlipBC
from neofoam.tooling.casebuild import field, patch

from .dam_break import DAM_BREAK, sigma

_CLOSED_DAM_BREAK = (
    DAM_BREAK
    | field("p_rgh", bc={"atmosphere": FixedFluxPressureBC(value=0.0)})
    | field("U", bc={"atmosphere": NoSlipBC()})
    | sigma(0)
    | patch("system/fvSolution", {"PIMPLE.p_rghRefCell": 0, "PIMPLE.p_rghRefValue": 0})
)


def test_closed_damBreak_stops_naming_the_missing_pressure_reference(tmp_path: Path) -> None:
    case = _CLOSED_DAM_BREAK.build_at(tmp_path / "closed")

    run = run_solver("incompressibleVoFNeoN", case, check=False, timeout=300)

    assert run.returncode != 0, "a closed damBreak ran instead of being refused"
    assert "closed domains are not implemented" in run.stdout + run.stderr
