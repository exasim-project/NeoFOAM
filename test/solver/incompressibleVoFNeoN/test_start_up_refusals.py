# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The solver's own build stops on a case it does not run, before the time loop.

The unit tests judge the settings on the dictionaries alone (``test_pimpleAlgorithm``,
``test/algorithms/mules/test_neon``); these runs prove the build calls those checks, and cover
what needs the mesh.
"""

from pathlib import Path

import pytest
from _helpers import run_solver
from _templates.control import run_for

from neofoam.fields.bc import FixedFluxPressureBC
from neofoam.tooling.casebuild import Pipeline, empty, field, patch, write

from .dam_break import DAM_BREAK

# The steps on top of damBreak and the text the run stops with.
REFUSED: dict[str, tuple[Pipeline, str]] = {
    "interfaceCompression": (
        empty()
        | patch(
            "system/fvSchemes",
            {("divSchemes", "div(phi,alpha)"): "Gauss interfaceCompression vanLeer 1"},
        ),
        "NotImplementedError: system/fvSchemes: divSchemes/div(phi,alpha)",
    ),
    # No patch fixes p_rgh, and the atmosphere lets U through.
    "closed_domain_with_an_open_U_patch": (
        empty()
        | field("p_rgh", bc={"atmosphere": FixedFluxPressureBC(value=0.0)})
        | patch("system/fvSolution", {"PIMPLE.pRefCell": 0, "PIMPLE.pRefValue": 0}),
        "{'atmosphere': 'pressureInletOutletVelocity'}; interFoam's adjustPhi",
    ),
    # The file switches the frame on; one OpenFOAM cannot read must not keep g silently.
    "unreadable_frame_acceleration": (
        empty()
        | write("constant/frameAcceleration", {"acceleration": "constant (0 0 0)"})
        | patch("constant/frameAcceleration", {"FoamFile.class": "volScalarField"}),
        "while reading object frameAcceleration",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_solver_start_up_stops_naming_the_cause(name: str, tmp_path: Path) -> None:
    edit, text = REFUSED[name]
    case = (DAM_BREAK | run_for(0.01) | edit).build_at(tmp_path / "case")

    run = run_solver("incompressibleVoFNeoN", case, check=False, timeout=300)

    assert run.returncode != 0, f"{name}: the solver ran instead of refusing"
    assert text in run.stdout + run.stderr
