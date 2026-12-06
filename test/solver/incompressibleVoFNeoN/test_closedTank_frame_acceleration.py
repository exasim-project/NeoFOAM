# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN in a closed, braking tank against native interFoam.

``cases/closedTank`` is a sealed 2-D tank, 1 m x 0.6 m, 40 x 24 cells, half full of water at
rest, every patch a noSlip / fixedFluxPressure wall: no patch fixes p_rgh, so both solvers
take the reference of ``pRefPoint``/``pRefValue`` (pEqn.H's setReference and the levelling
of p to 1 bar). ``constant/frameAcceleration`` brakes the tank at 3 m/s^2 in -x from half a
time step after the start on (a ``table``); interFoam has no frame acceleration and runs the
case with ``g = (3 0 -9.81)``, g - a. incompressibleVoFNeoN runs it both ways: ``frame``
evaluates gh/ghf for g - a(t) at each new time, so it differs from interFoam only in the
start's p_rgh, a linear-solver initial guess (without the per-step update it keeps a = 0 and
U is off by 100 %); ``tiltedG`` takes interFoam's inputs. The water sloshes towards +x;
200 steps of 1 ms reach ``t = 0.2``. ``closedTankSkewed`` is the same tank as a
parallelogram (top shifted 0.2 m, 18.4 deg non-orthogonal, one non-orthogonal corrector),
staged from ``cases/closedTank`` by ``DictFile`` edits: there div(phi) = 0 needs the stored
non-orthogonal flux correction of the pressure equation added back to phi. ``frame`` runs
on every executor; ``tiltedG`` only proves the two gravity inputs agree, so it runs Serial.

Measures, at the end time, the relL2 of alpha.water, p_rgh, p and U against interFoam, and p
at the reference point. Levelling sets p there to pRefValue exactly up to round-off, and
``writePrecision 12`` resolves 1e5 to 1e-7, so that is the absolute tolerance, rtol 0.
Measured, the same to 3 digits on Serial, CPU and GPU and for both gravity inputs: relL2
alpha.water 2.7e-6, p_rgh 2.9e-8, p 1.8e-8, U 1.2e-3 (closedTank) and 1.4e-5, 1.2e-7,
9.8e-8, 7.5e-4 (closedTankSkewed). The ceilings are 3x that (as in
``test_damBreak_comparison``), and a NaN exceeds them; the fields cannot agree to round-off
because the linear solvers stop at different iterates (Ginkgo vs OpenFOAM). Each solver runs
in its own process: Kokkos and ``Foam::Time`` initialise once per process.

A ``constant/frameAcceleration`` that does not read as a dictionary (here a wrong header
class) stops the run naming the file instead of silently keeping g; the solver gets as far
as its start-up, so no setFields is needed.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from neofoam.io import DictFile

from ..incompressibleFluid.comparison_helpers import read_internal_fields

_CLOSED_TANK = Path(__file__).parent / "cases" / "closedTank"
_END_TIME = "0.2"
_G_MINUS_A = "(3 0 -9.81)"
_P_REF_VALUE = 1e5
# The cell pRefPoint lies in, in both cases: column 20, row 22 of the 40 x 24 block.
_REF_CELL = 22 * 40 + 20
# One unit in the 12th significant digit p = 1e5 is written with.
_P_REF_ATOL = 1e-7
# (file under the case, entry, value) edits of cases/closedTank per tank.
_TANKS: dict[str, list[tuple[str, tuple[str, ...], Any]]] = {
    "closedTank": [],
    "closedTankSkewed": [
        (
            "system/blockMeshDict",
            ("vertices",),
            "((0 0 0) (1 0 0) (1 0.025 0) (0 0.025 0)"
            " (0.2 0 0.6) (1.2 0 0.6) (1.2 0.025 0.6) (0.2 0.025 0.6))",
        ),
        ("system/fvSolution", ("PIMPLE", "nNonOrthogonalCorrectors"), 1),
        ("system/fvSolution", ("PIMPLE", "pRefPoint"), "(0.7 0.0125 0.5625)"),
    ],
}
_CEILINGS = {
    "closedTank": {"alpha.water": 8.1e-6, "p_rgh": 8.7e-8, "p": 5.4e-8, "U": 3.5e-3},
    "closedTankSkewed": {"alpha.water": 4.1e-5, "p_rgh": 3.5e-7, "p": 3.0e-7, "U": 2.2e-3},
}
# (tank, gravity input, executor) runs of incompressibleVoFNeoN.
_RUNS = [
    *((tank, "frame", executor) for tank in _TANKS for executor in ("Serial", "CPU", "GPU")),
    *((tank, "tiltedG", "Serial") for tank in _TANKS),
]
_NEON = [sys.executable, "-m", "neofoam.cli.app", "solver", "incompressiblevofneon"]


def _run(command: list[str], case: Path) -> None:
    log_path = case / f"log.{Path(command[-1]).name}"
    with log_path.open("w") as log:
        completed = subprocess.run(
            command, cwd=case, stdout=log, stderr=subprocess.STDOUT, timeout=1200
        )
    assert completed.returncode == 0, f"{command} failed in {case}:\n{log_path.read_text()[-4000:]}"


def _tilt_gravity(case: Path) -> None:
    """interFoam's inputs: g - a in constant/g, no frame acceleration."""
    gravity = DictFile(case / "constant" / "g")
    gravity.set("value", _G_MINUS_A)
    gravity.write()
    (case / "constant" / "frameAcceleration").unlink()


def _meshed(tank: str, case: Path) -> Path:
    """The tank's case with its mesh and the initial fields of 0.orig."""
    shutil.copytree(_CLOSED_TANK, case)
    for file_name, entry, value in _TANKS[tank]:
        dict_file = DictFile(case / file_name)
        dict_file.set(entry, value)
        dict_file.write()
    shutil.copytree(case / "0.orig", case / "0")
    _run(["blockMesh"], case)
    return case


def _staged(tank: str, case: Path) -> Path:
    """The meshed case with the water at rest in the lower half."""
    _run(["setFields"], _meshed(tank, case))
    return case


@pytest.fixture(scope="module")
def interfoam_fields(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], dict]:
    """The end-time fields of interFoam per case, run once per module."""
    fields: dict[str, dict] = {}

    def end_fields(case_name: str) -> dict:
        if case_name not in fields:
            case = _staged(case_name, tmp_path_factory.mktemp(f"{case_name}_interFoam") / "case")
            _tilt_gravity(case)
            _run(["interFoam"], case)
            fields[case_name] = read_internal_fields(
                case, case / _END_TIME, list(_CEILINGS[case_name])
            )
        return fields[case_name]

    return end_fields


@pytest.fixture(scope="module", params=_RUNS, ids=lambda param: "/".join(param))
def tank(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    interfoam_fields: Callable[[str], dict],
) -> dict:
    """End-time fields of incompressibleVoFNeoN on the executor and of interFoam."""
    case_name, gravity, executor = request.param
    case = _staged(case_name, tmp_path_factory.mktemp(f"{case_name}_{executor}") / "case")
    if gravity == "tiltedG":
        _tilt_gravity(case)
    control = DictFile(case / "system" / "controlDict")
    control.set("executor", executor)
    control.write()

    _run(_NEON, case)

    return {
        "label": "/".join(request.param),
        "case": case_name,
        "neon": read_internal_fields(case, case / _END_TIME, list(_CEILINGS[case_name])),
        "native": interfoam_fields(case_name),
    }


def test_closed_tank_levels_p_at_the_reference_point(tank: dict) -> None:
    np.testing.assert_allclose(
        tank["neon"]["p"][_REF_CELL],
        _P_REF_VALUE,
        rtol=0,
        atol=_P_REF_ATOL,
        err_msg=tank["label"],
    )


def test_closed_tank_fields_stay_within_the_ceilings(tank: dict) -> None:
    ceilings = _CEILINGS[tank["case"]]
    rel_l2 = {
        name: float(
            np.linalg.norm(tank["neon"][name] - tank["native"][name])
            / np.linalg.norm(tank["native"][name])
        )
        for name in ceilings
    }
    print(tank["label"], rel_l2)
    exceeded = {
        name: value
        for name, value in rel_l2.items()
        if not np.isfinite(value) or value > ceilings[name]
    }

    assert not exceeded, f"{tank['label']}: relL2 above ceiling or not finite {exceeded}"


def test_closed_tank_with_an_unreadable_frame_acceleration_stops(tmp_path: Path) -> None:
    case = _meshed("closedTank", tmp_path / "case")
    frame_acceleration = DictFile(case / "constant" / "frameAcceleration")
    frame_acceleration.set(("FoamFile", "class"), "volScalarField")
    frame_acceleration.write()

    completed = subprocess.run(_NEON, cwd=case, capture_output=True, text=True, timeout=300)

    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, "the solver ran without its frame acceleration"
    assert "while reading object frameAcceleration" in output, output[-2000:]
