# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Flow over a heated plate, its first three time steps: the fluid coupled to the plate.

The case is ``tutorials/flowOverHeatedPlate`` to 0.03 s (``_heated_plate.CASE`` patches
the two controlDicts to end it there): Dirichlet-Neumann
on the fluid's ``interface`` and the plate's ``top``, 161 against 100 faces mapped
nearest-neighbor, serial with Aitken. The reference is the probe the coupled patch
was built from (same case, same arithmetic), printed to 1e-6 K: ``WALL_T_TOL`` is 6e-9 of
the 301.35 K peak (1.8e-6 K); the written ``T`` (writePrecision 10: 1e-7 K at 300 K) holds to
the same. The end times hold to the 1e-12 of their sum of steps, ``TIME_TOL``.
Nearest-neighbor mapping does not conserve the heat: 0.07 % at 0.03 s, ``HEAT_TOL`` (2e-3 of the
plate's heat). The interface's face centres lie on y = 0 exactly (blockMesh's vertices); a
peak of 0 is no scale, so they are checked to 1e-12 m absolute. Each run is a process of its
own (``_helpers.run``): Kokkos and ``Foam::Time`` are per process.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
import yaml
from _compare import assert_close
from _helpers import run

from neofoam.solver.incompressibleFluid.coupled_patches import PATCH_TYPES
from neofoam.solver.regions import coupled_entries
from neofoam.tooling.casebuild import CaseDir
from solver.incompressibleFluid._heated_plate import (
    CASE,
    PROBE_ITERATIONS,
    PROBE_WALL_T,
    TUTORIAL,
    meshed,
    run_cht,
    written_interface_T,
)

CONTROL_DICTS = ("system/controlDict.yaml", "system/controlDict")
#: endTime, writeInterval
TUTORIAL_TIMES, CASE_TIMES = (1, 20), (0.03, 3)
WORD_ENTRIES = (
    "application",
    "startFrom",
    "stopAt",
    "writeControl",
    "writeFormat",
    "writeCompression",
    "timeFormat",
    "runTimeModifiable",
    "adjustTimeStep",
)
END_TIMES = np.array([0.03, 0.03])
#: Fractions of the expected peak (see the module docstring).
TIME_TOL = 1e-12
WALL_T_TOL = 6e-9
HEAT_TOL = 2e-3


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """``CASE`` with both regions meshed."""
    return meshed(CASE, tmp_path_factory.mktemp("heatedPlate") / "case")


@pytest.fixture(scope="module")
def plate(case: CaseDir) -> dict[str, Any]:
    """What the coupled run computed."""
    return run(case, run_cht)


def _mean_min_max(values: np.ndarray) -> np.ndarray:
    return np.array([np.mean(values), np.min(values), np.max(values)])


def test_heated_plate_regions_reach_the_end_time(plate: dict[str, Any]) -> None:
    assert_close(plate["time"], END_TIMES, TIME_TOL, "heatedPlate: end times of fluid, solid")


def test_heated_plate_fluid_is_the_dirichlet_side(plate: dict[str, Any]) -> None:
    assert list(plate["fluid"]) == ["interface"]
    interface = plate["fluid"]["interface"]
    points = interface["points"]

    assert interface["type"] == "CoupledTemperature"
    assert points.shape == (161, 3)
    # the face centres on the plate's top, y = 0 exactly in blockMesh's vertices
    np.testing.assert_allclose(points[:, 1], 0.0, rtol=0, atol=1e-12, err_msg="interface y")


def test_heated_plate_iterations_are_the_probes(plate: dict[str, Any]) -> None:
    # the leader: the last region
    assert plate["iterations"] == {"solid": PROBE_ITERATIONS}


def test_heated_plate_wall_temperature_is_the_probes(plate: dict[str, Any]) -> None:
    wall_T = plate["fluid"]["interface"]["wall_T"]

    assert_close(_mean_min_max(wall_T), PROBE_WALL_T, WALL_T_TOL, "heatedPlate: fluid wall T")


def test_heated_plate_heat_through_the_interface_is_nearly_the_same_on_both_sides(
    plate: dict[str, Any],
) -> None:
    fluid = plate["fluid"]["interface"]
    into_fluid = float(np.dot(fluid["q"], fluid["areas"]))
    out_of_plate = float(np.dot(plate["solid"]["q_out"], plate["solid"]["areas"]))

    assert into_fluid > 0
    assert_close(into_fluid, out_of_plate, HEAT_TOL, "heatedPlate: interface heat")


def test_heated_plate_written_temperature_is_the_probes(
    case: CaseDir, plate: dict[str, Any]
) -> None:
    written_T = written_interface_T(case, case.path.parent / "staged")

    assert_close(_mean_min_max(written_T), PROBE_WALL_T, WALL_T_TOL, "heatedPlate: written T")


def test_heated_plate_written_temperature_restarts_coupled(
    case: CaseDir, plate: dict[str, Any]
) -> None:
    written = case.path / "0.03" / "fluid" / "T"

    assert plate["kept_entries"] == {"T": {"interface": "coupledTemperature"}}
    assert coupled_entries(written, PATCH_TYPES) == {"interface": "coupledTemperature"}


def _entries(path: Path) -> dict[str, Any]:
    control = pyf.dictionary.read(str(path))
    return {
        name: control.get_word(name) if name in WORD_ENTRIES else control.get_scalar(name)
        for name in map(str, control.toc())
        if name != "FoamFile"
    }


@pytest.mark.parametrize("name", CONTROL_DICTS)
def test_heated_plate_is_the_tutorial_to_0_03_s(name: str, tmp_path: Path) -> None:
    read = (
        (lambda path: dict(yaml.safe_load(path.read_text())))
        if name.endswith(".yaml")
        else _entries
    )
    built = CASE.build_at(tmp_path / "case").path
    tutorial, case = read(TUTORIAL / name), read(built / name)

    assert (tutorial.pop("endTime"), tutorial.pop("writeInterval")) == TUTORIAL_TIMES, name
    assert (case.pop("endTime"), case.pop("writeInterval")) == CASE_TIMES, name
    assert tutorial == case, name
