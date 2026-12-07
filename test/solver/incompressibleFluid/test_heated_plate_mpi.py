# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The heated plate under ``mpirun``: the fluid on 1 or 2 processes, the plate on 1.

``on_processes(n)`` lays the decomposition and the processes over the heated plate case
(see ``test_heated_plate``); multiRun runs under ``_helpers.run`` with ``np``. OpenFOAM
writes a region on one process as a serial case, on more into ``processor<N>/``. The
fluid's written wall temperature is the probe's, as on threads (same ``WALL_T_TOL``).
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.regions import decompose

from neofoam.solver.incompressibleFluid.coupled_patches import PATCH_TYPES
from neofoam.solver.regions import coupled_entries
from neofoam.tooling.casebuild import CaseDir, Pipeline, patch
from solver.heatConductionNeoN._runs import run_multi_run
from solver.incompressibleFluid._heated_plate import (
    CASE,
    PROBE_WALL_T,
    meshed,
    written_interface_T,
)
from solver.incompressibleFluid.test_heated_plate import WALL_T_TOL

pytest.importorskip("mpi4py", reason="needs mpi4py (the extra neofoam[mpi])")

#: the fluid's processes -> its written parts
PARTS = {1: ["."], 2: ["processor0", "processor1"]}


def on_processes(processes: int) -> Pipeline:
    """The heated plate, the fluid on ``processes`` processes, the plate on 1."""
    return (
        CASE
        | patch(
            "system/controlDict.yaml",
            {"participants.fluid": {"solver": "incompressibleFluid", "processes": processes}},
        )
        | decompose("fluid", processes, axis=0)
        | decompose("solid", 1)
    )


@pytest.fixture(scope="module", params=sorted(PARTS), ids=["1+1", "2+1"])
def plate(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[CaseDir, list[str]]:
    processes = request.param
    case = meshed(on_processes(processes), tmp_path_factory.mktemp("heatedPlate") / "case")
    for region in ("fluid", "solid"):
        run(case, tool("decomposePar", "-region", region))
    run(case, run_multi_run, np=processes + 1)
    return case, PARTS[processes]


def test_heated_plate_mpi_written_parts_restart_coupled(plate: tuple[CaseDir, list[str]]) -> None:
    case, parts = plate
    for part in parts:
        written = case.path / part / "0.03" / "fluid" / "T"

        assert coupled_entries(written, PATCH_TYPES) == {"interface": "coupledTemperature"}, part


def test_heated_plate_mpi_written_wall_temperature_is_the_probes(
    plate: tuple[CaseDir, list[str]], tmp_path: Path
) -> None:
    case, parts = plate
    wall_T = np.concatenate(
        [written_interface_T(case, tmp_path / f"staged{n}", part) for n, part in enumerate(parts)]
    )

    assert len(wall_T) == 161
    assert_close(
        np.array([wall_T.mean(), wall_T.min(), wall_T.max()]),
        PROBE_WALL_T,
        WALL_T_TOL,
        f"written wall T on {len(parts)} part(s)",
    )
