# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A preCICE participant whose region multiRun runs on two processes gives its serial run.

``coupledBlocks``' regions as two multiRun cases, ``left/`` and ``right/``, each a
preCICE participant (``cases/precice_blocks/precice-config.xml``), run at once by
``_helpers.run_together``: ``left`` on 1 or 2 processes (decomposed along y so the
interface spans both), ``right`` on one. Each process of ``left`` is a rank of the
participant with its part of the interface. ``test_regions_on_processes`` (which needs
mpi4py) builds and merges the runs. Cells are matched by centre (``POINTS_TOL``,
the same blockMesh points); preCICE's convergence limit is 1e-10 relative and the PCG
tolerance 1e-12, amplified over the Aitken iterations: ``PRECICE_TOL`` 1e-8 of the peak.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import Call, run_together
from _templates.heat import COUPLED_BLOCKS

from neofoam.tooling.casebuild import Pipeline, copy, empty, write
from solver.multiRun._on_processes import run_case
from solver.multiRun.test_regions_on_processes import (
    INITIAL_T,
    POINTS_TOL,
    STEPS,
    _merged,
    _meshed,
    _neon,
)

# without pyprecice, `precice` may import as test/framework/coupling/precice, a namespace package
if not hasattr(pytest.importorskip("precice"), "Participant"):
    pytest.skip("needs pyprecice", allow_module_level=True)

CONFIG = Path(__file__).parent / "cases" / "precice_blocks" / "precice-config.xml"
# the participant of each region
PARTICIPANTS = {"left": "Left", "right": "Right"}
PRECICE_TOL = 1e-8


def _participant(region: str) -> Pipeline:
    """coupledBlocks with ``region`` as its preCICE participant, the loop around its ``solve_T``."""
    participant = PARTICIPANTS[region]
    coupling = {
        "type": "precice",
        "region": region,
        "participant": participant,
        "config": "../precice-config.xml",
        "meshes": {"interface": f"{participant}-Mesh"},
        "wraps": {region: {"operations": ["solve_T"]}},
    }
    return COUPLED_BLOCKS | write("system/coupling.yaml", {"couplings": [coupling]})


def _run(root: Path, left: int) -> dict[str, dict[str, Any]]:
    """Both participants at once, ``left`` on ``left`` processes; each region's ``T`` by centre."""
    # the participants' cases share the directory of precice-config.xml and preCICE's sockets
    (empty() | copy(CONFIG, "precice-config.xml")).build_at(root)
    processes = {"left": left, "right": 1}
    calls = {
        region: Call(
            _meshed(_participant(region), {region: _neon(n)}, root / region),
            run_case,
            np=n if n > 1 else None,
        )
        for region, n in processes.items()
    }
    ranks = run_together(calls, timeout=180)
    return {
        region: _merged(result if processes[region] > 1 else [result])[region]
        for region, result in ranks.items()
    }


def test_a_precice_participant_on_two_processes_matches_its_serial_run(tmp_path: Path) -> None:
    serial = _run(tmp_path / "1", 1)
    parallel = _run(tmp_path / "2", 2)

    for region, processes in (("left", 2), ("right", 1)):
        case = f"{region}, left on 2 processes"
        assert serial[region]["index"] == [STEPS["coupled"]], case
        assert parallel[region]["index"] == [STEPS["coupled"]] * processes, case
        assert_close(parallel[region]["centres"], serial[region]["centres"], POINTS_TOL, case)
        assert_close(parallel[region]["T"], serial[region]["T"], PRECICE_TOL, case)
        assert np.abs(serial[region]["T"] - INITIAL_T).max() > 1.0, f"{case}: T did not change"
