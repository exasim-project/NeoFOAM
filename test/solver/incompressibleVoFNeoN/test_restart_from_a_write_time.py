# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN restarted from a write time continues the run it was written by.

``tutorials/damBreak`` (blockMesh + setFields, ``sigma 0``, fixed ``deltaT 1e-3``, Serial)
runs to ``t = 0.02`` in one go, and to ``t = 0.01`` followed by a restart from that
directory (``startFrom latestTime``) to ``t = 0.02``. ``writeFormat binary`` writes the
doubles exactly, so the restart reads the state the first run left. interFoam writes
``phi`` and its restart reads it (createPhi.H); without it the restart rebuilds ``phi``
as ``flux(U)``, which differs from the projected flux, and the two runs part far above
round-off (alpha.water by up to 0.01 at ``t = 0.02``, measured).

Each run is a NeoN process (one Kokkos runtime each). On Serial the steps are the same
operations on the same doubles, so the fields agree to round-off (``_RTOL``, 1e-12 for a
sum over 3,000 cells).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neofoam.io import DictFile

from ..incompressibleFluid.comparison_helpers import read_internal_fields, setup_case

_TUTORIAL = Path(__file__).parents[3] / "tutorials" / "damBreak"
_FIELDS = ["alpha.water", "p_rgh", "U"]
_RTOL = 1e-12


def _staged(case: Path, end_time: float) -> Path:
    setup_case(_TUTORIAL, case, end_time, write_interval=0.01, run_setfields=True)
    transport = DictFile(case / "constant" / "transportProperties")
    transport.set("sigma", 0)
    transport.write()
    control = DictFile(case / "system" / "controlDict")
    control.set("adjustTimeStep", "no")
    control.set("deltaT", 1e-3)
    control.set("writeFormat", "binary")
    control.set("executor", "Serial")
    control.write()
    # test_damBreak_comparison's matrix solvers: NeoN's Ic for DIC fails on this matrix.
    solution = DictFile(case / "system" / "fvSolution")
    for name in ("p_rgh", "p_rghFinal"):
        solution.set(("solvers", name, "preconditioner"), "diagonal")
    solution.set(("solvers", '"alpha.water.*"', "solver"), "PBiCGStab")
    solution.set(("solvers", '"alpha.water.*"', "preconditioner"), "diagonal")
    solution.write()
    return case


def _solve(case: Path, log_name: str) -> None:
    log_path = case / log_name
    with log_path.open("w") as log:
        completed = subprocess.run(
            [sys.executable, "-m", "neofoam.cli.app", "solver", "incompressiblevofneon"],
            cwd=case,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    assert completed.returncode == 0, f"{case}: {log_path.read_text()[-4000:]}"


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The continuous run to 0.02 and the one restarted at 0.01."""
    work_dir = tmp_path_factory.mktemp("restart")
    continuous = _staged(work_dir / "continuous", end_time=0.02)
    _solve(continuous, "log.continuous")
    restarted = _staged(work_dir / "restarted", end_time=0.01)
    _solve(restarted, "log.first")
    control = DictFile(restarted / "system" / "controlDict")
    control.set("startFrom", "latestTime")
    control.set("endTime", 0.02)
    control.write()
    _solve(restarted, "log.restart")
    return continuous, restarted


def test_the_first_run_writes_phi(runs: tuple[Path, Path]) -> None:
    _, restarted = runs

    assert (restarted / "0.01" / "phi").is_file()


def test_the_restart_reproduces_the_continuous_run(runs: tuple[Path, Path]) -> None:
    continuous, restarted = runs

    ours = read_internal_fields(restarted, restarted / "0.02", _FIELDS)
    expected = read_internal_fields(continuous, continuous / "0.02", _FIELDS)

    for name in _FIELDS:
        np.testing.assert_allclose(
            ours[name],
            expected[name],
            rtol=_RTOL,
            atol=_RTOL * float(np.abs(expected[name]).max()),
            err_msg=f"damBreak restarted at 0.01, {name} at 0.02",
        )
