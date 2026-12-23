# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleFluidNeoN as the region of a multiRun case: it runs on its mesh region.

The lid-driven cavity (``CASES["setup_pimple"]``) runs twice: as a single-region case, and
as the mesh region ``fluid`` of a multiRun case whose ``system/controlDict.yaml`` gives
the same times. The region reads every file from ``constant/fluid``, ``system/fluid``
and ``0/fluid``, so both runs do the same arithmetic on the same binary: ``U`` and
``p`` agree to round-off, ``ROUND_OFF_TOL`` of their peak. Each run is a process of its own
(``_helpers.run``): Kokkos and ``Foam::Time`` are per process.
"""

import shutil
from pathlib import Path

import pytest
from _cases.cpp import CASES
from _compare import assert_close
from _helpers import run
from _solver_cases import solve_neon_case

from neofoam.solver.multiRun import run as multi_run
from neofoam.tooling.casebuild import CaseDir, block_mesh, empty, patch, write

END_TIME = 0.05
WRITE_INTERVAL = 10  # END_TIME / deltaT 0.005
#: the multiRun case around the region: the cavity as its region fluid/, on the times of the
#: single-region run
MULTI_RUN = empty() | write(
    "system/controlDict.yaml",
    {
        "endTime": END_TIME,
        "deltaT": 0.005,
        "writeControl": "timeStep",
        "writeInterval": WRITE_INTERVAL,
        "participants": {"fluid": "incompressibleFluidNeoN"},
    },
)
#: A fraction of the field's peak (see the module docstring).
ROUND_OFF_TOL = 1e-12


def _as_region(case: Path, multi: Path, region: str) -> None:
    """The single-region case ``case`` as the mesh region ``region`` of ``multi``."""
    for directory in ("constant", "0"):
        shutil.copytree(case / directory, multi / directory / region)
    own = shutil.ignore_patterns("controlDict")
    shutil.copytree(case / "system", multi / "system" / region, ignore=own)
    shutil.copy(case / "system" / "controlDict", multi / "system")


def _region_view(multi: Path, region: str, time: str, view: Path) -> CaseDir:
    """The files of ``multi``'s mesh region ``region`` at ``time``, as a single-region case."""
    shutil.copytree(multi / "system" / region, view / "system")
    shutil.copy(multi / "system" / "controlDict", view / "system")
    shutil.copytree(multi / "constant" / region, view / "constant")
    shutil.copytree(multi / time / region, view / time)
    return CaseDir(view)


def run_multi_run() -> None:
    """Run multiRun on the case in the cwd; its regions write their fields."""
    multi_run()


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[CaseDir, CaseDir]:
    """The single-region cavity and the multiRun case's ``fluid`` region, both run."""
    root = tmp_path_factory.mktemp("region")
    cavity = (
        CASES["setup_pimple"]
        | patch("system/controlDict", endTime=END_TIME, writeInterval=WRITE_INTERVAL)
        | block_mesh()
    )
    single = cavity.build_at(root / "single")
    multi = MULTI_RUN.build_at(root / "multi")
    _as_region(cavity.build_at(root / "cavity").path, multi.path, "fluid")
    run(single, solve_neon_case)
    run(multi, run_multi_run)
    return single, _region_view(root / "multi", "fluid", str(END_TIME), root / "fluid")


@pytest.mark.parametrize("field", ["U", "p"])
def test_a_region_runs_as_the_single_region_case(runs: tuple[CaseDir, CaseDir], field: str) -> None:
    single, region = runs

    expected = single.read_field(field, time=str(END_TIME))
    result = region.read_field(field, time=str(END_TIME))

    assert_close(result, expected, ROUND_OFF_TOL, f"cavity as region fluid, {field}")
