# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun meshes an unmeshed case with its system/preprocess.yaml, then runs it.

``SPLIT_BLOCKS`` (``_templates/regions.py``) has no mesh: its ``system/preprocess.yaml``
blockMeshes two 4 x 3 blocks, each its own cellZone, splits them into the mesh regions
``left`` and ``right`` (wall interfaces), checks both and restores ``0.orig/<region>`` to
``0/<region>``. Then the two heatConductionNeoN regions run coupled Dirichlet-Neumann:
``left`` (``k = 1``, 400 K at x = 0) and ``right`` (``k = 3``, 300 K at x = 2). A time
step of 1e6 s is long against the diffusion time, so each step is the steady profile,
the interface at ``k_l (400 - T_i) = k_r (T_i - 300)``, so 325 K. FV is exact on a
linear profile, so the tolerance covers only the linear solver (1e-12) and the coupling's
convergence (relative 1e-10): ``T_TOL`` = 2.5e-9 of the 400 K peak (1e-6 K). Each run is a
process of its own (``_helpers.run``): Kokkos and ``Foam::Time`` are per process.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.regions import SPLIT_BLOCKS

from neofoam.solver.multiRun import run as multi_run
from neofoam.tooling.casebuild import CaseDir

END_TIME = "2e+06"
# per cell in blockMesh order (x fastest): 400 - 75 x on left, 325 - 25 (x - 1) on right
STEADY_T = {
    "left": np.array([390.625, 371.875, 353.125, 334.375] * 3),
    "right": np.array([321.875, 315.625, 309.375, 303.125] * 3),
}
#: A fraction of the 400 K peak (see the module docstring).
T_TOL = 2.5e-9


def run_multi_run() -> dict[str, np.ndarray]:
    """Each region's ``T`` after multiRun on the case in the cwd."""
    regions = multi_run()
    return {
        name: np.asarray(ctx.fields["T"].internal_vector().copy_to_host()).copy()
        for name, ctx in regions.items()
    }


@pytest.fixture(scope="module")
def meshed(tmp_path_factory: pytest.TempPathFactory) -> tuple[CaseDir, dict[str, np.ndarray]]:
    """``SPLIT_BLOCKS`` after one multiRun from clean, and each region's ``T``."""
    case = SPLIT_BLOCKS.build_at(tmp_path_factory.mktemp("meshed") / "case")
    return case, run(case, run_multi_run)


@pytest.mark.parametrize("region", ["left", "right"])
def test_multirun_meshes_and_runs_a_clean_case(
    meshed: tuple[CaseDir, dict[str, np.ndarray]], region: str
) -> None:
    _case, T = meshed

    assert_close(T[region], STEADY_T[region], T_TOL, f"split_blocks/{region} T")


def test_multirun_reuses_the_mesh_on_a_rerun(
    meshed: tuple[CaseDir, dict[str, np.ndarray]], tmp_path: Path
) -> None:
    case = CaseDir(shutil.copytree(meshed[0].path, tmp_path / "case"))
    shutil.rmtree(case.path / END_TIME)
    points = case.path / "constant" / "left" / "polyMesh" / "points"
    meshed_at = points.stat().st_mtime_ns

    run(case, run_multi_run)

    assert points.stat().st_mtime_ns == meshed_at
    assert (case.path / END_TIME / "left" / "T").is_file()


def test_multirun_does_not_mesh_without_preprocess_yaml(tmp_path: Path) -> None:
    case = SPLIT_BLOCKS.build_at(tmp_path / "case")
    (case.path / "system" / "preprocess.yaml").unlink()

    # the regions start as before, on no mesh: OpenFOAM's own error stops them
    with pytest.raises(pytest.fail.Exception):
        run(case, run_multi_run)

    assert 'Cannot find file "points"' in (case.path / "log.run_multi_run").read_text()
    assert not (case.path / "constant" / "left" / "polyMesh").exists()
