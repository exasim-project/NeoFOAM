# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupledBlocks tutorial (``multiRun``) with ``vtkhdf:`` in its controlDict.yaml.

``vtkhdf: {}`` turns the VTKHDF output on with its defaults:
each region writes ``VTK/<region>/internalMesh.vtkhdf`` and a file per patch but the
``empty`` ``frontAndBack`` (float64, compressed at level 1), at the start (350 K
everywhere, ``0/<region>/T``) and at both write times, and ``VTK/case.vtkhdf`` joins
them. Each step of 1e6 s is the steady profile of :mod:`test_coupled_blocks` (its
``STEADY_T`` to its ``T_TOL``, 2.5e-9 of the peak: the linear solver and the coupling's
convergence). The case index is read with VTK's own ``vtkHDFReader``, as ParaView opens
it. Each multiRun is a process of its own (``_helpers.run``).

The restart continues the finished run from its last time to 3e6 s (``startTime: 2e6``
in controlDict.yaml for the time loop, ``startFrom latestTime`` in controlDict for the
fields): the files keep their three steps and add one, and the index has four.
"""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import COUPLED_BLOCKS
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline
from vtkmodules.vtkIOHDF import vtkHDFReader

from neofoam.tooling.casebuild import CaseDir, patch
from solver.heatConductionNeoN._runs import build_meshed, run_multi_run
from solver.heatConductionNeoN.test_coupled_blocks import STEADY_T, T_TOL

TIMES = (0.0, 1.0e6, 2.0e6)
PATCHES = ["interface", "outer", "walls"]


@pytest.fixture(scope="module")
def blocks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case = build_meshed(
        COUPLED_BLOCKS | patch("system/controlDict.yaml", vtkhdf={}),
        tmp_path_factory.mktemp("vtkhdf") / "case",
        "left",
        "right",
    )
    run(case, run_multi_run)
    return case.path


@pytest.fixture(scope="module")
def restarted(blocks: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    restart = (
        CaseDir(blocks)
        | patch("system/controlDict", startFrom="latestTime")
        | patch("system/controlDict.yaml", startTime=2.0e6, endTime=3.0e6)
    )
    case = restart.build_at(tmp_path_factory.mktemp("restart") / "case")
    run(case, run_multi_run)
    return case.path


def _reader(path: Path, time: float) -> Any:
    """VTK's reader of ``path`` at ``time``."""
    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    # no UpdateInformation first: VTK 9.7's reader then reads a collection's first step
    reader.UpdateTimeStep(time)
    return reader


def _times(reader: Any) -> tuple[float, ...]:
    """The times the reader offers."""
    return reader.GetOutputInformation(0).Get(vtkStreamingDemandDrivenPipeline.TIME_STEPS())


def _region_T(reader: Any, region: str) -> np.ndarray:
    """``T`` of the cells of ``region`` in the collection the reader read."""
    collection = reader.GetOutput()
    assembly = collection.GetDataAssembly()
    node = assembly.GetFirstNodeByPath(f"/assembly/{region}/internalMesh")
    (index,) = assembly.GetDataSetIndices(node, False)
    return vtk_to_numpy(collection.GetPartition(index, 0).GetCellData().GetArray("T"))


@pytest.mark.parametrize("region", ["left", "right"])
def test_vtkhdf_region_writes_its_patches_but_the_empty_one(blocks: Path, region: str) -> None:
    patches = sorted(p.stem for p in (blocks / "VTK" / region / "patches").glob("*.vtkhdf"))

    assert patches == PATCHES


def test_vtkhdf_region_stores_compressed_float64_by_default(blocks: Path) -> None:
    with h5py.File(blocks / "VTK" / "left" / "internalMesh.vtkhdf", "r") as f:
        T = f["VTKHDF/CellData/T"]
        assert (T.dtype, T.compression, T.compression_opts) == (np.float64, "gzip", 1)


def test_vtkhdf_case_index_has_the_start_and_both_write_times(blocks: Path) -> None:
    reader = _reader(blocks / "VTK" / "case.vtkhdf", TIMES[0])

    assert _times(reader) == TIMES


@pytest.mark.parametrize("region", ["left", "right"])
def test_vtkhdf_case_index_starts_at_the_initial_T(blocks: Path, region: str) -> None:
    T = _region_T(_reader(blocks / "VTK" / "case.vtkhdf", TIMES[0]), region)

    np.testing.assert_array_equal(T, 350.0, err_msg=f"vtkhdfBlocks/{region}: T at the start")


@pytest.mark.parametrize("region", ["left", "right"])
def test_vtkhdf_case_index_reaches_the_steady_profile(blocks: Path, region: str) -> None:
    T = _region_T(_reader(blocks / "VTK" / "case.vtkhdf", TIMES[2]), region)

    assert_close(T, STEADY_T[region], T_TOL, f"vtkhdfBlocks/{region}: T at 2e6 s")


def test_vtkhdf_restart_adds_its_time_to_the_case_index(restarted: Path) -> None:
    reader = _reader(restarted / "VTK" / "case.vtkhdf", 3.0e6)

    assert _times(reader) == (*TIMES, 3.0e6)


def test_vtkhdf_restart_continues_at_the_steady_profile(restarted: Path) -> None:
    T = _region_T(_reader(restarted / "VTK" / "case.vtkhdf", 3.0e6), "left")

    assert_close(T, STEADY_T["left"], T_TOL, "vtkhdfBlocks/left: T at 3e6 s after the restart")
