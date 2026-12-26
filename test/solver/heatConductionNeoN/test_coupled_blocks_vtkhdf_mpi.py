# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupledBlocks tutorial with VTKHDF output under ``mpirun``: ``left`` on two processes.

``VTKHDF_MPI`` puts ``left`` on two processes (split in x,
two cells of its four per process) and ``right`` on one, so ``multiRun`` runs on
three. Every rank of a region writes its piece into the region's files through
collective HDF5, one part per rank, on the region's communicator; the interface
patch of ``left`` lies on its second piece only, so its first part is empty. The
fields are compressed by default, so the collective writer writes filtered datasets.
The values are the steady profile of :mod:`test_coupled_blocks` (its ``T_TOL``: the linear
solver and the coupling's convergence), read from the case index by VTK. multiRun runs under
``_helpers.run`` with ``np``.
"""

import h5py
import numpy as np
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.heat import COUPLED_BLOCKS
from _templates.regions import decompose
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOHDF import vtkHDFReader

from neofoam.tooling.casebuild import CaseDir, patch
from solver.heatConductionNeoN._runs import build_meshed, run_multi_run
from solver.heatConductionNeoN.test_coupled_blocks import STEADY_T, T_TOL

pytest.importorskip("mpi4py", reason="needs mpi4py (the extra neofoam[mpi])")

VTKHDF_MPI = (
    COUPLED_BLOCKS
    | patch(
        "system/controlDict.yaml",
        {"participants.left": {"solver": "heatConductionNeoN", "processes": 2}, "vtkhdf": {}},
    )
    | decompose("left", 2, axis=0)
    | decompose("right", 1)
)


@pytest.fixture(scope="module")
def blocks(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    path = tmp_path_factory.mktemp("vtkhdf_mpi") / "case"
    case = build_meshed(VTKHDF_MPI, path, "left", "right")
    for region in ("left", "right"):
        run(case, tool("decomposePar", "-region", region))
    run(case, run_multi_run, np=3)
    return case


def test_vtkhdf_mpi_stores_compressed_float64_by_default(blocks: CaseDir) -> None:
    with h5py.File(blocks.path / "VTK" / "left" / "internalMesh.vtkhdf", "r") as f:
        T = f["VTKHDF/CellData/T"]
        assert (T.dtype, T.compression, T.shuffle) == (np.float64, "gzip", True)


@pytest.mark.parametrize(
    ("file", "cells"),
    [
        pytest.param("left/internalMesh.vtkhdf", [6, 6], id="left-cells"),
        pytest.param("left/patches/interface.vtkhdf", [0, 3], id="left-interface"),
        pytest.param("right/internalMesh.vtkhdf", [30], id="right-cells"),
    ],
)
def test_vtkhdf_mpi_writes_a_part_per_rank_of_the_region(
    blocks: CaseDir, file: str, cells: list[int]
) -> None:
    with h5py.File(blocks.path / "VTK" / file, "r") as f:
        assert list(f["VTKHDF/NumberOfCells"]) == cells


@pytest.mark.parametrize("region", ["left", "right"])
def test_vtkhdf_mpi_case_index_reaches_the_steady_profile(blocks: CaseDir, region: str) -> None:
    reader = vtkHDFReader()
    reader.SetFileName(str(blocks.path / "VTK" / "case.vtkhdf"))
    # no UpdateInformation first: VTK 9.7's reader then reads a collection's first step
    reader.UpdateTimeStep(2.0e6)
    collection = reader.GetOutput()
    assembly = collection.GetDataAssembly()
    node = assembly.GetFirstNodeByPath(f"/assembly/{region}/internalMesh")
    (index,) = assembly.GetDataSetIndices(node, False)
    pieces = collection.GetPartitionedDataSet(index)

    T = [
        vtk_to_numpy(pieces.GetPartition(k).GetCellData().GetArray("T"))
        for k in range(pieces.GetNumberOfPartitions())
    ]

    # the pieces' cells are not in blockMesh order: compare the sorted values
    assert_close(
        np.sort(np.concatenate(T)),
        np.sort(STEADY_T[region]),
        T_TOL,
        f"vtkhdfBlocksMpi/{region}: T at 2e6 s",
    )
