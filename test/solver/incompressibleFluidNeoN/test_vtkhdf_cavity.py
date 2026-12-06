# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``incompressibleFluidNeoN`` with a ``vtkhdf:`` block writes the cavity as VTKHDF.

The lid-driven cavity of ``CASES["setup_pimple"]`` (20x20x1 cells, deltaT 0.005) runs
two steps, writing each, with a ``system/controlDict.yaml`` whose ``vtkhdf:`` block asks for
the default fields (those the time directories get, plus the turbulence model's
``nut``) stored as float32. The writer is tested in NeoN (``neon.vtkhdf``); here the
NeoN solver's part: its fields and ``nut`` by default, the step times, and ``p``
equal to the time directory's rounded to float32 (``assert_close`` at ``1e-6`` of the
peak: float32 rounds each entry by at most 2^-24 ~ 6e-8 of itself, the time directory's
ASCII ``writePrecision 16`` adds ~1e-16). The run is a process of its own
(``_helpers.run``): NeoN/Kokkos and OpenFOAM keep per-process state.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from _cases.cpp import CASES
from _compare import assert_close
from _helpers import Run, run
from _solver_cases import solve_neon_case
from numpy.testing import assert_allclose

from neofoam.tooling.casebuild import block_mesh, patch, write


@pytest.fixture(scope="module")
def solved(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The cavity run two steps by incompressibleFluidNeoN with VTKHDF output."""
    case = (
        CASES["setup_pimple"]
        | patch("system/controlDict", endTime=0.01, writeInterval=1)
        | block_mesh()
        | write("system/controlDict.yaml", {"vtkhdf": {"precision": "f32"}})
    ).build_at(tmp_path_factory.mktemp("vtkhdf") / "cavity")
    return run(case, solve_neon_case)


def test_vtkhdf_neon_cavity_writes_its_fields_and_nut(solved: Run) -> None:
    with h5py.File(solved.case.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        names = sorted(f["VTKHDF/CellData"])

    assert names == ["U", "nut", "p"]


def test_vtkhdf_neon_cavity_has_a_step_per_write_time_and_the_start(solved: Run) -> None:
    with h5py.File(solved.case.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        times = f["VTKHDF/Steps/Values"][()]

    assert_allclose(times, [0.0, 0.005, 0.01], rtol=1e-12, err_msg="NeoN cavity: step times")


def test_vtkhdf_neon_cavity_stores_p_as_float32(solved: Run) -> None:
    expected = solved.at(0.01).p

    with h5py.File(solved.case.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        p = f["VTKHDF/CellData/p"]
        start = f["VTKHDF/Steps/CellDataOffsets/p"][-1]
        dtype, written = p.dtype, p[start : start + len(expected)]

    assert dtype == np.float32
    assert_close(written, expected, 1e-6, "NeoN cavity: p at 0.01")
