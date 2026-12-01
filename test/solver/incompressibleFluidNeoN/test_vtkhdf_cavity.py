# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``incompressibleFluidNeoN`` with a ``vtkhdf:`` block writes the cavity as VTKHDF.

The lid-driven cavity of ``test/setup_pimple`` (20x20x1 cells, deltaT 0.005) runs
two steps, writing each, with ``cases/vtkhdfCavity/system/controlDict.yaml`` over it:
the default fields (those the time directories get, plus the turbulence model's
``nut``) stored as float32. The writer is tested in NeoN (``neon.vtkhdf``); here the
NeoN solver's part: its fields and ``nut`` by default, the step times, and ``p``
equal to the time directory's rounded to float32 (``rtol=1e-6``: float32's 2^-24 and
the time directory's ASCII ``writePrecision 15``). The run is a subprocess: NeoN/Kokkos
and OpenFOAM keep per-process state.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from neofoam.tooling.casebuild import CaseDir, block_mesh, from_template, patch

SETUP_PIMPLE = Path(__file__).parents[2] / "setup_pimple"
OVERLAY = Path(__file__).parent / "cases" / "vtkhdfCavity"


@pytest.fixture(scope="module")
def cavity(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """The cavity run two steps by incompressibleFluidNeoN with VTKHDF output."""
    case = (
        from_template(SETUP_PIMPLE)
        | patch("system/controlDict", endTime=0.01, writeInterval=1)
        | block_mesh()
    ).build_at(tmp_path_factory.mktemp("vtkhdf") / "cavity")
    shutil.copytree(OVERLAY, case.path, dirs_exist_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from neofoam.solver.incompressibleFluidNeoN import run;"
            " run(['incompressibleFluidNeoN'])",
        ],
        cwd=case.path,
        env={**os.environ, "FOAM_SIGFPE": "false"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"{result.stdout[-2000:]}\n{result.stderr[-3000:]}"
    return case


def test_vtkhdf_neon_cavity_writes_its_fields_and_nut(cavity: CaseDir) -> None:
    with h5py.File(cavity.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        names = sorted(f["VTKHDF/CellData"])

    assert names == ["U", "nut", "p"]


def test_vtkhdf_neon_cavity_has_a_step_per_write_time_and_the_start(cavity: CaseDir) -> None:
    with h5py.File(cavity.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        times = f["VTKHDF/Steps/Values"][()]

    assert_allclose(times, [0.0, 0.005, 0.01], rtol=1e-12, err_msg="NeoN cavity: step times")


def test_vtkhdf_neon_cavity_stores_p_as_float32(cavity: CaseDir) -> None:
    expected = cavity.read_field("p", time="0.01")

    with h5py.File(cavity.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        p = f["VTKHDF/CellData/p"]
        start = f["VTKHDF/Steps/CellDataOffsets/p"][-1]
        dtype, written = p.dtype, p[start : start + len(expected)]

    assert dtype == np.float32
    assert_allclose(written, expected, rtol=1e-6, atol=1e-6 * np.abs(expected).max(),
                    err_msg="NeoN cavity: p at 0.01")  # fmt: skip
