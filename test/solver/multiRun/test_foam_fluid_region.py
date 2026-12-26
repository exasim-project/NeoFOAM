# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The pybFoam ``incompressibleFluid`` as a multiRun region, beside a region without VTKHDF.

The case is ``BUOYANT_REGION`` (``test/_templates/neon_fluid.py``: two closed boxes at rest;
see ``incompressibleFluidNeoN/test_mesh_region.py``) with ``FOAM_FLUID`` written over it:
``fluid`` runs ``incompressibleFluid`` on its mesh region, ``meter`` the test-only
``probe``, one step of 1 s, and a ``vtkhdf`` block. ``region0`` has 4 cells and no ``T``;
``fluid`` is a column of 3 unit cells with the Boussinesq model and ``T = 310`` K, so it
stays at rest with ``p_rgh = 0`` and ``p = rhok g.y`` at the cell centres, ``rhok = 1 - 3e-3
(310 - 300) = 0.97``: ``(-4.75785, -14.27355, -23.78925)``, up to the linear solver (1e-12
on fields of order 10; 1e-9). The tolerances are fractions of the field's peak, under that
1e-9: ``p`` 4e-11 of 23.79, ``T`` 3e-12 of 310 K. A run on ``region0``'s mesh or files
gives 4 cells, no ``T`` or another ``p``. ``probe`` writes no VTKHDF, so the case index
joins ``fluid`` alone and the run warns about ``meter``. ``_helpers.run`` runs the case in
a process of its own: one ``Foam::Time`` per process.
"""

import importlib
import warnings
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.neon_fluid import BUOYANT_REGION
from vtkmodules.vtkIOHDF import vtkHDFReader

from neofoam.tooling.casebuild import CaseDir, write
from solver.multiRun.probe_solver import probe

MULTI_RUN = importlib.import_module("neofoam.solver.multiRun.multiRun")

#: ``fluid`` runs ``incompressibleFluid``, ``meter`` an uncoupled probe (x = 1) without
#: VTKHDF output; one step of 1 s.
FOAM_FLUID = (
    BUOYANT_REGION
    | write(
        "system/controlDict.yaml",
        {
            "endTime": 1.0,
            "deltaT": 1.0,
            "participants": {"fluid": "incompressibleFluid", "meter": "probe"},
            "vtkhdf": {"fields": ["p", "T"], "patches": False},
        },
    )
    | write("constant/meter/probe.yaml", {"offset": 1.0})
)

FLUID_P = np.array([-4.75785, -14.27355, -23.78925])
FLUID_T = np.full(3, 310.0)
P_TOL = 4e-11
T_TOL = 3e-12


def run_foam_fluid() -> dict[str, Any]:
    """The ``fluid`` region's cell values of ``p`` and ``T`` after multiRun, and its warnings."""
    # the test-only probe is resolved by name, as the package's conftest does in-process
    resolve = MULTI_RUN.resolve_solver
    MULTI_RUN.resolve_solver = lambda name: probe if name == "probe" else resolve(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        contexts = MULTI_RUN.run()
    fields = contexts["fluid"].fields
    return {
        "p": np.asarray(fields["p"].internalField()).copy(),
        "T": np.asarray(fields["T"].internalField()).copy(),
        "warnings": [str(warning.message) for warning in caught],
    }


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """``FOAM_FLUID`` with both regions meshed."""
    case = FOAM_FLUID.build_at(tmp_path_factory.mktemp("foam") / "case")
    for region_args in ([], ["-region", "fluid"]):
        run(case, tool("blockMesh", *region_args))
    return case


@pytest.fixture(scope="module")
def fluid(case: CaseDir) -> dict[str, Any]:
    """What the run computed in its ``fluid`` region, and its warnings."""
    return run(case, run_foam_fluid)


def test_foam_fluid_region_solves_on_the_region_s_mesh(fluid: dict[str, Any]) -> None:
    assert len(fluid["p"]) == 3


def test_foam_fluid_region_starts_from_the_region_s_fields(fluid: dict[str, Any]) -> None:
    assert_close(fluid["T"], FLUID_T, T_TOL, "foam_fluid, T")


def test_foam_fluid_region_solves_the_region_s_buoyancy(fluid: dict[str, Any]) -> None:
    assert_close(fluid["p"], FLUID_P, P_TOL, "foam_fluid, p")


def test_foam_fluid_region_writes_into_the_region_s_time_directory(
    case: CaseDir, fluid: dict[str, Any]
) -> None:
    time_dir = case.path / "1"

    assert [path.name for path in time_dir.iterdir() if path.is_file()] == []
    assert {"p", "T", "U"} <= {path.name for path in (time_dir / "fluid").iterdir()}


def test_vtkhdf_case_index_joins_the_regions_that_write_vtkhdf(
    case: CaseDir, fluid: dict[str, Any]
) -> None:
    reader = vtkHDFReader()
    reader.SetFileName(str(case.path / "VTK" / "case.vtkhdf"))
    reader.Update()

    assert reader.GetOutput().GetNumberOfPartitionedDataSets() == 1


def test_vtkhdf_case_index_warns_about_a_region_without_vtkhdf(fluid: dict[str, Any]) -> None:
    assert fluid["warnings"] == [
        "vtkhdf: the regions ['meter'] wrote no VTKHDF files; VTK/case.vtkhdf leaves them out"
    ]
