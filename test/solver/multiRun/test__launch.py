# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The layout of the regions on MPI ranks and the checks before a run, without MPI.

``test_regions_on_processes.py`` runs them under ``mpirun``.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _templates.regions import SPLIT_BLOCKS

from neofoam.solver.multiRun._launch import (
    SIZE_VARIABLES,
    MpiSetupError,
    RegionLayout,
    check_decomposed,
    check_on_threads,
    check_size,
    check_world,
    import_mpi,
    is_foam_case,
    launched_size,
)
from neofoam.tooling.casebuild import Pipeline, empty, write

LAYOUT = {"left": 2, "solo": 1, "right": 3}


def test_region_layout_totals_the_processes_of_all_regions() -> None:
    assert RegionLayout(LAYOUT).total == 6


def test_region_layout_puts_the_regions_on_blocks_of_ranks_in_stepping_order() -> None:
    layout = RegionLayout(LAYOUT)

    assert [layout.region_of(rank) for rank in range(6)] == [
        "left",
        "left",
        "solo",
        "right",
        "right",
        "right",
    ]


def test_region_layout_names_the_ranks_of_each_region() -> None:
    assert str(RegionLayout(LAYOUT)) == "left: ranks 0-1, solo: rank 2, right: ranks 3-5"


def test_region_layout_runs_every_region_in_its_own_world() -> None:
    layout = RegionLayout({"left": 2, "right": 1})

    assert layout.argv("left") == ["multiRun", "-parallel", "-world", "left"]
    assert layout.argv("right") == ["multiRun", "-parallel", "-world", "right"]


def test_region_layout_has_no_region_beyond_its_ranks() -> None:
    with pytest.raises(MpiSetupError, match="rank 3 runs no region"):
        RegionLayout({"left": 2, "right": 1}).region_of(3)


def test_check_size_accepts_the_processes_of_all_regions() -> None:
    check_size(RegionLayout({"left": 2, "right": 3}), 5)


def test_check_size_asks_for_the_processes_of_all_regions() -> None:
    with pytest.raises(MpiSetupError) as error:
        check_size(RegionLayout({"left": 2, "right": 3}), 4)

    assert str(error.value) == (
        "the case was started on 4 MPI processes, but the regions of "
        "system/controlDict.yaml run on 2 (left) + 3 (right) = 5; start it with "
        "mpirun -np 5, or change the regions' processes"
    )


def test_check_on_threads_accepts_every_region_on_one_process() -> None:
    check_on_threads(RegionLayout({"left": 1, "right": 1}))


def test_check_on_threads_asks_for_a_launcher_for_regions_on_several_processes() -> None:
    with pytest.raises(MpiSetupError) as error:
        check_on_threads(RegionLayout(LAYOUT))

    assert "the regions ['left', 'right'] run on more than one MPI process" in str(error.value)
    assert "start it with mpirun -np 6, or give every region processes: 1" in str(error.value)


def _foam_cases(*regions: str) -> Pipeline:
    """``regions`` as OpenFOAM mesh regions: a ``system/<region>/fvSchemes`` each."""
    case = empty()
    for region in regions:
        case = case | write(f"system/{region}/fvSchemes", {})
    return case


def _decompose(region: str, parts: int) -> Pipeline:
    """``region``'s mesh in ``processor0`` to ``processor<parts - 1>``: a ``polyMesh`` each."""
    case = empty()
    for n in range(parts):
        case = case | write(f"processor{n}/constant/{region}/polyMesh/owner", {})
    return case


def test_check_decomposed_accepts_a_processor_directory_per_process(tmp_path: Path) -> None:
    case = (_foam_cases("left") | _decompose("left", 2)).build_at(tmp_path / "case")

    check_decomposed(RegionLayout({"left": 2}), case.path)


def test_check_decomposed_wants_a_processor_directory_per_process(tmp_path: Path) -> None:
    regions = _foam_cases("left", "right") | _decompose("left", 2) | _decompose("right", 1)
    case = regions.build_at(tmp_path / "case")

    with pytest.raises(MpiSetupError) as error:
        check_decomposed(RegionLayout({"left": 2, "right": 3}), case.path)

    assert "region right runs on 3 processes, but its mesh lacks processor1, processor2" in str(
        error.value
    )
    assert "decomposePar -region right" in str(error.value)


def test_check_decomposed_refuses_more_processor_directories(tmp_path: Path) -> None:
    case = (_foam_cases("left") | _decompose("left", 3)).build_at(tmp_path / "case")

    with pytest.raises(MpiSetupError, match=r"processor2/constant/left exists"):
        check_decomposed(RegionLayout({"left": 2}), case.path)


def test_check_decomposed_wants_processor0_for_a_region_on_one_process(tmp_path: Path) -> None:
    case = _foam_cases("left").build_at(tmp_path / "case")

    with pytest.raises(MpiSetupError, match="region left runs on 1 process, but its mesh lacks"):
        check_decomposed(RegionLayout({"left": 1}), case.path)


def test_check_decomposed_says_to_mesh_an_unmeshed_case_first(tmp_path: Path) -> None:
    case = SPLIT_BLOCKS.build_at(tmp_path / "case").path
    # mpirun runs no system/preprocess.yaml: split_blocks has none of its meshes yet
    with pytest.raises(MpiSetupError, match=r"no mesh yet either: mesh the case first"):
        check_decomposed(RegionLayout({"left": 1}), case)


def test_check_decomposed_accepts_processor0_for_a_region_on_one_process(tmp_path: Path) -> None:
    case = (_foam_cases("left") | _decompose("left", 1)).build_at(tmp_path / "case")

    check_decomposed(RegionLayout({"left": 1}), case.path)


#: ``fluid`` an OpenFOAM mesh region in 2 parts, ``solid`` an external solver's region
#: (fenicsxSolid): no system/solid/fvSchemes, no decomposition
FLUID_AND_EXTERNAL_SOLID = (
    _foam_cases("fluid") | _decompose("fluid", 2) | write("constant/solid/solid.yaml", {})
)


def test_check_decomposed_leaves_a_region_that_is_no_OpenFOAM_case(tmp_path: Path) -> None:
    case = FLUID_AND_EXTERNAL_SOLID.build_at(tmp_path / "case")

    check_decomposed(RegionLayout({"fluid": 2, "solid": 1}), case.path)


@pytest.mark.parametrize(("region", "foam"), [("fluid", True), ("solid", False)])
def test_is_foam_case_tells_an_OpenFOAM_region_by_its_fv_schemes(
    tmp_path: Path, region: str, foam: bool
) -> None:
    case = FLUID_AND_EXTERNAL_SOLID.build_at(tmp_path / "case")

    assert is_foam_case(region, case.path) == foam


LAUNCHERS = [
    ({}, 1),
    ({"OMPI_COMM_WORLD_SIZE": "1"}, 1),
    ({"OMPI_COMM_WORLD_SIZE": "4"}, 4),
    ({"PMI_SIZE": "3"}, 3),
    ({"PMIX_SIZE": "5"}, 5),
    ({"SLURM_STEP_NUM_TASKS": "6", "SLURM_NTASKS": "6"}, 6),
    # an sbatch script that starts multiRun itself, on threads
    ({"SLURM_NTASKS": "6"}, 1),
]


def _launched_by(monkeypatch: pytest.MonkeyPatch, variables: dict) -> None:
    """The launcher's environment is ``variables`` alone."""
    for variable in (*SIZE_VARIABLES, "SLURM_NTASKS"):
        monkeypatch.delenv(variable, raising=False)
    for variable, value in variables.items():
        monkeypatch.setenv(variable, value)


@pytest.mark.parametrize(("variables", "size"), LAUNCHERS)
def test_launched_size_reads_the_launcher(
    monkeypatch: pytest.MonkeyPatch, variables: dict, size: int
) -> None:
    _launched_by(monkeypatch, variables)

    assert launched_size() == size


def test_import_mpi_names_the_extra_without_mpi4py(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")

    with pytest.raises(ImportError, match=r"2 MPI processes, but mpi4py .* neofoam\[mpi\]"):
        import_mpi()


def test_check_world_names_a_neon_built_without_mpi_communicator_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # such a NeoN binds no default_communicator
    monkeypatch.setitem(sys.modules, "neon._neon", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "pybFoam", raising=False)

    with pytest.raises(
        MpiSetupError, match="region left: NeoN was built without MPI communicator support"
    ):
        check_world("left", SimpleNamespace(rank=0, size=1))
