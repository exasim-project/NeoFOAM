# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Study.run`` (export, then Snakemake): the fake mesh study, and the cavity solved with NeoN.

Each study runs once per module (a fixture) from its ``study.py``, as a user runs it;
Snakemake is the optional ``verification`` extra. ``mesh_study`` takes ``n20`` twice
and ``coarse`` once, so ``n40`` and ``fine`` must never run; each mesh run calls
``cp`` twice, so its two logs must differ; its solve template holds a file ``mesh``
that the taken mesh folder replaces. ``cavity_study`` solves two rows (n = 10, 20) to
``endTime`` 1 s (also the only write time): short, yet long enough for the lid to drag
the flow below it. The solver and the centreline script run as subprocesses (``run``
steps), so no ``Foam::Time`` is built here. The plot itself is not inspected: its
existence proves the final function ran after both runs wrote their ``centreline.csv``.
"""

import runpy
from pathlib import Path

import pytest

from neofoam.io import DictFile
from neofoam.tooling.casebuild import from_template, param, run
from neofoam.tooling.study import Runs, Study
from neofoam.tools.block_mesh import BlockMeshDictConfig

pytest.importorskip("snakemake")

CASES = Path(__file__).parent / "cases"
MESH_STUDY = CASES / "mesh_study"
CAVITY_STUDY = CASES / "cavity_study"
MPI_STUDY = CASES / "mpi_study"


def _run(folder: Path, dest: Path) -> Runs:
    study: Study = runpy.run_path(str(folder / "study.py"), run_name="study")["study"]
    return study.run(dest, jobs=2)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Runs]:
    """The work folder of the mesh study and the runs ``Study.run`` returned."""
    work = tmp_path_factory.mktemp("mesh_study")
    return work, _run(MESH_STUDY, work)


@pytest.fixture(scope="module")
def cavity(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The work folder of the cavity study."""
    work = tmp_path_factory.mktemp("cavity_study")
    _run(CAVITY_STUDY, work)
    return work


def test_run_runs_only_the_upstream_runs_a_later_run_takes_from(mesh: tuple[Path, Runs]) -> None:
    work, _ = mesh
    built = sorted(p.relative_to(work / "runs").as_posix() for p in work.glob("runs/*/*"))
    assert built == ["hex/n20", "solve/r1", "solve/r2", "solve/r3", "tet/coarse"]


@pytest.mark.parametrize("taken", ["mesh/kind", "kind"])
def test_run_copies_each_taken_path_from_the_run_its_column_names(
    mesh: tuple[Path, Runs], taken: str
) -> None:
    work, _ = mesh
    assert (work / "runs" / "solve" / "r2" / taken).read_text() == "tet mesh\n"


@pytest.mark.parametrize(("run", "made"), [("hex/n20", "20"), ("tet/coarse", "0.1")])
def test_run_fills_params_into_run_args(mesh: tuple[Path, Runs], run: str, made: str) -> None:
    work, _ = mesh
    assert (work / "runs" / run / made).is_file()


def test_run_replaces_the_study_dir_in_run_args(mesh: tuple[Path, Runs]) -> None:
    work, _ = mesh
    copied = work / "runs" / "solve" / "r1" / "table.csv"
    assert copied.read_text() == (MESH_STUDY / "solve.csv").read_text()


def test_run_passes_quotes_backslashes_and_empty_args_as_written(mesh: tuple[Path, Runs]) -> None:
    work, _ = mesh
    assert (work / "runs" / "solve" / "r1" / "printed").read_text() == '"""|x\n'


def test_run_patches_params_into_template_entries(mesh: tuple[Path, Runs]) -> None:
    work, _ = mesh
    settings = DictFile(work / "runs" / "solve" / "r3" / "system" / "settings")
    assert settings.get[float]("endTime") == pytest.approx(2.0)


def test_run_logs_each_run_step_in_a_file_of_its_own(mesh: tuple[Path, Runs]) -> None:
    work, _ = mesh
    logs = sorted(p.name for p in (work / "runs" / "hex" / "n20").glob("log.*"))
    assert logs == ["log.cp", "log.cp.2", "log.touch"]


def test_run_calls_the_final_function_over_the_last_stage(mesh: tuple[Path, Runs]) -> None:
    work, _ = mesh
    assert (work / "summary.csv").read_text().splitlines() == [
        "id,workflow,mesh,end",
        "r1,solve,n20,1",
        "r2,solve,coarse,1",
        "r3,solve,n20,2",
    ]


def test_run_returns_the_runs_of_the_last_stage(mesh: tuple[Path, Runs]) -> None:
    work, runs = mesh
    assert [run["path"] for run in runs] == [
        str(work / "runs" / "solve" / i) for i in ("r1", "r2", "r3")
    ]


@pytest.mark.parametrize("case", ["n10", "n20"])
def test_cavity_study_solves_every_row_to_end_time(cavity: Path, case: str) -> None:
    assert (cavity / "runs" / "cavity" / case / "1" / "U").is_file()


@pytest.mark.parametrize(("case", "lines"), [("n10", 11), ("n20", 21)])
def test_cavity_study_writes_a_centreline_point_per_row_of_cells(
    cavity: Path, case: str, lines: int
) -> None:
    profile = (cavity / "runs" / "cavity" / case / "centreline.csv").read_text().splitlines()
    assert (profile[0], len(profile)) == ("y,Ux", lines)


def test_cavity_study_lays_params_over_the_template_configs(cavity: Path) -> None:
    written = BlockMeshDictConfig.load(case_dir=cavity / "runs" / "cavity" / "n10")
    template = BlockMeshDictConfig.load(case_dir=CAVITY_STUDY / "template")
    assert (written.blocks[0].cells, written.blocks[0].vertices) == (
        (10, 10, 1),
        template.blocks[0].vertices,
    )


def test_cavity_study_final_function_plots_the_profiles(cavity: Path) -> None:
    assert (cavity / "compare.png").is_file()


def test_run_rejects_a_run_needing_more_cores_than_jobs(tmp_path: Path) -> None:
    solve = (from_template("case") | run("mpirun", "-np", "{threads}", np=param("np"))).over(
        "mpi.csv"
    )
    with pytest.raises(ValueError, match="a run needs np=4 cores: run the study with jobs >= 4"):
        Study(solve, base_dir=MPI_STUDY).run(tmp_path, jobs=2)
