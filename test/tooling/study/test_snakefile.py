# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The exported Snakefile and study.json: the committed text, written only when it changes.

The committed ``mesh_study`` is copied into a temporary folder and exported to
``<copy>/work``, so the Snakefile's study folder is ``..`` and its text the committed
one: ``Snakefile.expected`` for the whole study, ``meshes.Snakefile.expected`` for its
two mesh workflows alone (no final function). Snakemake running it is tested in
``test_run.py``. ``mpi_study`` holds an MPI workflow whose ``np`` is a table column
(``mpi.Snakefile.expected``) or a constant, over a template with a decomposeParDict.
"""

import json
import os
import runpy
import shutil
from pathlib import Path
from typing import Any

import pytest

from neofoam.tooling.casebuild import from_template, param, patch, run
from neofoam.tooling.study import Study

MESH_STUDY = Path(__file__).parent / "cases" / "mesh_study"
MPI_STUDY = Path(__file__).parent / "cases" / "mpi_study"


def _module(folder: Path) -> dict[str, Any]:
    """The globals of the folder's ``study.py``, loaded as the module ``study``."""
    return runpy.run_path(str(folder / "study.py"), run_name="study")


def _whole(folder: Path) -> Study:
    study: Study = _module(folder)["study"]
    return study


def _meshes(folder: Path) -> Study:
    module = _module(folder)
    return Study(module["hexes"] & module["tets"], base_dir=folder)


@pytest.mark.parametrize(
    ("make", "expected"),
    [(_whole, "Snakefile.expected"), (_meshes, "meshes.Snakefile.expected")],
    ids=["whole", "meshes"],
)
def test_export_writes_the_committed_snakefile(tmp_path: Path, make: Any, expected: str) -> None:
    folder = shutil.copytree(MESH_STUDY, tmp_path / "mesh_study")
    snakefile = make(folder).export(folder / "work")
    assert snakefile.read_text() == (MESH_STUDY / expected).read_text()


def test_export_writes_the_study_json_with_the_study_folder_relative(tmp_path: Path) -> None:
    folder = shutil.copytree(MESH_STUDY, tmp_path / "mesh_study")
    _whole(folder).export(folder / "work")
    committed = json.loads((MESH_STUDY / "study.json").read_text())
    assert json.loads((folder / "work" / "study.json").read_text()) == {
        **committed,
        "base_dir": "..",
    }


@pytest.mark.parametrize("file", ["Snakefile", "study.json"])
def test_export_leaves_an_unchanged_file_untouched(tmp_path: Path, file: str) -> None:
    folder = shutil.copytree(MESH_STUDY, tmp_path / "mesh_study")
    _whole(folder).export(folder / "work")
    os.utime(folder / "work" / file, ns=(0, 0))
    _whole(folder).export(folder / "work")
    assert (folder / "work" / file).stat().st_mtime_ns == 0


def _mpi(folder: Path, np: Any, table: str) -> Study:
    """Decompose, solve on *np* cores, reconstruct: the MPI workflow ``mpi`` over *table*."""
    solve = (
        from_template("case")
        | patch("system/decomposeParDict", numberOfSubdomains=np)
        | run("decomposePar")
        | run("icoFoam", "-parallel", np=np)
        | run("reconstructPar", "-latestTime")
    ).over(table, name="mpi")
    return Study(solve, base_dir=folder)


def test_export_reserves_the_np_column_of_each_row_as_threads(tmp_path: Path) -> None:
    folder = shutil.copytree(MPI_STUDY, tmp_path / "mpi_study")
    snakefile = _mpi(folder, param("np"), "mpi.csv").export(folder / "work")
    assert snakefile.read_text() == (MPI_STUDY / "mpi.Snakefile.expected").read_text()


def test_export_reserves_a_constant_np_as_threads(tmp_path: Path) -> None:
    snakefile = _mpi(MPI_STUDY, 4, "plain.csv").export(tmp_path)
    assert "    threads:\n        4\n" in snakefile.read_text()


def test_export_runs_a_constant_np_under_mpirun_with_threads_left_for_snakemake(
    tmp_path: Path,
) -> None:
    snakefile = _mpi(MPI_STUDY, 4, "plain.csv").export(tmp_path)
    assert "mpirun -np {threads} icoFoam -parallel > log.icoFoam 2>&1" in snakefile.read_text()


def test_export_runs_an_np_column_under_mpirun(tmp_path: Path) -> None:
    snakefile = _mpi(MPI_STUDY, param("np"), "mpi.csv").export(tmp_path)
    assert "mpirun -np {threads} icoFoam -parallel > log.icoFoam 2>&1" in snakefile.read_text()


def test_export_runs_each_step_of_mixed_nps_on_its_own_np(tmp_path: Path) -> None:
    solve = (from_template("case") | run("pre", np=2) | run("main", np=param("np"))).over("mpi.csv")
    text = Study(solve, base_dir=MPI_STUDY).export(tmp_path).read_text()
    commands = [line.strip() for line in text.splitlines() if "mpirun" in line]
    assert commands == [
        "mpirun -np 2 pre > log.pre 2>&1",
        "mpirun -np {params.np:q} main > log.main 2>&1",
    ]
