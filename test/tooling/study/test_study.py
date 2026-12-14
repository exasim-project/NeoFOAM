# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for :class:`neofoam.tooling.study.Study`: its shape checks, ``export``'s row checks.

The workflows come from the committed studies' ``study.py`` (loaded as the module
``study``), re-pointed at a table of their folder that breaks one rule, or are built
here over ``mesh_study``'s ``case`` template or ``mpi_study``'s templates (``case``
with a decomposeParDict, ``serial`` without). Nothing runs: ``export`` sets each row
up in a scratch folder only, and raises before it writes the Snakefile.
"""

import dataclasses
import runpy
import shutil
from pathlib import Path
from typing import Annotated, Any

import pytest

from neofoam.io import DictFile
from neofoam.tooling.casebuild import Step, configs, from_template, param, patch, run, take
from neofoam.tooling.study import Out, Runs, Study
from neofoam.tooling.study.study import setup_run
from neofoam.tools.block_mesh import BlockMeshDictConfig

CASES = Path(__file__).parent / "cases"
MESH_STUDY = CASES / "mesh_study"
CAVITY_STUDY = CASES / "cavity_study"
MPI_STUDY = CASES / "mpi_study"


@pytest.fixture(scope="module")
def mesh() -> dict[str, Any]:
    """The globals of the mesh study's ``study.py``."""
    return runpy.run_path(str(MESH_STUDY / "study.py"), run_name="study")


def unread(runs: Annotated[Runs, "unwritten.csv"], plot: Annotated[Path, Out("p.png")]) -> None:
    """A final function reading a file no run declares."""


def hex(runs: Annotated[Runs, "solved"]) -> None:
    """A final function named like the workflow ``hex``."""


def expand(runs: Annotated[Runs, "solved"]) -> None:
    """A final function named like the Snakefile's ``expand``."""


def outside(runs: Annotated[Runs, "solved"]) -> None:
    """A final function outside the study folder."""


# -- shape -----------------------------------------------------------------------


def test_study_rejects_a_stage_that_takes_nothing_from_the_one_before(
    mesh: dict[str, Any],
) -> None:
    alone = from_template("case").over("end.csv")
    with pytest.raises(ValueError, match=r"\['end'\] take nothing .* use & for independent"):
        Study(mesh["hexes"] >> alone, base_dir=MESH_STUDY)


def test_study_rejects_a_take_in_the_first_stage(mesh: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="a take step needs a stage before it"):
        Study(mesh["solve"], base_dir=MESH_STUDY)


def test_study_rejects_a_final_function_reading_a_file_no_run_declares(
    mesh: dict[str, Any],
) -> None:
    chain = (mesh["hexes"] & mesh["tets"]) >> mesh["solve"] >> unread
    with pytest.raises(ValueError, match=r"reads \['unwritten.csv'\]: no run output of solve"):
        Study(chain, base_dir=MESH_STUDY)


@pytest.mark.parametrize(
    "rename",
    [{"tets": "HEX"}, {"hexes": "all"}, {"solve": "study_dir"}],
    ids=["case-insensitive twin", "all", "STUDY_DIR"],
)
def test_study_rejects_workflow_names_the_snakefile_cannot_tell_apart(
    mesh: dict[str, Any], rename: dict[str, str]
) -> None:
    names = {"hexes": "hex", "tets": "tet", "solve": "solve", **rename}
    w = {key: dataclasses.replace(mesh[key], name=name) for key, name in names.items()}
    with pytest.raises(ValueError, match="must differ"):
        Study((w["hexes"] & w["tets"]) >> w["solve"], base_dir=MESH_STUDY)


@pytest.mark.parametrize("final", [hex, expand], ids=["workflow", "Snakefile global"])
def test_study_rejects_a_final_function_named_like_a_name_of_the_snakefile(
    mesh: dict[str, Any], final: Any
) -> None:
    with pytest.raises(ValueError, match="must differ"):
        Study((mesh["hexes"] & mesh["tets"]) >> mesh["solve"] >> final, base_dir=MESH_STUDY)


def test_study_rejects_a_final_function_outside_the_study_folder(mesh: dict[str, Any]) -> None:
    chain = (mesh["hexes"] & mesh["tets"]) >> mesh["solve"] >> outside
    with pytest.raises(ValueError, match="the final function test_study:outside must be in"):
        Study(chain, base_dir=MESH_STUDY)


def test_study_rejects_a_pipeline_without_over() -> None:
    with pytest.raises(TypeError, match=r"make one with pipeline.over\(table\)"):
        Study(from_template("case"))  # type: ignore[arg-type]


def test_chain_rejects_a_pipeline_without_over(mesh: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match=r"make one with pipeline.over\(table\)"):
        mesh["hexes"] >> from_template("case")


# -- export: the row checks ------------------------------------------------------


def test_export_names_the_run_whose_value_its_config_rejects(tmp_path: Path) -> None:
    module = runpy.run_path(str(CAVITY_STUDY / "study.py"), run_name="study")
    cavity = dataclasses.replace(module["cavity"], table="bad_cells.csv")
    with pytest.raises(ValueError, match="bad_cells.csv, run ten: .*BlockMeshDictConfig"):
        Study(cavity, base_dir=CAVITY_STUDY).export(tmp_path)


def test_export_names_a_patched_entry_the_case_lacks(tmp_path: Path) -> None:
    unknown = (from_template("case") | patch("system/settings", {"stopTime": param("end")})).over(
        "end.csv"
    )
    with pytest.raises(
        ValueError, match=r"end.csv, run a: system/settings has no entries \['stopTime'\]"
    ):
        Study(unknown, base_dir=MESH_STUDY).export(tmp_path)


def test_export_checks_a_patch_against_the_case_the_steps_before_made(tmp_path: Path) -> None:
    blocks = BlockMeshDictConfig.load(case_dir=CAVITY_STUDY / "template")
    ordered = (
        from_template("case")
        | configs(blocks)
        | patch("system/blockMeshDict", {"scale": param("end")})
    ).over("end.csv")
    assert Study(ordered, base_dir=MESH_STUDY).export(tmp_path) == tmp_path / "Snakefile"


def test_export_names_a_taken_id_that_is_no_run_of_the_stage_before(
    mesh: dict[str, Any], tmp_path: Path
) -> None:
    solve = dataclasses.replace(mesh["solve"], table="unknown_mesh.csv")
    study = Study((mesh["hexes"] & mesh["tets"]) >> solve, base_dir=MESH_STUDY)
    message = r"unknown_mesh.csv, run r1: column mesh: 'n80' is not one run of \['hex', 'tet'\]"
    with pytest.raises(ValueError, match=message):
        study.export(tmp_path)


def test_export_names_a_taken_path_the_upstream_run_does_not_declare(
    mesh: dict[str, Any], tmp_path: Path
) -> None:
    shape = (
        from_template("case")
        | take("shape", by="mesh")
        | patch("system/settings", {"endTime": param("end")})
        | run("true")
    ).over("solve.csv")
    study = Study((mesh["hexes"] & mesh["tets"]) >> shape, base_dir=MESH_STUDY)
    with pytest.raises(ValueError, match="solve.csv, run r1: takes shape, no run output of hex"):
        study.export(tmp_path)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ("np_word.csv", "np_word.csv, run a: np 'two'"),
        ("np_zero.csv", "np_zero.csv, run a: np '0'"),
    ],
    ids=["word", "zero"],
)
def test_export_names_a_run_whose_np_is_no_whole_number_of_at_least_one(
    tmp_path: Path, table: str, message: str
) -> None:
    solve = (from_template("case") | run("icoFoam", "-parallel", np=param("np"))).over(table)
    with pytest.raises(ValueError, match=f"{message} must be a whole number of at least 1"):
        Study(solve, base_dir=MPI_STUDY).export(tmp_path)


@pytest.mark.parametrize(
    "step",
    [
        patch("system/settings", {"endTime": param("end")}),
        configs({BlockMeshDictConfig: {"scale": param("end")}}),
    ],
    ids=["patch", "configs"],
)
def test_export_refuses_a_macro_before_openfoam_reads_it(tmp_path: Path, step: Step) -> None:
    """The include is missing: if OpenFOAM read the file, it would end the process."""
    sweep = (from_template("macro") | step).over("end.csv")
    with pytest.raises(ValueError, match="end.csv, run a: .* holds '#include'"):
        Study(sweep, base_dir=MESH_STUDY).export(tmp_path)


def test_export_refuses_a_work_folder_inside_a_template(tmp_path: Path) -> None:
    folder = shutil.copytree(MESH_STUDY, tmp_path / "study")
    with pytest.raises(ValueError, match=r"work is inside the template '\.'"):
        Study(from_template(".").over("end.csv"), base_dir=folder).export(folder / "work")
    assert not (folder / "work").exists()


def test_export_refuses_a_literal_dict_that_reads_as_a_table_column(tmp_path: Path) -> None:
    literal = (
        from_template("two_phase")
        | patch("system/fvSolution", {"solvers": {"param": "x"}})
        | run("echo", param("end"))
    ).over("end.csv")
    with pytest.raises(ValueError, match="stands for a table column"):
        Study(literal, base_dir=MESH_STUDY).export(tmp_path)


#: An entry of the two-phase template whose key holds a dot.
_C_ALPHA = ("solvers", "alpha.water", "cAlpha")


def test_setup_patches_entries_addressed_by_tuples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    water = ("solvers", "alpha.water")
    step = patch(
        "system/fvSolution", {(*water, "nAlphaCorr"): param("end")}, remove=[(*water, "cAlpha")]
    )
    sweep = (from_template("two_phase") | step).over("end.csv", name="vof")
    Study(sweep, base_dir=MESH_STUDY).export(tmp_path)
    monkeypatch.chdir(tmp_path)
    case = setup_run(tmp_path / "study.json", "vof", "a")
    solver = DictFile(case.path / "system/fvSolution")
    found = [solver.found((*water, key)) for key in ("nAlphaCorr", "cAlpha")]
    assert (solver.get[str]((*water, "nAlphaCorr")), found) == ("1", [True, False])


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (patch("system/fvSolution", {_C_ALPHA: 1.23456789012}), "1.23456789012"),
        (patch("system/fvSolution", {_C_ALPHA: 1.23456789012}, precision=8), "1.2345679"),
    ],
    ids=["default", "precision=8"],
)
def test_setup_writes_a_patch_at_its_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: Step, expected: str
) -> None:
    sweep = (from_template("two_phase") | step | run("echo", param("end"))).over("end.csv")
    Study(sweep, base_dir=MESH_STUDY).export(tmp_path)
    monkeypatch.chdir(tmp_path)
    case = setup_run(tmp_path / "study.json", "end", "a")
    assert DictFile(case.path / "system/fvSolution").get[str](_C_ALPHA) == expected


#: The pipeline's own step setting the subdomains to the run's ``np``.
_SUBDOMAINS = patch("system/decomposeParDict", numberOfSubdomains=param("np"))


def test_export_names_a_parallel_run_whose_case_has_no_decompose_par_dict(tmp_path: Path) -> None:
    solve = (
        from_template("serial") | _SUBDOMAINS | run("icoFoam", "-parallel", np=param("np"))
    ).over("mpi.csv")
    with pytest.raises(
        ValueError, match="mpi.csv, run serial: the case has no system/decomposeParDict to patch"
    ):
        Study(solve, base_dir=MPI_STUDY).export(tmp_path)


def test_setup_sets_the_subdomains_the_pipeline_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solve = (
        from_template("case") | _SUBDOMAINS | run("icoFoam", "-parallel", np=param("np"))
    ).over("mpi.csv")
    Study(solve, base_dir=MPI_STUDY).export(tmp_path)
    monkeypatch.chdir(tmp_path)
    case = setup_run(tmp_path / "study.json", "mpi", "quad")
    assert DictFile(case.path / "system/decomposeParDict").get[int]("numberOfSubdomains") == 4


def test_setup_leaves_the_subdomains_to_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solve = (from_template("case") | run("icoFoam", "-parallel", np=param("np"))).over("mpi.csv")
    Study(solve, base_dir=MPI_STUDY).export(tmp_path)
    monkeypatch.chdir(tmp_path)
    case = setup_run(tmp_path / "study.json", "mpi", "quad")
    assert DictFile(case.path / "system/decomposeParDict").get[int]("numberOfSubdomains") == 1
