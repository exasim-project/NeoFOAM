# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for the built-in steps: ``patch``, ``write``, ``copy``, ``configs``, ``set_fields``,
``run``, ``take``.

Meshing steps are tested in ``test_meshing``.

Each step is exercised against a materialized :class:`CaseDir` staged from the
committed ``cavity`` template. Configs are built the way production does, from
``configurations(incompressibleFluid)``.

The ``regexKeys`` template ships an ``fvSolution`` holding double-quoted regex keys.
A double-quoted key in a patch address names that regex entry itself (a pybFoam
``Pattern``), so patching or removing one lands on the existing entry, for a
sub-dict and a scalar value alike.

The ``macros`` template holds one file per macro form: a ``$p;`` entry (``fvSolution``),
an ``#include`` (``controlDict``), the scoped ``$..a``, ``$.a`` and ``$:a``, ``${a}``,
``$!a``, ``#includeEtc``, a ``#{ ... #}`` verbatim block, and the quoted keys ``"$a"``
and ``"#?q"``, which OpenFOAM still reads as a variable and a directive. A rewrite through
pybFoam would expand or abort on each, so ``patch`` refuses them; its ``fvSchemes`` spells
``$`` and ``#`` only in comments, quoted regex keys and a quoted value.

A ``run`` with an ``np`` above 1 goes through ``mpirun``; ``fakeMpi`` puts a stand-in
first on ``PATH`` that records its arguments in ``mpirun.argv`` and runs the program
once, so the tests need no MPI.
"""

import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import pybFoam as pyf
import pytest
import yaml

from neofoam.framework.solver.configurations import configurations
from neofoam.io import DictFile
from neofoam.io.dictfile import _set_foam_precision
from neofoam.solver.incompressibleFluid.incompressibleFluid import incompressibleFluid
from neofoam.tooling.casebuild import (
    CaseDir,
    block_mesh,
    box,
    configs,
    copy,
    from_template,
    patch,
    run,
    set_fields,
    take,
    write,
)
from neofoam.tools.block_mesh import BlockMeshDictConfig

CAVITY = Path(__file__).parent / "cases" / "cavity"
DAM_BREAK = Path(__file__).parents[3] / "tutorials" / "damBreak"
REGEX_KEYS = Path(__file__).parent / "cases" / "regexKeys"
LITERAL_DOTTED_KEYS = Path(__file__).parent / "cases" / "literalDottedKeys"
MACROS = Path(__file__).parent / "cases" / "macros"
FAKE_MPI = Path(__file__).parent / "cases" / "fakeMpi"


def _staged(tmp_path: Path, template: Path = CAVITY) -> CaseDir:
    dst = tmp_path / "case"
    shutil.copytree(template, dst)
    return CaseDir(dst)


@pytest.fixture
def fake_mpirun(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", f"{FAKE_MPI}{os.pathsep}{os.environ['PATH']}")


def _solvers(case: CaseDir) -> pyf.dictionary:
    return pyf.dictionary.read(str(case.path / "system" / "fvSolution")).subDict("solvers")


def _keys(d: pyf.dictionary) -> list[str]:
    return [str(k) for k in d.toc()]


def test_patch_merges_dict_and_kwargs_with_kwargs_winning(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    patch("system/controlDict", {"endTime": 1.0, "deltaT": 0.5}, endTime=2.0)(case)
    d = pyf.dictionary.read(str(case.path / "system" / "controlDict"))
    assert d.get[float]("endTime") == pytest.approx(2.0)  # kwargs override the dict
    assert d.get[float]("deltaT") == pytest.approx(0.5)


def test_patch_writes_every_digit_before_a_time_exists(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    _set_foam_precision(6)  # OpenFOAM's value until a Foam::Time is built
    patch("system/controlDict", deltaT=1.23456789012e-05)(case)
    delta_t = DictFile(case.path / "system" / "controlDict").get[float]("deltaT")
    assert delta_t == pytest.approx(1.23456789012e-05, rel=1e-12)


def test_patch_and_write_take_a_precision(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    patch("system/controlDict", deltaT=1.23456789012e-05, precision=8)(case)
    write("constant/newDict", {"nu": 1.23456789012e-05}, precision=8)(case)
    assert DictFile(case.path / "system" / "controlDict").get[str]("deltaT") == "1.2345679e-05"
    assert DictFile(case.path / "constant" / "newDict").get[str]("nu") == "1.2345679e-05"


def test_patch_missing_file_raises(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"doesNotExist: .*write\(\)"):
        patch("system/doesNotExist", endTime=1.0)(case)


def test_patch_remove_drops_the_key(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    assert pyf.dictionary.read(str(case.path / "system" / "controlDict")).found("deltaT")
    patch("system/controlDict", remove=["deltaT"])(case)
    d = pyf.dictionary.read(str(case.path / "system" / "controlDict"))
    assert not d.found("deltaT")
    assert d.found("endTime")  # neighbours untouched


def test_patch_sets_and_removes_in_one_step(tmp_path: Path) -> None:
    # patch subsumes the old unset: one call forks a base both ways at once.
    case = _staged(tmp_path)
    patch("system/controlDict", {"endTime": 2.0}, remove=["deltaT"])(case)
    d = pyf.dictionary.read(str(case.path / "system" / "controlDict"))
    assert d.get[float]("endTime") == pytest.approx(2.0)
    assert not d.found("deltaT")


def test_patch_creates_quoted_regex_key_via_dotted_address(tmp_path: Path) -> None:
    case = _staged(tmp_path)  # cavity: solvers {} is empty
    patch(
        "system/fvSolution",
        {'solvers.".*Final"': {"solver": "PBiCGStab", "relTol": 0}},
    )(case)
    solvers = _solvers(case)
    assert _keys(solvers) == [".*Final"]  # one key, stored as the parsed pattern
    assert solvers.subDict(pyf.Pattern(".*Final")).get[pyf.Word]("solver") == "PBiCGStab"


def test_patch_creates_quoted_regex_key_via_nested_mapping(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    patch("system/fvSolution", solvers={'".*Final"': {"solver": "PBiCGStab", "relTol": 0}})(case)
    assert _keys(_solvers(case)) == [".*Final"]


def test_patch_writes_regex_key_with_its_quotes_verbatim(tmp_path: Path) -> None:
    # Without the quotes the written file is not even re-readable, so assert on text.
    case = _staged(tmp_path)
    patch("system/fvSolution", {'solvers.".*Final"': {"solver": "PBiCGStab"}})(case)
    assert '".*Final"' in (case.path / "system" / "fvSolution").read_text()


def test_patch_unquoted_dotted_key_descends_into_subdicts(tmp_path: Path) -> None:
    case = _staged(tmp_path, REGEX_KEYS)
    # A dotted key is a keyword argument too, though only the mapping spells it plainly.
    patch("system/fvSolution", **{"solvers.p.relTol": 0.05})(case)
    p = _solvers(case).subDict("p")
    assert p.get[float]("relTol") == pytest.approx(0.05)
    assert p.get[pyf.Word]("solver") == "GAMG"  # siblings untouched


def test_patch_updates_existing_regex_key_without_duplicating_it(tmp_path: Path) -> None:
    case = _staged(tmp_path, REGEX_KEYS)
    patch("system/fvSolution", {'solvers.".*Final"': {"solver": "PCG", "relTol": 0}})(case)
    solvers = _solvers(case)
    assert _keys(solvers) == ["p", ".*Final", "(U|k|epsilon)"]  # no second ".*Final"
    assert solvers.subDict(pyf.Pattern(".*Final")).get[pyf.Word]("solver") == "PCG"


def test_patch_removes_quoted_regex_key(tmp_path: Path) -> None:
    case = _staged(tmp_path, REGEX_KEYS)
    patch("system/fvSolution", remove=['solvers."(U|k|epsilon)"'])(case)
    assert _keys(_solvers(case)) == ["p", ".*Final"]


def test_patch_dotted_key_under_a_missing_sub_dict_raises(tmp_path: Path) -> None:
    case = _staged(tmp_path)  # cavity's fvSolution has no PIMPLE sub-dict
    with pytest.raises(KeyError, match=r"fvSolution: no sub-dict 'PIMPLE' to set 'nCorrectors'"):
        patch("system/fvSolution", {"PIMPLE.nCorrectors": 3})(case)


def test_patch_tuple_key_sets_a_leaf_under_a_literal_dotted_key(tmp_path: Path) -> None:
    case = _staged(tmp_path, LITERAL_DOTTED_KEYS)
    patch("system/fvSolution", {("solvers", "alpha.water", "nAlphaCorr"): 2})(case)
    solvers = _solvers(case)
    assert _keys(solvers) == ["alpha.water"]  # no "alpha" sub-dict added
    assert solvers.subDict("alpha.water").get[int]("nAlphaCorr") == 2
    assert solvers.subDict("alpha.water").get[int]("cAlpha") == 1  # siblings untouched


def test_patch_tuple_key_under_a_missing_sub_dict_raises(tmp_path: Path) -> None:
    case = _staged(tmp_path, LITERAL_DOTTED_KEYS)
    with pytest.raises(KeyError, match=r"no sub-dict 'solvers.alpha.oil' to set 'nAlphaCorr'"):
        patch("system/fvSolution", {("solvers", "alpha.oil", "nAlphaCorr"): 2})(case)


def test_patch_tuple_key_refuses_a_quoted_regex_segment(tmp_path: Path) -> None:
    case = _staged(tmp_path, LITERAL_DOTTED_KEYS)
    with pytest.raises(ValueError, match="a tuple address is literal"):
        patch("system/fvSolution", {("solvers", '"alpha.*"', "nAlphaCorr"): 2})(case)


def test_patch_adds_a_new_top_level_key(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    patch("system/fvSolution", PIMPLE={"nCorrectors": 3})(case)
    d = pyf.dictionary.read(str(case.path / "system" / "fvSolution"))
    assert d.subDict("PIMPLE").get[int]("nCorrectors") == 3


def test_configs_writes_config_file(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    cfgs = configurations(incompressibleFluid)
    transport = cfgs["TransportPropertiesConfig"].model_validate(
        {"transportModel": "Newtonian", "nu": 0.01}
    )
    configs(transport)(case)
    assert (case.path / "constant" / "transportProperties").is_file()


def test_patch_sets_a_scalar_under_a_quoted_regex_key(tmp_path: Path) -> None:
    case = _staged(tmp_path, REGEX_KEYS)
    patch("system/fvSolution", {'relaxationFactors.equations.".*"': 0.5})(case)
    relaxation = pyf.dictionary.read(str(case.path / "system" / "fvSolution"))
    equations = relaxation.subDict("relaxationFactors").subDict("equations")
    assert _keys(equations) == [".*"]  # the regex entry itself, not a second key
    assert equations.get[float](pyf.Pattern(".*")) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("rel_path", "macro"),
    [
        ("system/fvSolution", "$p;"),
        ("system/controlDict", "#include"),
        ("system/scopedParent", "$..a;"),
        ("system/scopedLocal", "$.a;"),
        ("system/scopedRoot", "$:a;"),
        ("system/braced", "${a};"),
        ("system/bang", "$!a;"),
        ("system/includeEtc", "#includeEtc"),
        ("system/verbatim", "#{"),
        ("system/quotedVariable", '"$a"'),
        ("system/quotedDirective", '"#?q"'),
        ("system/quotedNestedKey", '"$a"'),
    ],
)
def test_patch_rejects_a_file_holding_a_macro(tmp_path: Path, rel_path: str, macro: str) -> None:
    case = _staged(tmp_path, MACROS)
    before = (case.path / rel_path).read_text()
    with pytest.raises(ValueError, match=re.escape(macro)):
        patch(rel_path, endTime=1.0)(case)
    assert (case.path / rel_path).read_text() == before  # nothing expanded on disk


def test_patch_ignores_macro_text_in_comments_and_quoted_keys(tmp_path: Path) -> None:
    case = _staged(tmp_path, MACROS)
    patch("system/fvSchemes", {"ddtSchemes.default": "CrankNicolson 0.5"})(case)
    d = pyf.dictionary.read(str(case.path / "system" / "fvSchemes"))
    assert d.subDict("ddtSchemes").get[str]("default") == "CrankNicolson 0.5"


def test_write_text_writes_the_file_as_given(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    text = (REGEX_KEYS / "system" / "fvSolution").read_text()
    write("system/fvSolution", text)(case)
    assert (case.path / "system" / "fvSolution").read_text() == text


def test_write_mapping_creates_a_dictionary_with_a_header(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    write("constant/dynamicMeshDict", {"dynamicFvMesh": "staticFvMesh"})(case)
    d = pyf.dictionary.read(str(case.path / "constant" / "dynamicMeshDict"))
    assert d.get[pyf.Word]("dynamicFvMesh") == "staticFvMesh"
    assert d.subDict("FoamFile").get[pyf.Word]("object") == "dynamicMeshDict"


def test_write_mapping_replaces_an_existing_file(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    write("system/controlDict", {"endTime": 3.0})(case)
    d = pyf.dictionary.read(str(case.path / "system" / "controlDict"))
    assert d.get[float]("endTime") == 3.0  # written and read back exactly
    assert not d.found("deltaT")  # the template's other entries are gone


def test_write_mapping_foamfile_entry_replaces_the_header(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    write("constant/g", {"FoamFile": {"class": "uniformDimensionedVectorField"}})(case)
    header = pyf.dictionary.read(str(case.path / "constant" / "g")).subDict("FoamFile")
    assert _keys(header) == ["class"]  # replaced, not merged into the default header
    assert header.get[pyf.Word]("class") == "uniformDimensionedVectorField"


def test_write_box_writes_its_dict_without_meshing(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    mesh = box(n=(4, 2, 1), dims=(0.1, 0.1, 0.1))
    write("system/blockMeshDict", mesh)(case)
    assert (case.path / "system" / "blockMeshDict").read_text() == mesh.render()
    assert not (case.path / "constant" / "polyMesh").exists()


@pytest.mark.parametrize(
    ("rel_path", "load"),
    [
        ("constant/settings.json", json.loads),
        ("constant/settings.yaml", yaml.safe_load),
        ("constant/settings.yml", yaml.safe_load),
    ],
)
def test_write_mapping_writes_the_format_of_the_suffix(
    tmp_path: Path, rel_path: str, load: Callable[[str], object]
) -> None:
    case = _staged(tmp_path)
    write(rel_path, {"solver": {"nCorrectors": 2}})(case)
    assert load((case.path / rel_path).read_text()) == {"solver": {"nCorrectors": 2}}


def test_copy_file_replaces_the_case_file(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    source = REGEX_KEYS / "system" / "fvSolution"
    copy(source, "system/fvSolution")(case)
    assert (case.path / "system" / "fvSolution").read_bytes() == source.read_bytes()


def test_copy_directory_merges_into_the_case(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    copy(REGEX_KEYS, ".")(case)
    fv_solution = (case.path / "system" / "fvSolution").read_bytes()
    assert fv_solution == (REGEX_KEYS / "system" / "fvSolution").read_bytes()
    assert (case.path / "system" / "blockMeshDict").is_file()  # the template's own file stays


def test_set_fields_sets_the_regions_of_the_set_fields_dict(tmp_path: Path) -> None:
    # damBreak's 0/alpha.water is uniform 0; its setFieldsDict fills the water column with 1.
    case = (from_template(DAM_BREAK) | block_mesh() | set_fields()).build_at(tmp_path / "c")

    alpha = case.read_field("alpha.water", time="0")

    assert (alpha.min(), alpha.max()) == (0.0, 1.0)


def test_set_fields_without_a_set_fields_dict_raises_with_the_log(tmp_path: Path) -> None:
    pipeline = from_template(CAVITY) | block_mesh() | set_fields()

    with pytest.raises(
        RuntimeError, match=r"(?s)setFields failed in .*cannot find file.*setFieldsDict"
    ):
        pipeline.build_at(tmp_path / "c")


def test_run_logs_the_program_output_in_the_case(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    run("echo", "meshed")(case)
    assert (case.path / "log.echo").read_text() == "meshed\n"


def test_run_raises_naming_the_failed_command(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    with pytest.raises(RuntimeError, match="false failed"):
        run("false")(case)


def test_run_raises_naming_a_declared_output_it_did_not_write(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    with pytest.raises(RuntimeError, match="did not write"):
        run("true", outputs=["result.csv"])(case)


def test_run_logs_in_the_file_it_is_given(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    run("echo", "meshed", log="log.second")(case)
    assert (case.path / "log.second").read_text() == "meshed\n"


@pytest.mark.usefixtures("fake_mpirun")
def test_run_fills_its_np_into_threads_in_an_arg(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    run("echo", "cores", "{threads}", np=3)(case)
    assert (case.path / "log.echo").read_text() == "cores 3\n"


@pytest.mark.usefixtures("fake_mpirun")
def test_run_with_np_above_one_runs_the_program_under_mpirun(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | run("echo", "solved", np=2)).build_at(tmp_path / "c")
    assert (case.path / "mpirun.argv").read_text().splitlines() == ["-np", "2", "echo", "solved"]


@pytest.mark.usefixtures("fake_mpirun")
def test_run_under_mpirun_logs_under_the_program_name(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | run("echo", "solved", np=2)).build_at(tmp_path / "c")
    assert (case.path / "log.echo").read_text() == "solved\n"


@pytest.mark.parametrize("launcher", ["mpirun", "/usr/bin/mpiexec"])
def test_run_with_np_refuses_an_explicit_mpi_launcher(launcher: str) -> None:
    with pytest.raises(ValueError, match="np= already runs the program under mpirun"):
        run(launcher, "-np", "4", "icoFoam", np=4)


def test_configs_lays_a_payload_over_the_config_the_case_holds(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    configs({BlockMeshDictConfig: {"blocks": [{"cells": [7, 8, 1]}]}})(case)
    written = BlockMeshDictConfig.load(case_dir=case.path).blocks[0]
    template = BlockMeshDictConfig.load(case_dir=CAVITY).blocks[0]
    assert (written.cells, written.vertices) == ((7, 8, 1), template.vertices)


def test_take_outside_a_study_raises(tmp_path: Path) -> None:
    case = _staged(tmp_path)
    with pytest.raises(TypeError, match="use it in a study"):
        take("constant/polyMesh", by="mesh")(case)
