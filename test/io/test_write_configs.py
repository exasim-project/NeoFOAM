# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for ``write_configs`` (``neofoam.io.write_configs``).

``write_configs`` groups configs by their target file and writes each file once,
so multi-owner files (e.g. ``constant/transportProperties`` from both
``TransportPropertiesConfig`` and ``BoussinesqConfig``) keep every contribution.
An existing file is edited entry by entry against what each config reads back
from it, so regex keys survive and an untouched case is left byte-identical; the
edit cases are copies of ``cases/regex_keys`` and of pitzDaily, whose
``"(U|nuTilda)"`` solver key is the realistic pattern. Writing goes through pybFoam.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pybFoam as pyf
import pytest
from pydantic import BaseModel, ConfigDict

from neofoam.foam import fvSolution
from neofoam.framework.model import Model
from neofoam.framework.solver.configurations import configurations
from neofoam.framework.tools.graph import PreprocessConfig
from neofoam.io import DictFile, merged_config, write_configs
from neofoam.io.base import BaseConfig
from neofoam.io.case_spec import load_case, save_case
from neofoam.io.decorator import OF, IOStrategy
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.solver.incompressibleFluid.configs import TelemetryDictConfig
from neofoam.solver.incompressibleFluid.incompressibleFluid import (
    incompressibleFluid,
)
from neofoam.solver.incompressibleFluid.models.courant import CourantConfig
from neofoam.tools.block_mesh import BlockMeshDictConfig


def _cfgs():
    return configurations(incompressibleFluid)


def test_write_configs_writes_field_and_dict_files(tmp_path: Path) -> None:
    cfgs = _cfgs()
    u = cfgs["UFieldConfig"].model_validate(
        {
            "internalField": "uniform (0 0 0)",
            "boundaryField": {"walls": {"type": "noSlip"}},
        }
    )
    cd = cfgs["ControlDictConfig"].model_validate({"endTime": 1.0, "deltaT": 0.1})

    report = write_configs([u, cd], case_dir=tmp_path)

    assert report["0/U"] == ["UFieldConfig"]
    assert report["system/controlDict"] == ["ControlDictConfig"]
    assert (tmp_path / "0" / "U").exists()
    assert (tmp_path / "system" / "controlDict").exists()
    text = (tmp_path / "0" / "U").read_text()
    assert "noSlip" in text and "boundaryField" in text


def test_write_configs_skips_instances_without_io_config(tmp_path: Path) -> None:
    class NoIO(BaseModel):
        x: int = 1

    assert write_configs([NoIO()], case_dir=tmp_path) == {}


def test_write_configs_co_owners_accumulate(tmp_path: Path) -> None:
    """Two configs targeting one file accumulate — neither clobbers the other."""

    @IOStrategy(OF("constant/shared"))
    class _A(BaseConfig):
        alpha: int = 1

    @IOStrategy(OF("constant/shared"))
    class _B(BaseConfig):
        beta: int = 2

    write_configs([_A(alpha=11), _B(beta=22)], case_dir=tmp_path)

    root = pyf.dictionary.read(str(tmp_path / "constant" / "shared"))
    assert root.found("alpha") and root.found("beta")
    assert str(root.get[str]("alpha")) == "11"
    assert str(root.get[str]("beta")) == "22"


def test_write_configs_nests_a_subdict_owner_inside_its_block(tmp_path: Path) -> None:
    """A config bound to a *block* of a file is written into that block.

    ``fvSolution{PIMPLE}`` / ``controlDict{telemetry}`` configs own one sub-dict,
    not the file. The merged write emits one whole-file payload, so their
    contribution has to be lifted under the block name — landing at the top level
    would put the keys somewhere the reader never looks.
    """

    @IOStrategy(OF("system/blocks", subdict="PIMPLE"))
    class _Block(BaseConfig):
        nCorrectors: int = 2

    write_configs([_Block(nCorrectors=3)], case_dir=tmp_path)

    root = pyf.dictionary.read(str(tmp_path / "system" / "blocks"))
    assert root.isDict("PIMPLE")
    assert str(root.subDict("PIMPLE").get[str]("nCorrectors")) == "3"
    assert not root.found("nCorrectors")


def test_write_configs_merges_a_subdict_owner_with_the_files_owner(tmp_path: Path) -> None:
    """The whole-file co-owner's own copy of the block survives the merge."""

    @IOStrategy(OF("system/blocks"))
    class _WholeFile(BaseConfig):
        model_config = ConfigDict(extra="allow")

    @IOStrategy(OF("system/blocks", subdict="PIMPLE"))
    class _Block(BaseConfig):
        nCorrectors: int = 2

    whole = _WholeFile.model_validate({"PIMPLE": {"pRefCell": 0}, "solvers": {"p": {}}})
    write_configs([whole, _Block(nCorrectors=3)], case_dir=tmp_path)

    root = pyf.dictionary.read(str(tmp_path / "system" / "blocks"))
    pimple = root.subDict("PIMPLE")
    assert str(pimple.get[str]("pRefCell")) == "0"
    assert str(pimple.get[str]("nCorrectors")) == "3"
    assert root.isDict("solvers")


def test_write_configs_merges_multi_owner_file(tmp_path: Path) -> None:
    """Multi-owner ``constant/transportProperties`` keeps both contributors.

    Merging Boussinesq with Transport must not drop Transport's ``nu`` (a naive
    per-config clear-write would).
    """
    cfgs = _cfgs()
    transport = cfgs["TransportPropertiesConfig"].model_validate(
        {"transportModel": "Newtonian", "nu": 1e-5}
    )
    boussinesq = cfgs["BoussinesqConfig"].model_construct()
    assert transport.io_config.file == boussinesq.io_config.file == "constant/transportProperties"

    write_configs([transport, boussinesq], case_dir=tmp_path)

    # Transport's value survived Boussinesq's later write to the same file.
    reloaded = cfgs["TransportPropertiesConfig"].load(case_dir=tmp_path)
    assert reloaded.nu == 1e-5
    assert reloaded.transportModel == "Newtonian"


def test_dict_config_emits_foamfile_header(tmp_path: Path) -> None:
    cfgs = _cfgs()
    cd = cfgs["ControlDictConfig"].model_validate({"endTime": 1.0, "deltaT": 0.1})
    cd.save(case_dir=tmp_path)  # single-instance path also injects a header

    root = pyf.dictionary.read(str(tmp_path / "system" / "controlDict"))
    header = root.subDict("FoamFile")
    assert str(header.get[str]("class")) == "dictionary"
    assert str(header.get[str]("object")) == "controlDict"


def test_field_config_keeps_native_header(tmp_path: Path) -> None:
    cfgs = _cfgs()
    u = cfgs["UFieldConfig"].model_validate({"boundaryField": {"walls": {"type": "noSlip"}}})
    u.save(case_dir=tmp_path)

    root = pyf.dictionary.read(str(tmp_path / "0" / "U"))
    header = root.subDict("FoamFile")
    assert str(header.get[str]("class")) == "volVectorField"
    assert str(header.get[str]("object")) == "U"


def test_round_tripped_foamfile_header_is_written_first(tmp_path: Path) -> None:
    # A payload that came back through ``load(...)`` (AI-fill push, sweep seeds)
    # carries ``FoamFile`` as its LAST key; OpenFOAM rejects a file whose header
    # is not the leading entry, so the writer must hoist it to the top.
    cfgs = _cfgs()
    cd = cfgs["ControlDictConfig"].model_validate(
        {
            "endTime": 1.0,
            "deltaT": 0.1,
            "FoamFile": {
                "version": "2",
                "format": "ascii",
                "class": "dictionary",
                "object": "controlDict",
            },
        }
    )
    write_configs([cd], case_dir=tmp_path)

    text = (tmp_path / "system" / "controlDict").read_text()
    assert text.index("FoamFile") < text.index("endTime")
    # And it still parses as a valid OpenFOAM dict with one header.
    root = pyf.dictionary.read(str(tmp_path / "system" / "controlDict"))
    assert str(root.subDict("FoamFile").get[str]("object")) == "controlDict"
    assert text.count("FoamFile") == 1


def test_write_configs_writes_yaml_strategy_config(tmp_path: Path) -> None:
    # ``PreprocessConfig`` is a YAMLStrategy config (``system/preprocess.yaml``).
    # Before the YAML merged-write path, ``write_configs`` raised
    # ``NotImplementedError: no merged-write path for YAMLStrategy`` — so a case
    # authored through the MCP ``save_case`` tool could not emit its preprocess
    # enable-list. It must now write and round-trip like the OpenFOAM configs.
    cfg = PreprocessConfig.model_validate(
        {
            "tools": [
                {"tool": "blockMesh"},
                {
                    "tool": "checkMesh",
                    "depends_on": ["blockMesh"],
                    "fail_on_error": False,
                },
            ]
        }
    )

    report = write_configs([cfg], case_dir=tmp_path)
    assert report["system/preprocess.yaml"] == ["PreprocessConfig"]

    path = tmp_path / "system" / "preprocess.yaml"
    assert path.is_file()
    # No OpenFOAM ``FoamFile`` header leaks into a YAML file.
    assert "FoamFile" not in path.read_text()

    loaded = PreprocessConfig.load(case_dir=tmp_path)
    assert [t["tool"] for t in loaded.tools] == ["blockMesh", "checkMesh"]


_CASES = Path(__file__).parent / "cases"
_PITZ_DAILY = Path(__file__).parents[1] / "solver" / "incompressibleFluid" / "val_pitzDaily"


def _copied(case: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(case, tmp_path / "case"))


def _solution_slice(name: str, *fields: str) -> Any:
    """A per-spec ``fvSolution`` slice declaring ``fields``, built as operations build it."""
    slice_cls = Model(name).config(fvSolution)
    slice_cls.add(*fields, final_required=False)
    return slice_cls


def _solvers(case: Path) -> Any:
    return pyf.dictionary.read(str(case / "system" / "fvSolution")).subDict("solvers")


@pytest.mark.parametrize("file", ["system/fvSolution", "system/fvSchemes"])
def test_write_configs_leaves_an_untouched_case_byte_identical(tmp_path: Path, file: str) -> None:
    """pitzDaily spells ``"(U|nuTilda)"`` and ``"dotInterpolate(S,U_0)"`` as quoted regex keys."""
    case = _copied(_PITZ_DAILY, tmp_path)
    before = (case / file).read_bytes()

    save_case(load_case(case), case)

    assert (case / file).read_bytes() == before


def test_write_configs_writes_an_edited_pattern_field_as_a_literal_entry(tmp_path: Path) -> None:
    """``U`` read from ``"(U|nuTilda)"`` is written back as ``U``; ``nuTilda`` keeps the pattern."""
    case = _copied(_PITZ_DAILY, tmp_path)
    config = _solution_slice("EditsPatternU", "U").load(case_dir=case)
    config.solvers["U"]["solver"] = "PBiCGStab"

    write_configs([config], case_dir=case)

    solvers = _solvers(case)
    assert [str(key) for key in solvers.keys()] == [
        "p",
        "pFinal",
        "(U|nuTilda)",
        "(U|nuTilda)Final",
        "U",
    ]
    assert str(solvers.subDict("U").get[str]("solver")) == "PBiCGStab"
    assert str(solvers.subDict("nuTilda").get[str]("solver")) == "smoothSolver"


def test_write_configs_writes_only_the_entry_a_slice_changed(tmp_path: Path) -> None:
    """Both slices read a field from ``"(k|epsilon).*"``; only the edited ``k`` turns literal."""
    case = _copied(_CASES / "regex_keys", tmp_path)
    edits_k = _solution_slice("EditsK", "k").load(case_dir=case)
    edits_k.solvers["k"]["tolerance"] = 1e-09
    holds_epsilon = _solution_slice("HoldsEpsilon", "epsilon").load(case_dir=case)

    write_configs([edits_k, holds_epsilon], case_dir=case)

    solvers = _solvers(case)
    assert [str(key) for key in solvers.keys()] == ["p", "(k|epsilon).*", "k"]
    assert solvers.subDict("k").get[float]("tolerance") == pytest.approx(1e-09)


def test_write_configs_refuses_two_slices_changing_an_entry_differently(tmp_path: Path) -> None:
    case = _copied(_CASES / "regex_keys", tmp_path)
    before = (case / "system" / "fvSolution").read_bytes()
    gamg = _solution_slice("SetsGamgOnP", "p").load(case_dir=case)
    gamg.solvers["p"]["solver"] = "GAMG"
    pbicg = _solution_slice("SetsPbicgOnP", "p").load(case_dir=case)
    pbicg.solvers["p"]["solver"] = "PBiCGStab"

    with pytest.raises(
        ValueError,
        match=r"SetsGamgOnP_fvSolution and SetsPbicgOnP_fvSolution change solvers\.p\.solver",
    ):
        write_configs([gamg, pbicg], case_dir=case)

    assert (case / "system" / "fvSolution").read_bytes() == before


def test_write_configs_writes_an_integer_as_a_label(tmp_path: Path) -> None:
    """``1e+07`` would not read back as the label OpenFOAM's ``maxIter`` is."""
    case = _copied(_CASES / "regex_keys", tmp_path)
    config = _solution_slice("CapsIterations", "p").load(case_dir=case)
    config.solvers["p"]["maxIter"] = 10000000

    write_configs([config], case_dir=case)

    assert re.search(r"maxIter\s+10000000;", (case / "system" / "fvSolution").read_text())


def test_write_configs_writes_an_edit_of_a_pattern_spelled_entry_as_a_literal_entry(
    tmp_path: Path,
) -> None:
    """``"dotInterpolate(S,U_0)"`` reads as that name; an edit replaces it by the literal key."""
    case = _copied(_PITZ_DAILY, tmp_path)
    schemes_cls = _cfgs()["Pimple_fvSchemes"]
    payload = schemes_cls.load(case_dir=case).model_dump(by_alias=True, exclude_none=True)
    payload["interpolationSchemes"]["dotInterpolate(S,U_0)"] = {"type": "upwind"}
    schemes = schemes_cls.model_validate(payload)

    write_configs([schemes], case_dir=case)

    root = pyf.dictionary.read(str(case / "system" / "fvSchemes"))
    interpolation = root.subDict("interpolationSchemes")
    assert [type(key) for key in interpolation.keys()] == [str] * 5
    assert str(interpolation.get[str]("dotInterpolate(S,U_0)")) == "upwind"


def test_write_configs_replaces_a_scalar_entry_by_a_sub_dict(tmp_path: Path) -> None:
    case = _copied(_CASES / "regex_keys", tmp_path)
    config = _solution_slice("NestsPreconditioner", "p").load(case_dir=case)
    config.solvers["p"]["preconditioner"] = {"preconditioner": "GAMG", "smoother": "DIC"}

    write_configs([config], case_dir=case)

    preconditioner = _solvers(case).subDict("p").subDict("preconditioner")
    assert str(preconditioner.get[str]("smoother")) == "DIC"


def test_write_configs_refuses_a_slice_removing_a_section_another_edits(tmp_path: Path) -> None:
    """One slice drops ``PIMPLE`` while another changes ``PIMPLE.nCorrectors``."""
    case = _copied(_PITZ_DAILY, tmp_path)
    before = (case / "system" / "fvSolution").read_bytes()
    drops_pimple = _cfgs()["Pimple_fvSolution"].load(case_dir=case)
    drops_pimple.PIMPLE = None
    algorithm = _cfgs()["PimpleAlgorithmConfig"].load(case_dir=case)
    algorithm.nCorrectors = 3

    with pytest.raises(ValueError, match=r"change PIMPLE and PIMPLE\.nCorrectors"):
        write_configs([drops_pimple, algorithm], case_dir=case)

    assert (case / "system" / "fvSolution").read_bytes() == before


def test_write_configs_keeps_an_entry_the_saved_schema_does_not_declare(tmp_path: Path) -> None:
    """A config built from form defaults never knew ``relaxationFactors``; it is no removal."""
    case = _copied(_CASES / "relaxation_factors", tmp_path)
    solution_cls = _cfgs()["Pimple_fvSolution"]
    built = solution_cls.model_validate(solution_cls.form_defaults())

    write_configs([built], case_dir=case)

    root = pyf.dictionary.read(str(case / "system" / "fvSolution"))
    assert [str(key) for key in root.keys()] == [
        "FoamFile",
        "solvers",
        "PIMPLE",
        "relaxationFactors",
    ]


def test_write_configs_removes_a_declared_entry_a_loaded_config_drops(tmp_path: Path) -> None:
    case = _copied(_CASES / "regex_keys", tmp_path)
    config = _solution_slice("DropsPPreconditioner", "p").load(case_dir=case)
    del config.solvers["p"]["preconditioner"]

    write_configs([config], case_dir=case)

    assert not _solvers(case).subDict("p").found("preconditioner")


def test_write_configs_keeps_a_declared_section_a_built_config_leaves_unset(
    tmp_path: Path,
) -> None:
    """A payload without ``PIMPLE`` says nothing about the file's ``PIMPLE``."""
    case = _copied(_PITZ_DAILY, tmp_path)
    solution_cls = _cfgs()["Pimple_fvSolution"]
    built = solution_cls.model_validate({"solvers": solution_cls.form_defaults()["solvers"]})

    write_configs([built], case_dir=case)

    root = pyf.dictionary.read(str(case / "system" / "fvSolution"))
    assert [str(key) for key in root.keys()] == ["FoamFile", "solvers", "PIMPLE"]


def test_write_configs_removes_a_declared_section_set_to_none(tmp_path: Path) -> None:
    case = _copied(_PITZ_DAILY, tmp_path)
    config = _cfgs()["Pimple_fvSolution"].load(case_dir=case)
    config.PIMPLE = None

    write_configs([config], case_dir=case)

    root = pyf.dictionary.read(str(case / "system" / "fvSolution"))
    assert [str(key) for key in root.keys()] == ["FoamFile", "solvers"]


def test_write_configs_keeps_the_pattern_patch_of_the_source_in_a_new_case(
    tmp_path: Path,
) -> None:
    """The ``".*"`` patch resolves no declared key; the new ``0/U`` starts as the source's copy."""
    source = _CASES / "pattern_boundary"
    field = _cfgs()["UFieldConfig"].load(case_dir=source)

    write_configs([field], case_dir=tmp_path, source=source)

    patches = pyf.dictionary.read(str(tmp_path / "0" / "U")).subDict("boundaryField")
    assert [str(key) for key in patches.keys()] == ["inlet", ".*"]


def test_save_case_keeps_the_regex_final_solver_of_the_source_in_a_new_case(
    tmp_path: Path,
) -> None:
    """pitzDaily's ``"(U|nuTilda)Final"`` also holds ``nuTildaFinal``, which no config declares."""
    save_case(load_case(_PITZ_DAILY), tmp_path, source=_PITZ_DAILY)

    assert [str(key) for key in _solvers(tmp_path).keys()] == [
        "p",
        "pFinal",
        "(U|nuTilda)",
        "(U|nuTilda)Final",
    ]


_REGEX_KEYS_CASE = Path(__file__).parent / "cases" / "regex_keys"


@IOStrategy(OF("system/fvSolution"))
class _FvSolutionFile(BaseConfig):
    """The whole ``system/fvSolution`` of the ``regex_keys`` case, every entry as read."""

    model_config = ConfigDict(extra="allow")


def _regex_keys_case(tmp_path: Path) -> Path:
    return Path(shutil.copytree(_REGEX_KEYS_CASE, tmp_path / "case"))


def _on_disk(case: Path) -> dict[str, Any]:
    return _to_python(pyf.dictionary.read(str(case / "system/fvSolution")))


def test_write_configs_keeps_the_pattern_keys_of_an_unedited_file(tmp_path: Path) -> None:
    """OpenFOAM reads a pattern key only in quotes: unquoted, the file aborts the reader."""
    case = _regex_keys_case(tmp_path)
    before = _on_disk(case)

    write_configs([_FvSolutionFile.load(case_dir=case)], case_dir=case)

    text = (case / "system/fvSolution").read_text()
    assert '"(U|k|epsilon)" 0.7;' in text and '"(k|epsilon).*"' in text
    assert _on_disk(case) == before


def _fv_solution_slice(name: str, *fields: str) -> Any:
    """A per-spec ``fvSolution`` slice declaring ``fields``, built as operations build it."""
    slice_cls = Model(name).config(fvSolution)
    slice_cls.add(*fields, final_required=False)
    return slice_cls


def _with_gamg_on_p(case: Path) -> dict[str, Any]:
    """The case's ``fvSolution`` with ``solvers.p`` switched to another solver."""
    data = _on_disk(case)
    data["solvers"]["p"] = {"solver": "GAMG", "smoother": "GaussSeidel"}
    return data


@pytest.mark.parametrize("edited_first", [True, False])
def test_write_configs_lets_a_declared_entry_replace_an_undeclared_copy(
    tmp_path: Path, edited_first: bool
) -> None:
    """Every slice of a loaded file holds the whole file, so the unedited copy is stale.

    The entry is replaced whole: merged into the stale block, the new solver would keep
    the ``preconditioner`` of the old one.
    """
    case = _regex_keys_case(tmp_path)
    edited = _fv_solution_slice(f"DeclaresP{edited_first}", "p").model_validate(
        _with_gamg_on_p(case)
    )
    stale = _fv_solution_slice(f"HoldsP{edited_first}").load(case_dir=case)

    write_configs([edited, stale] if edited_first else [stale, edited], case_dir=case)

    assert _on_disk(case)["solvers"]["p"] == {"solver": "GAMG", "smoother": "GaussSeidel"}


def test_write_configs_writes_a_new_value_whose_key_only_looks_like_a_pattern(
    tmp_path: Path,
) -> None:
    """A scheme entry such as ``interpolate((1|A(U)))`` is a plain key, not a pattern."""
    case = _regex_keys_case(tmp_path)
    data = _on_disk(case)
    data["interpolationSchemes"] = {"interpolate((1|A(U)))": "linear"}

    write_configs([_FvSolutionFile.model_validate(data)], case_dir=case)

    assert _on_disk(case)["interpolationSchemes"] == {"interpolate((1|A(U)))": "linear"}


def _relax_k_with_u(config: Any) -> None:
    config.relaxationFactors.equations["(U|k)"] = 0.5


def _solve_k_with_u(config: Any) -> None:
    config.solvers["(U|k)"] = {"solver": "PBiCGStab", "preconditioner": "DILU"}


@pytest.mark.parametrize("add_key", [_relax_k_with_u, _solve_k_with_u])
def test_write_configs_refuses_a_key_that_is_not_one_word(tmp_path: Path, add_key: Any) -> None:
    """Unquoted, ``(U|k)`` does not read back; quoted, it is a regex, not the literal key meant.

    The file is left untouched, including the slice's valid edit of ``p``.
    """
    case = _regex_keys_case(tmp_path)
    before = (case / "system/fvSolution").read_bytes()
    slice_cls = _fv_solution_slice(f"AddsNotOneWord{add_key.__name__}", "p")
    slice_cls.relax("U", kind="equations")
    loaded = slice_cls.load(case_dir=case)
    loaded.solvers["p"]["tolerance"] = 1e-07
    add_key(loaded)

    with pytest.raises(ValueError, match=r"'\(U\|k\)' is not one word.*Pattern"):
        write_configs([loaded], case_dir=case)

    assert (case / "system/fvSolution").read_bytes() == before


# --- merged_config -------------------------------------------------------------


@pytest.mark.parametrize("key", ["merge_patch_pairs", "mergePatchPairs"])
def test_merged_config_lays_a_key_spelled_by_name_or_alias_over_the_case(key: str) -> None:
    merged = merged_config(BlockMeshDictConfig, _CASES / "block_mesh", {key: "( (walls walls) )"})

    assert merged.merge_patch_pairs == "( (walls walls) )"
    assert merged.blocks[0].cells == (4, 4, 1)


@pytest.mark.parametrize(
    "cls, payload, expected",
    [
        # the controlDict holds no maxCo, which CourantConfig requires
        (CourantConfig, {"maxCo": 0.5}, {"maxCo": 0.5}),
        # the controlDict holds no telemetry sub-dict
        (
            TelemetryDictConfig,
            {"summary": False},
            {"enabled": True, "directory": "telemetry", "summary": False},
        ),
    ],
    ids=["missing_required_key", "missing_subdict"],
)
def test_merged_config_takes_the_payload_alone_where_the_case_lacks_the_config(
    cls: type[BaseConfig], payload: dict[str, Any], expected: dict[str, Any]
) -> None:
    merged = merged_config(cls, _CASES / "unset_write_controls", payload)

    assert merged.model_dump() == expected


def test_merged_config_rejects_an_invalid_config_held_by_the_case(tmp_path: Path) -> None:
    case = tmp_path / "case"
    shutil.copytree(_CASES / "unset_write_controls", case)
    control = DictFile(case / "system" / "controlDict")
    control.set("maxCo", -1.0)  # CourantConfig requires maxCo > 0
    control.write()

    with pytest.raises(ValueError, match=r"CourantConfig in .* is invalid"):
        merged_config(CourantConfig, case, {"maxCo": 0.5})
