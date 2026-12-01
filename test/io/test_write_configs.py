# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for ``write_configs`` (``neofoam.io.write_configs``).

``write_configs`` groups configs by their target file and deep-merges co-owners
into one write, so multi-owner files (e.g. ``constant/transportProperties`` from
both ``TransportPropertiesConfig`` and ``BoussinesqConfig``) keep every
contribution while the writer still clears-and-rewrites each file (so re-saving a
single config drops keys it no longer carries). Writing goes through pybFoam.
"""

from __future__ import annotations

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
from neofoam.io import write_configs
from neofoam.io.base import BaseConfig
from neofoam.io.decorator import OF, IOStrategy
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.solver.incompressibleFluid.incompressibleFluid import (
    incompressibleFluid,
)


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


def test_write_configs_writes_an_edit_inside_a_pattern_block(tmp_path: Path) -> None:
    case = _regex_keys_case(tmp_path)
    data = _on_disk(case)
    data["solvers"]["(k|epsilon).*"] = {"solver": "smoothSolver", "smoother": "GaussSeidel"}

    write_configs([_FvSolutionFile.model_validate(data)], case_dir=case)

    assert '"(k|epsilon).*"' in (case / "system/fvSolution").read_text()
    assert _on_disk(case)["solvers"]["(k|epsilon).*"] == {
        "solver": "smoothSolver",
        "smoother": "GaussSeidel",
    }


@pytest.mark.parametrize(
    ("section", "key", "value", "reason"),
    [
        ("solvers", "k", {"solver": "PBiCG"}, "cannot add the block 'k'"),
        ("relaxationFactors", "equations", {"(U|k|epsilon)": 0.5}, "cannot write a value"),
    ],
)
def test_write_configs_refuses_an_edit_pybfoam_cannot_write(
    tmp_path: Path, section: str, key: str, value: dict[str, Any], reason: str
) -> None:
    """pybFoam 0.7.0 adds no block beside a pattern that matches it, and no pattern value."""
    case = _regex_keys_case(tmp_path)
    before = (case / "system/fvSolution").read_text()
    data = _on_disk(case)
    data[section][key] = value

    with pytest.raises(ValueError, match=reason):
        write_configs([_FvSolutionFile.model_validate(data)], case_dir=case)

    assert (case / "system/fvSolution").read_text() == before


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


def test_write_configs_refuses_two_declarers_with_different_values(tmp_path: Path) -> None:
    case = _regex_keys_case(tmp_path)
    edited = _fv_solution_slice("EditsP", "p").model_validate(_with_gamg_on_p(case))
    unedited = _fv_solution_slice("KeepsP", "p").load(case_dir=case)

    with pytest.raises(
        ValueError, match=r"EditsP_fvSolution and KeepsP_fvSolution both declare solvers\.p"
    ):
        write_configs([edited, unedited], case_dir=case)


def test_write_configs_quotes_the_pattern_blocks_of_a_new_file(tmp_path: Path) -> None:
    """A case saved into an empty directory has no file whose spelling could be kept."""
    config = _FvSolutionFile.model_validate({"solvers": _on_disk(_REGEX_KEYS_CASE)["solvers"]})

    write_configs([config], case_dir=tmp_path)

    assert '"(k|epsilon).*"' in (tmp_path / "system/fvSolution").read_text()
    assert _on_disk(tmp_path)["solvers"] == _on_disk(_REGEX_KEYS_CASE)["solvers"]


def test_write_configs_writes_a_new_value_whose_key_only_looks_like_a_pattern(
    tmp_path: Path,
) -> None:
    """A scheme entry such as ``interpolate((1|A(U)))`` is a plain key, not a pattern."""
    case = _regex_keys_case(tmp_path)
    data = _on_disk(case)
    data["interpolationSchemes"] = {"interpolate((1|A(U)))": "linear"}

    write_configs([_FvSolutionFile.model_validate(data)], case_dir=case)

    assert _on_disk(case)["interpolationSchemes"] == {"interpolate((1|A(U)))": "linear"}
