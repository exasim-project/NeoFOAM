# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for ``BaseConfig.save`` onto the file a config was loaded from.

A save diffs the config against the file as the config's class reads it back and
writes only what changed, by literal key. A regex entry (``"(U|nuTilda)"``, a
``".*"`` patch) is never a key of a config, so no save touches it, and an untouched
load -> save leaves the file as it was: comments, layout and quoting
included. The configs are the incompressibleFluid ones, loaded from real cases.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pybFoam as pyf
import pytest

from neofoam.algorithms.mules import MulesAlphaControls
from neofoam.foam.algorithm_configs import PisoAlgorithmConfig
from neofoam.framework.solver.configurations import configurations
from neofoam.solver.incompressibleFluid.incompressibleFluid import incompressibleFluid

_CASES = Path(__file__).parent / "cases"
_PITZ_DAILY = Path(__file__).parents[1] / "solver" / "incompressibleFluid" / "val_pitzDaily"


def _config_class(name: str) -> type:
    return next(cls for cls in configurations(incompressibleFluid) if cls.__name__ == name)


@pytest.mark.parametrize(
    ("case", "config"),
    [
        (_PITZ_DAILY, "Pimple_fvSolution"),
        (_PITZ_DAILY, "Pimple_fvSchemes"),
        (_PITZ_DAILY, "PimpleAlgorithmConfig"),
        (_CASES / "pattern_boundary", "UFieldConfig"),
    ],
)
def test_save_leaves_an_untouched_file_unchanged(tmp_path: Path, case: Path, config: str) -> None:
    case_dir = Path(shutil.copytree(case, tmp_path / "case"))
    loaded = _config_class(config).load(case_dir=case_dir)
    path = case_dir / loaded.file_name
    before = path.read_bytes()

    loaded.save(case_dir=case_dir)

    assert path.read_bytes() == before


def test_load_keeps_a_pattern_patch() -> None:
    field = _config_class("UFieldConfig").load(case_dir=_CASES / "pattern_boundary")

    assert {name: patch.type for name, patch in field.boundaryField.items()} == {
        "inlet": "fixedValue",
        '".*"': "noSlip",
    }


def test_save_keeps_a_pattern_patch_beside_an_edit(tmp_path: Path) -> None:
    case_dir = Path(shutil.copytree(_CASES / "pattern_boundary", tmp_path / "case"))
    field = _config_class("UFieldConfig").load(case_dir=case_dir)
    edited = field.model_validate(
        {**field.model_dump(by_alias=True), "internalField": "uniform (2 0 0)"}
    )

    edited.save(case_dir=case_dir)

    root = pyf.dictionary.read(str(case_dir / "0" / "U"))
    assert str(root.get[str]("internalField")) == "uniform ( 2 0 0 )"  # as pybFoam spells tokens
    assert [str(key) for key in root.subDict("boundaryField").keys()] == ["inlet", ".*"]


def test_save_keeps_the_header_of_a_file_a_built_config_lacks(tmp_path: Path) -> None:
    """A config built from its form defaults carries no ``FoamFile``; the file's own stays first."""
    case_dir = Path(shutil.copytree(_PITZ_DAILY, tmp_path / "case"))
    config_cls = _config_class("Pimple_fvSolution")
    built = config_cls.model_validate(config_cls.form_defaults())

    built.save(case_dir=case_dir)

    root = pyf.dictionary.read(str(case_dir / "system" / "fvSolution"))
    assert [str(key) for key in root.keys()] == ["FoamFile", "solvers", "PIMPLE"]


def test_save_removes_the_value_of_a_patch_flipped_to_zero_gradient(tmp_path: Path) -> None:
    """``boundaryField`` is declared, so the ``value`` its ``inlet`` patch drops goes too."""
    case_dir = Path(shutil.copytree(_CASES / "pattern_boundary", tmp_path / "case"))
    field = _config_class("UFieldConfig").load(case_dir=case_dir)
    flipped = field.model_validate(
        {
            **field.model_dump(by_alias=True),
            "boundaryField": {"inlet": {"type": "zeroGradient"}},
        }
    )

    flipped.save(case_dir=case_dir)

    inlet = pyf.dictionary.read(str(case_dir / "0" / "U")).subDict("boundaryField").subDict("inlet")
    assert [str(key) for key in inlet.keys()] == ["type"]
    assert str(inlet.get[str]("type")) == "zeroGradient"


def test_save_writes_a_set_value_equal_to_the_default_the_file_lacks(tmp_path: Path) -> None:
    """OpenFOAM defaults ``writeInterval`` to ``GREAT``, not the model's ``1.0``: set is written."""
    case_dir = Path(shutil.copytree(_CASES / "unset_write_controls", tmp_path / "case"))
    config = _config_class("ControlDictConfig")(
        endTime=1, deltaT=0.1, writeControl="timeStep", writeInterval=1.0
    )

    config.save(case_dir=case_dir)

    root = pyf.dictionary.read(str(case_dir / "system" / "controlDict"))
    assert str(root.get[str]("writeControl")) == "timeStep"
    assert root.get[float]("writeInterval") == 1.0


# --- load(subdict=...): a block named at run time ---------------------------

_DICTIONARY = _CASES / "dictionary"


def test_load_subdict_resolves_a_regex_key_through_pybfoam() -> None:
    # "alpha.water.*" in the file answers for alpha.water, as OpenFOAM's lookup does.
    controls = MulesAlphaControls.load(
        case_dir=_DICTIONARY, file="system/fvSolution", subdict=("solvers", "alpha.water")
    )
    assert (controls.nAlphaCorr, controls.MULESCorr, controls.nAlphaSubCycles) == (2, True, 3)


def test_load_subdict_overrides_the_registered_subdict() -> None:
    controls = PisoAlgorithmConfig.load(case_dir=_DICTIONARY, subdict=("PIMPLE",))
    assert (controls.nCorrectors, controls.momentumPredictor) == (2, False)


def test_load_subdict_missing_block_raises_key_error() -> None:
    with pytest.raises(KeyError):
        MulesAlphaControls.load(
            case_dir=_DICTIONARY, file="system/fvSolution", subdict=("solvers", "alpha.oil")
        )
