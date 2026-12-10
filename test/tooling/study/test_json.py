# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for ``Study.to_json`` / ``Study.from_json``.

Each study folder's ``study.py`` (loaded as the module ``study``, as the exported
Snakefile imports it) must give its committed ``study.json``. Each file under
``cases/json`` is a study JSON breaking one rule; no table is read.
"""

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from neofoam.tooling.casebuild import configs, from_template
from neofoam.tooling.study import Study
from neofoam.tools.block_mesh import BlockMeshDictConfig

CASES = Path(__file__).parent / "cases"
STUDIES = [CASES / "mesh_study", CASES / "cavity_study"]


def _json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text()))


class LookAlike(BlockMeshDictConfig):
    """Not a solver's config class, though it shares the name and file of one."""


LookAlike.__name__ = "BlockMeshDictConfig"


@pytest.mark.parametrize("folder", STUDIES, ids=lambda f: f.name)
def test_to_json_equals_the_committed_json(folder: Path) -> None:
    study = runpy.run_path(str(folder / "study.py"), run_name="study")["study"]
    assert study.to_json() == _json(folder / "study.json")


@pytest.mark.parametrize("folder", STUDIES, ids=lambda f: f.name)
def test_from_json_round_trips(folder: Path) -> None:
    data = _json(folder / "study.json")
    assert Study.from_json(data, base_dir=folder).to_json() == data


def test_from_json_resolves_a_config_class_by_solver_and_name() -> None:
    data = _json(CASES / "cavity_study" / "study.json")
    study = Study.from_json(data, base_dir=CASES / "cavity_study")
    assert study.workflows[0].args("configs")[0].keys() == {BlockMeshDictConfig}


def test_from_json_resolves_its_base_dir_against_the_given_folder() -> None:
    data = {**_json(CASES / "mesh_study" / "study.json"), "base_dir": "mesh_study"}
    assert Study.from_json(data, base_dir=CASES).base_dir == CASES / "mesh_study"


@pytest.mark.parametrize(
    ("file", "message"),
    [
        ("two_kinds.json", "a step has exactly one of"),
        ("null_step.json", "a step has exactly one of"),
        ("unknown_kind.json", "block_mesh"),
        ("run_without_args.json", "at least 1 item"),
        ("final_outside.json", "function"),
        ("empty_final_runs.json", "at least 1 item"),
        ("empty_stages.json", "at least 1 item"),
        ("empty_stage.json", "at least 1 item"),
        ("unknown_stage.json", r"stages \[\['a', 'b'\]\] must name each of \['a'\] once"),
        ("no_template.json", r"steps \['run'\] must start with from_template"),
        ("two_templates.json", "must start with from_template"),
        ("unknown_config.json", r"\['ControlDictConfig'\] name no solver:ConfigClass"),
    ],
)
def test_from_json_names_what_is_wrong(file: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Study.from_json(_json(CASES / "json" / file))


def test_to_json_refuses_a_config_class_of_no_solver() -> None:
    sweep = (from_template("case") | configs({LookAlike: {}})).over("a.csv")
    with pytest.raises(KeyError, match="LookAlike"):
        Study(sweep).to_json()
