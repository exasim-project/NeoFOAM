# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The exported Snakefile and study.json: the committed text, written only when it changes.

The committed ``mesh_study`` is copied into a temporary folder and exported to
``<copy>/work``, so the Snakefile's study folder is ``..`` and its text the committed
one: ``Snakefile.expected`` for the whole study, ``meshes.Snakefile.expected`` for its
two mesh workflows alone (no final function). Snakemake running it is tested in
``test_run.py``.
"""

import json
import os
import runpy
import shutil
from pathlib import Path
from typing import Any

import pytest

from neofoam.tooling.study import Study

MESH_STUDY = Path(__file__).parent / "cases" / "mesh_study"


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
