# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for :mod:`neofoam.tooling.study.tables`: reading and checking, files, runs.

Each table under ``cases/tables`` breaks one rule of a table with the columns ``id``
and ``n`` (``good.csv`` breaks none). ``files_in`` lists the mesh study's ``mesh``
folder.
"""

from pathlib import Path

import pytest

from neofoam.tooling.study.tables import checked_table, files_in, run_path, runs_table

TABLES = Path(__file__).parent / "cases" / "tables"
MESHES = Path(__file__).parent / "cases" / "mesh_study" / "mesh"


def test_checked_table_returns_the_rows_by_id() -> None:
    assert checked_table(TABLES / "good.csv", ["n"]) == {"a": {"n": "1"}, "b": {"n": "2"}}


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ("extra_column.csv", r"extra_column.csv: the columns \['id', 'n', 'm'\] must be"),
        ("missing_column.csv", r"missing_column.csv: the columns \['id'\] must be"),
        ("repeated_column.csv", r"repeated_column.csv: the columns \['id', 'n', 'n'\] must be"),
        ("empty.csv", r"empty.csv: the columns \[\] must be"),
        ("header_only.csv", "header_only.csv: no rows"),
        ("extra_cell.csv", "extra_cell.csv, line 2: more cells than columns"),
        ("empty_cell.csv", "empty_cell.csv, line 2: column 'n' is empty"),
        ("missing_id.csv", "missing_id.csv, line 2: id '' must be new"),
        ("repeated_id.csv", "repeated_id.csv, line 3: id 'a' must be new"),
        ("parent_id.csv", r"parent_id.csv, line 2: id '\.\.' must be new and a plain folder"),
        ("nested_id.csv", "nested_id.csv, line 2: id 'a/b' must be new and a plain folder"),
    ],
)
def test_checked_table_names_the_broken_rule(table: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        checked_table(TABLES / table, ["n"])


def test_files_in_lists_every_file_under_the_folder_sorted() -> None:
    assert files_in(MESHES) == [
        MESHES / "hex" / "shape" / "kind",
        MESHES / "tet" / "shape" / "kind",
    ]


def test_files_in_lists_a_single_file_as_itself() -> None:
    assert files_in(TABLES / "good.csv") == [TABLES / "good.csv"]


def test_run_path_finds_the_workflow_whose_table_has_the_id() -> None:
    tables = {"hex": {"n20": {}}, "tet": {"coarse": {}}}
    assert run_path("coarse", tables, "mesh") == "runs/tet/coarse/mesh"


def test_runs_table_gives_each_run_its_workflow_columns_and_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runs = runs_table({"neon": {"r1": {"mesh": "n20"}}, "openfoam": {"r1": {"mesh": "n40"}}})
    assert runs == [
        {"id": "r1", "workflow": "neon", "mesh": "n20", "path": str(tmp_path / "runs/neon/r1")},
        {
            "id": "r1",
            "workflow": "openfoam",
            "mesh": "n40",
            "path": str(tmp_path / "runs/openfoam/r1"),
        },
    ]
