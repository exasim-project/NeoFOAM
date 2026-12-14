# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Study tables: CSV files of runs by ``id``, read, checked and turned into runs."""

import csv
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

from neofoam.tooling.casebuild.workflow import Runs

#: A workflow's table: each row's cells by column, keyed by the row's id.
Table: TypeAlias = dict[str, dict[str, str]]

#: An id names a run's folder: one path component of letters, digits, ``_``, ``.``, ``-``.
_ID = re.compile(r"(?!\.+$)[\w.-]+")


def checked_table(path: Path, columns: Sequence[str]) -> Table:
    """The CSV table at *path* as ``{id: {column: value}}``, its header and every row checked.

    The header must be ``id`` and *columns*; ids must be new plain folder names and no
    cell empty, else ``ValueError`` names the file and line. ``Study`` and the exported
    Snakefile read every table with it. Example::

        HEX = checked_table(STUDY_DIR / "hex.csv", ["n"])
    """
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        header, rows = list(reader.fieldnames or []), list(reader)
    expected = ["id", *columns]
    if len(set(header)) != len(header) or set(header) != set(expected):
        raise ValueError(f"{path.name}: the columns {header} must be {expected}, each once")
    if not rows:
        raise ValueError(f"{path.name}: no rows: each row is a run")
    table: Table = {}
    for line, row in enumerate(rows, start=2):
        where = f"{path.name}, line {line}"
        if None in row:
            raise ValueError(f"{where}: more cells than columns")
        run_id = row.pop("id") or ""
        if not _ID.fullmatch(run_id) or run_id in table:
            raise ValueError(f"{where}: id {run_id!r} must be new and a plain folder name")
        empty = [column for column, cell in row.items() if not cell]
        if empty:
            raise ValueError(f"{where}: column {empty[0]!r} is empty: every value must be given")
        table[run_id] = row
    return table


def files_in(folder: Path) -> list[Path]:
    """Every file under *folder*, or *folder* itself if it is a file: what a rule's runs read.

    The exported Snakefile lists them as a rule's input, so an edited template
    or script re-runs the rule. Example::

        files_in(STUDY_DIR / "case")
    """
    if folder.is_file():
        return [folder]
    return sorted(path for path in folder.rglob("*") if path.is_file())


def run_path(run_id: str, tables: Mapping[str, Table], rel_path: str) -> str:
    """``runs/<workflow>/<run_id>/<rel_path>`` of the one workflow whose table has *run_id*.

    A :func:`~neofoam.tooling.casebuild.take` input of the Snakefile calls it. Example::

        run_path("hex20", {"hex": HEX, "prism": PRISM}, "constant/polyMesh")
    """
    (workflow,) = [name for name, table in tables.items() if run_id in table]
    return f"runs/{workflow}/{run_id}/{rel_path}"


def runs_table(tables: Mapping[str, Table]) -> Runs:
    """The :data:`Runs` of *tables* (by workflow), ``path`` absolute against the work folder.

    The Snakefile's final rule calls it in the work folder. Example::

        runs = runs_table({"neon": NEON, "openfoam": OPENFOAM})
    """
    return [
        {"id": run_id, "workflow": name, **row, "path": os.path.abspath(f"runs/{name}/{run_id}")}
        for name, table in tables.items()
        for run_id, row in table.items()
    ]
