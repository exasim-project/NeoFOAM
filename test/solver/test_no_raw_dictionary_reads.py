# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Guard: solver code reads case files only through configs or ``mentions()``.

A raw ``Dictionary(...)`` or ``pybFoam.dictionary.read`` in ``src/neofoam/solver/``
bypasses the config layer, which owns typing, defaults and OpenFOAM's key lookup.
``neoIcoFoam.py`` and ``neoPimpleFoam.py`` are legacy examples left out on purpose.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SOLVER_DIR = Path(__file__).parents[2] / "src" / "neofoam" / "solver"
_EXEMPT = {"neoIcoFoam.py", "neoPimpleFoam.py"}
_RAW_READ = re.compile(r"\bDictionary\(|\b(?:pyf|pybFoam)\.dictionary\.read\b")


def _solver_sources() -> list[Path]:
    files = sorted(p for p in _SOLVER_DIR.rglob("*.py") if p.name not in _EXEMPT)
    assert files, f"guard found no sources under {_SOLVER_DIR}"
    return files


def test_solver_sources_have_no_raw_dictionary_reads() -> None:
    hits = [
        f"{path.relative_to(_SOLVER_DIR)}:{lineno}: {line.strip()}"
        for path in _solver_sources()
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if _RAW_READ.search(line)
    ]
    assert not hits, "raw dictionary reads in solver code:\n" + "\n".join(hits)


@pytest.mark.parametrize(
    "line",
    [
        'fv = Dictionary(pyf.dictionary.read("system/fvSolution"))',
        'cd = pybFoam.dictionary.read("system/controlDict")',
    ],
)
def test_raw_read_pattern_fires_on_a_planted_read(line: str) -> None:
    assert _RAW_READ.search(line)
