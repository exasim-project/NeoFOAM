# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Guard: solver code reads case files only through configs or ``mentions()``.

A raw ``Dictionary(...)``, ``pybFoam.dictionary.read``, ``DictFile(...)`` or dictread's
``read_section``/``read_toplevel``/``section_keys`` in ``src/neofoam/solver/`` bypasses the
config layer, which owns typing, defaults and OpenFOAM's key lookup. The MULES controls in
``src/neofoam/algorithms/mules/controls.py`` are read by every VoF solver, so they are held
to the same rule. ``neoIcoFoam.py`` and ``neoPimpleFoam.py`` are legacy examples left out on
purpose; the lines in ``_EXEMPT_LINES`` are kept on purpose, each with its reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).parents[2] / "src" / "neofoam"
_SOLVER_DIR = _SRC / "solver"
_EXTRA_SOURCES = (_SRC / "algorithms" / "mules" / "controls.py",)
_EXEMPT = {"neoIcoFoam.py", "neoPimpleFoam.py"}
# (path relative to src/neofoam, text of the line) -> why the raw read stays.
_EXEMPT_LINES: dict[tuple[str, str], str] = {
    # Lists the solvers keys in the error for a field no entry covers; the entry itself
    # is looked up through the config layer.
    (
        "solver/incompressibleFluidNeoN/neon_fv_solution.py",
        "f\"available keys: {', '.join(section_keys(path, 'solvers'))}\"",
    ): "error message only",
    # startFrom/startTime pick the time directory whose p the MRF check reads; no
    # controlDict config holds startFrom yet, and TimeControlConfig's startTime
    # default 0 would pick a directory OpenFOAM refuses to start from.
    (
        "solver/incompressibleFluidNeoN/models/mrf.py",
        'selector = getattr(read_toplevel(_CONTROL_DICT, "startFrom"), "text", None)',
    ): "no config holds startFrom",
    (
        "solver/incompressibleFluidNeoN/models/mrf.py",
        'value = getattr(read_toplevel(_CONTROL_DICT, "startTime"), "text", None)',
    ): "an absent startTime must stay absent",
}
_RAW_READ = re.compile(
    r"\bDictionary\(|\b(?:pyf|pybFoam)\.dictionary\.read\b|\bDictFile\("
    r"|\bread_section\(|\bread_toplevel\(|\bsection_keys\("
)


def _sources() -> list[Path]:
    files = sorted(p for p in _SOLVER_DIR.rglob("*.py") if p.name not in _EXEMPT)
    assert files, f"guard found no sources under {_SOLVER_DIR}"
    return files + list(_EXTRA_SOURCES)


def _raw_reads() -> list[tuple[str, int, str]]:
    return [
        (str(path.relative_to(_SRC)), lineno, line.strip())
        for path in _sources()
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if _RAW_READ.search(line)
    ]


def test_solver_sources_have_no_raw_dictionary_reads() -> None:
    hits = [
        f"{path}:{lineno}: {line}"
        for path, lineno, line in _raw_reads()
        if (path, line) not in _EXEMPT_LINES
    ]
    assert not hits, "raw dictionary reads in solver code:\n" + "\n".join(hits)


def test_every_exempt_line_is_still_a_raw_read() -> None:
    """A stale exemption would let a new raw read on the same text pass unnoticed."""
    found = {(path, line) for path, _lineno, line in _raw_reads()}

    assert set(_EXEMPT_LINES) <= found


@pytest.mark.parametrize(
    "line",
    [
        'fv = Dictionary(pyf.dictionary.read("system/fvSolution"))',
        'cd = pybFoam.dictionary.read("system/controlDict")',
        'schemes = DictFile("system/fvSchemes")',
        'patches = read_section(u_file, "boundaryField")',
        'start = read_toplevel(control_dict, "startFrom")',
        'keys = section_keys(path, "solvers")',
    ],
)
def test_raw_read_pattern_fires_on_a_planted_read(line: str) -> None:
    assert _RAW_READ.search(line)
