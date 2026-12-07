# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the subprocess-isolated field reader (``CaseDir.read_field``).

Proves the reader returns a finite internal field and stays consistent across two
reads in one interpreter — the subprocess-per-read isolation that dodges the
``Foam::Time`` double-construction ``nan`` corruption. The committed ``cavity``
template is staged into ``tmp_path`` and meshed with ``block_mesh`` first.

Two cases carry what a *written* case can hold that the reader must survive, both
taken from the drop-in verification sweep:

* ``fanCurveBoundary`` — a ``fanPressure`` boundary condition whose fan curve is a
  case-relative ``tableFile``. Constructing that boundary condition opens the table
  against the working directory, which is not the case, so it can only be read by a
  reader that never constructs boundary conditions. It is the ``cavity`` template
  plus the two files that differ (its ``0/p`` and the curve), overlaid at build time
  rather than checked in as a second full case.
* ``includeFuncControl`` — a ``#includeFunc`` of a case-local ``system/`` file, which
  resolves only when ``$FOAM_CASE`` points at the case being read. It is the
  ``cavity`` template, meshed by ``block_mesh`` *before* its controlDict,
  ``writeFields`` and ``0/p`` are overlaid: ``block_mesh`` reads the controlDict in
  *this* interpreter, where an OpenFOAM fatal cannot be caught.

Both fields carry a pre-written non-uniform ``internalField`` so the assertions are
on values the reader had to read, not on a shape it could have invented.
"""

import shutil
from pathlib import Path

import numpy as np

from neofoam.tooling.casebuild import CaseDir, Step, block_mesh, from_template

CASES = Path(__file__).parent / "cases"
CAVITY = CASES / "cavity"
FAN_CURVE_BOUNDARY = CASES / "fanCurveBoundary"  # cavity overlay: only the differing files
INCLUDE_FUNC_CONTROL = CASES / "includeFuncControl"  # cavity overlay, laid after meshing


def overlay(src: Path) -> Step:
    """A step that lays a variant's differing files over the staged template."""

    def step(case: CaseDir) -> None:
        shutil.copytree(src, case.path, dirs_exist_ok=True)

    return step


def test_read_field_returns_finite_internal_field(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh()).build_at(tmp_path / "c")
    p = case.read_field("p")  # initial p (from 0.orig) at the latest (only) time
    assert p.ndim == 1 and p.size > 0  # scalar field -> (N,)
    assert np.all(np.isfinite(p))  # subprocess isolation -> no Foam::Time nan corruption


def test_read_field_twice_in_one_process_stays_consistent(tmp_path: Path) -> None:
    # Two Foam::Time constructions in ONE interpreter corrupt global state (later
    # reads return nan); read_field spawns a fresh process per read, so both agree.
    case = (from_template(CAVITY) | block_mesh()).build_at(tmp_path / "c")
    first = case.read_field("p")
    second = case.read_field("p")
    assert np.all(np.isfinite(second))
    np.testing.assert_array_equal(first, second)


def test_read_field_reads_field_with_unconstructable_boundary_condition(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | overlay(FAN_CURVE_BOUNDARY) | block_mesh()).build_at(
        tmp_path / "c"
    )
    p = case.read_field("p")
    # Exact: these are the nine numbers written in 0.orig/p, not a computed result.
    np.testing.assert_array_equal(p, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])


def test_read_field_resolves_case_local_include_directive(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh() | overlay(INCLUDE_FUNC_CONTROL)).build_at(
        tmp_path / "c"
    )
    p = case.read_field("p")
    # Exact: these are the nine numbers written in 0/p, not a computed result.
    np.testing.assert_array_equal(p, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
