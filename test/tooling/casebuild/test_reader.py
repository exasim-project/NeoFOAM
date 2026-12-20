# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the in-process field reader (``open_fields`` and ``CaseDir.read_field``).

Proves the reader returns the internal fields that were written: again on the same
case, on a later time folder, and on a second case. The committed ``cavity``
template is staged into ``tmp_path`` and meshed with ``block_mesh`` first.

``writtenFields`` is a ``cavity`` overlay with a non-uniform ``p`` and ``U`` at ``0``
and a different ``p`` at ``0.5``, so each read is checked against the numbers written
in the file.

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
  ``cavity`` template, meshed by ``block_mesh`` and given its ``0/p`` by ``field`` *before*
  its controlDict and ``writeFields`` are overlaid: both read the controlDict in *this*
  interpreter, where an OpenFOAM fatal cannot be caught.

Both fields carry a pre-written non-uniform ``internalField`` so the assertions are
on values the reader had to read, not on a shape it could have invented.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from neofoam.tooling.casebuild import (
    CaseDir,
    Step,
    block_mesh,
    field,
    from_template,
    open_fields,
    patch,
)

CASES = Path(__file__).parent / "cases"
CAVITY = CASES / "cavity"
FAN_CURVE_BOUNDARY = CASES / "fanCurveBoundary"  # cavity overlay: only the differing files
INCLUDE_FUNC_CONTROL = CASES / "includeFuncControl"  # cavity overlay, laid after 0/p
WRITTEN_FIELDS = CASES / "writtenFields"  # cavity overlay: p and U at 0, p at 0.5

#: The numbers written in writtenFields' 0/p, 0/U and 0.5/p.
P_AT_0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
U_AT_0 = [[i, i + 0.5, -i] for i in P_AT_0]
P_AT_HALF = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]


def overlay(src: Path) -> Step:
    """A step that lays a variant's differing files over the staged template."""

    def step(case: CaseDir) -> None:
        shutil.copytree(src, case.path, dirs_exist_ok=True)

    return step


def test_read_field_returns_finite_internal_field(tmp_path: Path) -> None:
    case = (from_template(CAVITY) | block_mesh()).build_at(tmp_path / "c")
    p = case.read_field("p")  # initial p (from 0.orig) at the latest (only) time
    assert p.ndim == 1 and p.size > 0  # scalar field -> (N,)
    assert np.all(np.isfinite(p))


def test_read_field_twice_in_one_process_stays_consistent(tmp_path: Path) -> None:
    # Each read constructs its own Foam::Time in this interpreter; both must agree.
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
    case = (
        from_template(CAVITY)
        | block_mesh()
        | field("p", internal=np.arange(10.0, 100.0, 10.0))
        | overlay(INCLUDE_FUNC_CONTROL)
    ).build_at(tmp_path / "c")
    p = case.read_field("p")
    # Exact: these are the nine numbers written to 0/p, not a computed result.
    np.testing.assert_array_equal(p, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])


@pytest.fixture
def written(tmp_path: Path) -> CaseDir:
    return (from_template(CAVITY) | overlay(WRITTEN_FIELDS) | block_mesh()).build_at(
        tmp_path / "written"
    )


def test_open_fields_reads_the_written_scalar_and_vector(written: CaseDir) -> None:
    with open_fields(written, time="0") as fields:
        p = fields["p"]
        u = fields["U"]

    np.testing.assert_array_equal(p, P_AT_0)
    np.testing.assert_array_equal(u, U_AT_0)


def test_open_fields_reads_a_later_time_folder(written: CaseDir) -> None:
    with open_fields(written, time="0.5") as fields:
        p = fields["p"]

    np.testing.assert_array_equal(p, P_AT_HALF)


def test_read_field_reads_the_folder_a_float_time_names(written: CaseDir) -> None:
    np.testing.assert_array_equal(written.read_field("p", time=0.5), P_AT_HALF)


def test_read_field_reads_a_case_that_starts_after_zero(written: CaseDir) -> None:
    patch("system/controlDict", startFrom="startTime", startTime=0.5)(written)

    np.testing.assert_array_equal(written.read_field("p"), P_AT_HALF)


def test_open_fields_reads_two_cases_one_after_the_other(written: CaseDir, tmp_path: Path) -> None:
    other = (from_template(CAVITY) | overlay(FAN_CURVE_BOUNDARY) | block_mesh()).build_at(
        tmp_path / "other"
    )

    with open_fields(written, time="0.5") as fields:
        first = fields["p"]
    with open_fields(other) as fields:
        second = fields["p"]

    np.testing.assert_array_equal(first, P_AT_HALF)
    # Not P_AT_HALF: the second case's own numbers, written in fanCurveBoundary's 0/p.
    np.testing.assert_array_equal(second, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])


def test_open_fields_restores_foam_case(written: CaseDir, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOAM_CASE", "/before")
    monkeypatch.setenv("FOAM_CASENAME", "before")

    with open_fields(written) as fields:
        fields["p"]

    assert (os.environ["FOAM_CASE"], os.environ["FOAM_CASENAME"]) == ("/before", "before")


def test_open_fields_missing_field_raises_file_not_found(written: CaseDir) -> None:
    with open_fields(written) as fields, pytest.raises(FileNotFoundError, match="no field 'T'"):
        fields["T"]
