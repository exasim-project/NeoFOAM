# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the field-comparison helpers.

The helpers read each case in an isolated subprocess (OpenFOAM's per-process
global state corrupts a second in-process ``Foam::Time`` read), so two reads
must reflect their own cases and identical cases must compare equal.
"""

import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from _helpers import run_solver
from _templates import LAMINAR_BOX
from foamlib import FoamFieldFile

from neofoam.fields.bc import FixedValueBC
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, field, patch

from .comparison_helpers import (
    FieldLimits,
    assert_fields_match,
    read_internal_fields,
    setup_case,
)

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_PITZ = _REPO_ROOT / "tutorials" / "pitzDaily"


def test_identical_cases_compare_equal(tmp_path: Path) -> None:
    case_a = tmp_path / "a"
    setup_case(_PITZ, case_a, end_time=0.001, write_interval=0.001)
    case_b = tmp_path / "b"
    shutil.copytree(case_a, case_b)

    fields_a = read_internal_fields(case_a, case_a / "0", ["p", "U"])
    fields_b = read_internal_fields(case_b, case_b / "0", ["p", "U"])

    for name in ("p", "U"):
        np.testing.assert_allclose(fields_a[name], fields_b[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize(
    ("metric", "limit"),
    [("atol", 1e-3), ("rtol", 1e-5), ("range", 1e-4), ("l2", 9.52e-6)],
)
def test_each_metric_allows_an_error_of_1e_3(
    tmp_path: Path, metric: Literal["atol", "rtol", "range", "l2"], limit: float
) -> None:
    """``p`` runs from 100 to 110 (L2 mean 105.04), so each limit allows a shift of 1e-3."""
    reference = tmp_path / "reference"
    setup_case(_PITZ, reference, end_time=0.001, write_interval=0.001)
    shutil.copytree(reference / "0", reference / "0.001")
    n_cells = len(read_internal_fields(reference, reference / "0", ["p"])["p"])
    p = np.linspace(100.0, 110.0, n_cells)
    FoamFieldFile(reference / "0.001" / "p").internal_field = p

    case = tmp_path / "case"
    shutil.copytree(reference, case)

    FoamFieldFile(case / "0.001" / "p").internal_field = p + 0.9e-3
    assert_fields_match(case, reference, {"p": {metric: limit}})

    FoamFieldFile(case / "0.001" / "p").internal_field = p + 1.1e-3
    with pytest.raises(AssertionError, match=f"p: {metric} limit"):
        assert_fields_match(case, reference, {"p": {metric: limit}})


@pytest.fixture
def pipeline() -> Pipeline:
    """The laminar box, written at both of its time steps."""
    return LAMINAR_BOX | block_mesh() | patch("system/controlDict", writeInterval=1)


def test_assert_fields_match_passes_for_two_runs_of_one_case(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    run = run_solver("pimpleFoam", pipeline.build_at(tmp_path / "a"))
    reference = run_solver("pimpleFoam", pipeline.build_at(tmp_path / "b"))

    limits: FieldLimits = {"U": {"range": 1e-12}, "p": {"range": 1e-12}}
    assert_fields_match(run.case.path, reference.case.path, limits, "box")


def test_assert_fields_match_fails_naming_the_field_that_differs(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    run = run_solver("pimpleFoam", pipeline.build_at(tmp_path / "a"))
    faster_inflow = field("U", bc={"inlet": FixedValueBC(value=(2.0, 0.0, 0.0))})
    reference = run_solver("pimpleFoam", (pipeline | faster_inflow).build_at(tmp_path / "b"))

    limits: FieldLimits = {"U": {"range": 1e-10}, "p": {"range": 1e-10}}
    with pytest.raises(AssertionError, match="box U: range limit"):
        assert_fields_match(run.case.path, reference.case.path, limits, "box")


def test_assert_fields_match_fails_on_different_written_times(
    case: CaseDir, tmp_path: Path
) -> None:
    run = run_solver("pimpleFoam", case).case.path
    earlier = tmp_path / "earlier"
    shutil.copytree(run, earlier)
    shutil.rmtree(earlier / "0.0002")

    with pytest.raises(AssertionError, match="box times: 0.0002 and 0.0001"):
        assert_fields_match(run, earlier, {"U": {"range": 1e-10}}, "box")
