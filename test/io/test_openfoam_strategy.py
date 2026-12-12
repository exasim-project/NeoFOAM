# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The OpenFOAM read hands every leaf to its config field as pybFoam types it.

No text round trip: the field type validates the value, so a label field refuses a
scalar (``1e-06`` and ``2.0`` alike, as OpenFOAM's label read does) instead of
truncating it, a scalar field takes a label, and a key no config declares (an open
solver-block key such as ``nSweeps``) keeps pybFoam's type. The case is
``cases/typed_entries``; each bad label sits in its own file of that case.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from neofoam.foam import fvSolution
from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig
from neofoam.framework.model import Model

CASE = Path(__file__).parent / "cases" / "typed_entries"


def _slice() -> type[fvSolution]:
    """An ``fvSolution`` slice that declares the ``U`` solver, ``UFinal`` included."""
    sub = Model("TypedEntries").config(fvSolution)
    sub.add("U")
    return sub


def test_read_open_solver_key_keeps_its_label_type() -> None:
    loaded = _slice().load(case_dir=CASE, validate=False)

    assert loaded.solvers["U"]["nSweeps"] == 2
    assert type(loaded.solvers["U"]["nSweeps"]) is int


@pytest.mark.parametrize("file", ["scalarCorrectors", "wholeScalarCorrectors"])
def test_read_label_field_refuses_a_scalar(file: str) -> None:
    with pytest.raises(ValidationError, match="nCorrectors"):
        PimpleAlgorithmConfig.load(case_dir=CASE, file=f"system/{file}")


def test_read_scalar_field_takes_a_label() -> None:
    loaded = _slice().load(case_dir=CASE)

    assert loaded.solvers["U"]["tolerance"] == 1.0
    assert type(loaded.solvers["U"]["tolerance"]) is float


def test_read_switch_word_parses() -> None:
    assert PimpleAlgorithmConfig.load(case_dir=CASE).momentumPredictor is False


def test_read_last_written_pattern_covers_a_declared_name() -> None:
    loaded = _slice().load(case_dir=CASE, validate=False)

    assert loaded.solvers["U"]["nSweeps"] == 2
    assert loaded.solvers["UFinal"]["nSweeps"] == 3
