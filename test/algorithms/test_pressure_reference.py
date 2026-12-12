# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for :class:`neofoam.algorithms.PressureReference`.

The payload every pressure-velocity algorithm publishes on ``ctx.models`` for
its corrector. It replaced a bare ``dict`` with string keys, so what is worth
pinning is exactly the contract the corrector relies on: three named attributes,
and immutability — the reference is computed once at initialisation and read on
every corrector pass of every time step, so an operation must not be able to
edit it in place.

The dataclass is pure Python: its *values* come from ``Foam::setRefCell``
and are pinned per solver where that call happens — e.g.
``test/solver/incompressibleVoF/models/pressure_velocity/test_pressure_reference.py``.
:class:`PressureReferenceConfig`, the entries handed to ``setRefCell``, is read
from ``cases/pressure_reference``.
"""

import dataclasses
from pathlib import Path

import pybFoam as pyf
import pytest

from neofoam.algorithms import PressureReference
from neofoam.algorithms.pressure_reference import PressureReferenceConfig

_CASE = Path(__file__).parent / "cases" / "pressure_reference"


def test_pressure_reference_carries_the_cell_the_value_and_the_flag() -> None:
    reference = PressureReference(cell=2, value=50.0, needs_ref=True)
    assert reference.cell == 2
    assert reference.value == 50.0
    assert reference.needs_ref is True


def test_pressure_reference_is_immutable() -> None:
    reference = PressureReference(cell=-1, value=0.0, needs_ref=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        reference.cell = 0  # type: ignore[misc]


# --- PressureReferenceConfig: the fvSolution entries setRefCell takes ------
# The case sets values with more than the 6 significant digits pybFoam's
# set(float) keeps, so a dictionary built through set(float) would fail them.


def test_pressure_reference_config_reads_the_block_it_is_loaded_from() -> None:
    ref = PressureReferenceConfig.load(case_dir=_CASE, subdict=("PISO",))
    assert (ref.p_rghRefPoint, ref.p_rghRefValue, ref.pRefCell) == (
        [0.0, 0.0, 0.1234567891],
        0.1234567891,
        None,
    )


@pytest.mark.parametrize(
    ("block", "field_name", "expected"),
    [("PIMPLE", "p", True), ("PIMPLE", "p_rgh", False), ("PISO", "p_rgh", True)],
)
def test_pressure_reference_config_has_a_cell_or_a_point(
    block: str, field_name: str, expected: bool
) -> None:
    ref = PressureReferenceConfig.load(case_dir=_CASE, subdict=(block,))
    assert ref.has(field_name) is expected


def test_pressure_reference_config_foam_dict_keeps_a_large_value() -> None:
    ref = PressureReferenceConfig.load(case_dir=_CASE, subdict=("PIMPLE",))
    foam = ref.as_foam_dict()
    assert (foam.get[int]("pRefCell"), foam.get[float]("pRefValue")) == (3, 100000.5)


def test_pressure_reference_config_foam_dict_keeps_ten_digits() -> None:
    ref = PressureReferenceConfig.load(case_dir=_CASE, subdict=("PISO",))
    foam = ref.as_foam_dict()
    assert foam.get[pyf.vector]("p_rghRefPoint")[2] == 0.1234567891
    assert foam.get[float]("p_rghRefValue") == 0.1234567891


def test_pressure_reference_config_foam_dict_leaves_unset_entries_out() -> None:
    ref = PressureReferenceConfig.load(case_dir=_CASE, subdict=("SIMPLE",))
    assert list(ref.as_foam_dict().keys()) == []
