# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Data models hold Array (or Scalar) fields only; a model's key is its field names."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from neofoam.framework.coupling import Array, FaceData, Scalar, ValueData
from neofoam.framework.coupling.data import check_model, key


class WallTemperature(FaceData):
    T: Array


class _Plain(FaceData):
    q: Array
    h: float


class _Listed(FaceData):
    weights: list[float]


class _Value(ValueData):
    q: Scalar


class _Vector(ValueData):
    U: Array


class _Bare(BaseModel):
    q: Array


@pytest.mark.parametrize(
    ("model", "error"),
    [
        (_Plain, "_Plain.h is not Array: a FaceData holds Array fields only"),
        (_Listed, "_Listed.weights is not Array"),
        (_Vector, "_Vector.U is not Scalar: a ValueData holds Scalar fields only"),
        (
            _Bare,
            "declares <class .*_Bare'>, which is no FaceData, PointData, CellData, ValueData",
        ),
    ],
    ids=["float", "list", "array in ValueData", "no data base"],
)
def test_a_data_model_holds_fields_of_its_kind_only(model: type, error: str) -> None:
    with pytest.raises(TypeError, match=error):
        check_model(model, "A.send (@coupled.sends)")


def test_a_value_model_holds_scalars() -> None:
    assert check_model(_Value, "A.send") is _Value


class _Pair(FaceData):
    h: Array
    T_sink: Array


def test_a_model_s_key_is_its_sorted_field_names() -> None:
    assert (key(WallTemperature), key(_Pair)) == ("T", "T_sink,h")
