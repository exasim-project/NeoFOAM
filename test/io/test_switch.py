# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Switch`` reads the words ``Foam::Switch`` accepts (Switch.C) and nothing else."""

import pytest
from pydantic import TypeAdapter, ValidationError

from neofoam.io import Switch

_SWITCH = TypeAdapter(Switch)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("true", True), ("false", False), ("on", True), ("off", False),
        ("yes", True), ("no", False), ("y", True), ("n", False),
        ("t", True), ("f", False), ("none", False), ("1", True), ("0", False),
        ("  Yes  ", True), ("OFF", False), (True, True), (0, False),
    ],
)  # fmt: skip
def test_switch_reads_foam_switch_word(word: object, expected: bool) -> None:
    assert _SWITCH.validate_python(word) is expected


def test_switch_unknown_word_raises_value_error_naming_it() -> None:
    with pytest.raises(ValidationError, match="'maybe'"):
        _SWITCH.validate_python("maybe")


def test_switch_unknown_word_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="Foam::Switch"):
        _SWITCH.validate_python("maybe")
