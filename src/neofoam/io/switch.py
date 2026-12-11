# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Switch``: a config field type that reads every ``Foam::Switch`` spelling."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BeforeValidator

__all__ = ["Switch"]

# Foam::Switch's names (Switch.C), plus the 0/1 labels it also accepts.
_SWITCH = {
    "true": True, "false": False, "on": True, "off": False, "yes": True, "no": False,
    "y": True, "n": False, "t": True, "f": False, "none": False, "1": True, "0": False,
}  # fmt: skip


def _parse_switch(value: Any) -> Any:
    """A ``Foam::Switch`` word as ``bool``; a non-string is left to pydantic."""
    if not isinstance(value, str):
        return value
    try:
        return _SWITCH[value.strip().lower()]
    except KeyError:
        raise ValueError(f"Cannot parse {value!r} as a Foam::Switch") from None


Switch = Annotated[bool, BeforeValidator(_parse_switch)]
"""A ``bool`` config field that accepts every ``Foam::Switch`` word.

Use it for the bool fields of configs read from OpenFOAM dictionaries
(``yes``/``no``, ``on``/``off``, ``y``/``n``, ``t``/``f``, ``none``, ``1``/``0``,
any case, surrounding blanks ignored); plain ``bool`` takes only pydantic's
spellings. A word outside the list raises ``ValueError`` naming it.

Example::

    class PisoConfig(BaseConfig):
        momentumPredictor: Switch = True
"""
