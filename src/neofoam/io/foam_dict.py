# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Build an in-memory pybFoam dictionary from plain Python values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pybFoam as pyf


def _as_text(value: Any) -> Any:
    """``value`` as pybFoam stores it at full precision."""
    # pybFoam's set(float) keeps only 6 significant digits; a number written as text
    # is parsed by OpenFOAM at full precision.
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, Sequence) and not isinstance(value, str):
        return "(" + " ".join(str(_as_text(v)) for v in value) + ")"
    return value


def to_foam(values: Mapping[str, Any]) -> Any:
    """A new ``pybFoam.dictionary`` holding ``values``; ``None`` values are left out.

    Use it to hand a binding that takes a dictionary (``pyf.setRefCell``) values a
    config already typed, instead of a dictionary read in solver code. Floats keep
    full precision, a ``bool`` becomes ``yes``/``no``, a sequence an OpenFOAM list,
    a nested mapping a sub-dictionary. Returns a fresh object; thread-safe.

    Example::

        ref = to_foam({"pRefCell": 0, "pRefValue": 100000.5})
    """
    out = pyf.dictionary()
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            out.add(key, to_foam(value))
        else:
            out.set(key, _as_text(value))
    return out
