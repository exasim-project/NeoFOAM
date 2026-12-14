# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Fill an in-memory NeoN dictionary from plain Python values."""

from __future__ import annotations

from typing import Any


def to_neon(values: dict[str, Any], target: Any) -> Any:
    """``target``, a NeoN dictionary, filled with ``values``, keeping each value's type.

    Use it to build the in-memory NeoN dictionaries a run hands to NeoN, from values a
    config already typed; keys are stored literally. A nested ``dict`` becomes a
    sub-dictionary of the same type as ``target``. Mutates ``target``; not thread-safe.

    Example::

        settings = to_neon({"solver": "CG", "maxIter": 100}, neon.Dictionary())
    """
    inserters = {
        str: target.insert_string,
        int: target.insert_int,
        float: target.insert_double,
        bool: target.insert_bool,
    }
    for key, value in values.items():
        if isinstance(value, dict):
            target.insert_dict(key, to_neon(value, type(target)()))
        else:
            inserters[type(value)](key, value)
    return target
