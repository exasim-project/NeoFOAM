# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Several named outputs of one op in the single array a ``_parity.Worker`` sends back."""

from __future__ import annotations

import numpy as np


def pack(**outputs: np.ndarray) -> np.ndarray:
    """The values of all *outputs*, each with the name of its output."""
    packed = np.empty(
        sum(map(len, outputs.values())), dtype=[("output", "U8"), ("value", np.float64)]
    )
    packed["output"] = np.repeat(list(outputs), [len(values) for values in outputs.values()])
    packed["value"] = np.concatenate(list(outputs.values()))
    return packed


def unpack(packed: np.ndarray, name: str) -> np.ndarray:
    values: np.ndarray = packed["value"][packed["output"] == name]
    return values
