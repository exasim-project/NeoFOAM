# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The iteration state of a region: declared objects, snapshotted and restored in place.

Pure numpy and plain-Python objects: a backend's handler only differs in its
``save``/``restore`` pair.
"""

from __future__ import annotations

import numpy as np
import pytest

from neofoam.framework.coupling import IterationState, register_state_handler


class _History:
    """A stand-in for a C++-backed object: state only reachable through its methods."""

    def __init__(self) -> None:
        self.values: list[float] = []


register_state_handler(
    _History, lambda history: list(history.values), lambda history, saved: _set(history, saved)
)


def _set(history: _History, saved: list[float]) -> None:
    """Restore ``history`` in place."""
    history.values[:] = saved


def test_a_snapshot_restores_a_field_in_place() -> None:
    fields = {"T": np.array([1.0, 2.0])}
    temperature = fields["T"]
    state = IterationState()
    state.declare("T")
    snapshot = state.snapshot(fields)
    temperature += 5.0

    snapshot.restore(fields)

    assert fields["T"] is temperature
    np.testing.assert_array_equal(temperature, [1.0, 2.0])


def test_a_snapshot_restores_again_after_each_change() -> None:
    history = _History()
    state = IterationState()
    state.declare(history=history)
    snapshot = state.snapshot({})

    for value in (1.0, 2.0):
        history.values.append(value)
        snapshot.restore({})

    assert history.values == []


def test_restoring_a_field_rebound_since_the_snapshot_raises() -> None:
    fields = {"T": np.array([1.0, 2.0])}
    state = IterationState()
    state.declare("T")
    snapshot = state.snapshot(fields)
    fields["T"] = fields["T"] + 5.0

    with pytest.raises(RuntimeError, match=r"fields \['T'\] were rebound"):
        snapshot.restore(fields)

    np.testing.assert_array_equal(fields["T"], [6.0, 7.0])


def test_declaring_an_object_without_a_handler_raises() -> None:
    state = IterationState()

    with pytest.raises(TypeError, match="'log' is a list, which has no state handler"):
        state.declare(log=[])


def test_a_field_missing_from_the_fields_raises() -> None:
    state = IterationState()
    state.declare("T")

    with pytest.raises(KeyError, match=r"\['T'\]"):
        state.snapshot({})


def test_nothing_declared_is_empty() -> None:
    assert not IterationState()
