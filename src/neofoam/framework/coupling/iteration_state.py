# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The state a region restores before every repeated coupling pass: :class:`IterationState`."""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

# the saved copy of an object's state
Save = Callable[[Any], Any]

# put the saved copy back into the object, in place
Restore = Callable[[Any, Any], None]

_handlers: dict[type, tuple[Save, Restore]] = {}


def register_state_handler(kind: type, save: Save, restore: Restore) -> None:
    """Save and restore the state of ``kind`` (and its subclasses) for :class:`IterationState`.

    ``save(obj)`` returns a copy of the state, ``restore(obj, saved)`` writes it
    back into ``obj`` in place: the region keeps working on the same object, which
    for a C++-backed field cannot be deep-copied generically. A backend registers
    its types at import; a later registration of ``kind`` replaces the earlier one.
    Registering is not thread safe, saving and restoring are. Example::

        register_state_handler(np.ndarray, np.copy, np.copyto)
    """
    _handlers[kind] = (save, restore)


def _handler(obj: Any, name: str) -> tuple[Save, Restore]:
    """The handler of the nearest registered class of ``obj``; ``TypeError`` for none."""
    for kind in type(obj).__mro__:
        if kind in _handlers:
            return _handlers[kind]
    raise TypeError(
        f"the iteration state '{name}' is a {type(obj).__qualname__}, which has no state "
        "handler (register_state_handler)"
    )


register_state_handler(np.ndarray, np.copy, np.copyto)


class StateSnapshot:
    """The saved state of an :class:`IterationState`; :meth:`restore` puts it back.

    Restoring keeps the snapshot: it can be restored again, e.g. before every
    repeated pass of a time step. Take one with :meth:`IterationState.snapshot`.
    Example::

        snapshot = coupling(ctx).iteration_state.snapshot(ctx.fields)
        snapshot.restore(ctx.fields)  # before each repeated pass
    """

    def __init__(
        self, fields: list[tuple[str, Any, Any, Restore]], objects: list[tuple[Any, Any, Restore]]
    ) -> None:
        self._fields = fields
        self._objects = objects

    def restore(self, fields: Mapping[str, Any]) -> None:
        """Write the saved state back into the objects it was taken from.

        ``fields``: the region's ``ctx.fields``; ``RuntimeError``, before restoring
        anything, for a saved field no longer bound there: restoring the object
        the snapshot holds would leave the field the region now uses unrestored.
        Restore only within the time step (time index) of the snapshot: old-time
        values are not saved, so a restore after the time advanced mixes times.
        """
        rebound = [name for name, obj, _, _ in self._fields if fields.get(name) is not obj]
        if rebound:
            raise RuntimeError(
                f"the iteration state's fields {rebound} were rebound in ctx.fields since "
                "the snapshot; update a declared field in place instead of replacing it"
            )
        for _, obj, saved, restore in self._fields:
            restore(obj, saved)
        for obj, saved, restore in self._objects:
            restore(obj, saved)


class IterationState:
    """The part of a region's state a repeated coupling pass starts from; empty by default.

    An implicit coupling repeats a region's passes within a time step; a region
    whose solve is not idempotent (in-place accumulation, history variables, a
    moving mesh) declares that state here. Its coupling ops snapshot it at the
    first pass of a time step and restore it before every repeated pass; a region
    that declares nothing pays nothing. :meth:`snapshot` works outside the loop
    too (an external coupling library's checkpoints). Declare before the run; not
    thread safe. Example::

        state = coupling(ctx).iteration_state
        state.declare("T", history=self.history)  # ctx.fields["T"] and an explicit object
    """

    def __init__(self) -> None:
        self._fields: list[str] = []
        self._objects: dict[str, Any] = {}

    def declare(self, *fields: str, **objects: Any) -> None:
        """Add the entries ``fields`` of ``ctx.fields`` (looked up at each snapshot), ``objects``.

        ``TypeError`` for an object of a type without a state handler.
        """
        for name, obj in objects.items():
            _handler(obj, name)
        self._fields.extend(fields)
        self._objects.update(objects)

    def __bool__(self) -> bool:
        return bool(self._fields or self._objects)

    def snapshot(self, fields: Mapping[str, Any]) -> StateSnapshot:
        """Save the declared state now; ``fields``: the region's ``ctx.fields``.

        Saves the current values only, not the old-time ones: the snapshot may only
        be restored within the same time step (time index).
        """
        missing = [name for name in self._fields if name not in fields]
        if missing:
            raise KeyError(f"the iteration state names the fields {missing}, which ctx has not")
        return StateSnapshot(
            [(name, fields[name], *self._save(fields[name], name)) for name in self._fields],
            [(obj, *self._save(obj, name)) for name, obj in self._objects.items()],
        )

    @staticmethod
    def _save(obj: Any, name: str) -> tuple[Any, Restore]:
        """The saved copy of ``obj`` and how to restore it."""
        save, restore = _handler(obj, name)
        return save(obj), restore
