# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Find the entry a name stands for among keyed candidates, through injectable steps."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, TypeVar

from pydantic import BaseModel, PrivateAttr, SerializerFunctionWrapHandler

_Remembered = TypeVar("_Remembered", bound="Remembered")

#: One way of finding ``name`` among the candidates of a lookup; ``None`` when it finds none.
Step = Callable[[str, "Lookup"], Optional["Hit"]]


@dataclass(frozen=True)
class Hit:
    """The candidate key a name stands for, with the defaults that name implies.

    Returned by a :class:`Lookup`; ``defaults`` go beneath the entries written with the
    name (``GAMG`` is ``Cg`` with its multigrid preconditioner). Immutable.

    Example::

        Hit("Cg", {"preconditioner": "Multigrid"})
    """

    key: str
    defaults: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Lookup:
    """The first hit of ``steps`` for a name among ``candidates``, ``None`` when none hits.

    Use it wherever a name may stand for a candidate under another key: an OpenFOAM
    alias of a plugin, a ``default`` entry. Pass the steps in the order they should be
    tried: :func:`exact`, :func:`fallback`, :func:`aliases`, or any :data:`Step`.
    ``candidates`` is read at each call, so build the lookup over a live mapping to see
    entries added later. Thread-safe as long as the candidates do not change during a call.

    Example::

        Lookup({"p": ..., "default": ...}, (exact, fallback("default")))("U")  # Hit("default")
    """

    candidates: Mapping[str, Any]
    steps: tuple[Step, ...]

    def __call__(self, name: str) -> Optional[Hit]:
        """The hit of the first step that finds ``name``."""
        for step in self.steps:
            hit = step(name, self)
            if hit is not None:
                return hit
        return None


def exact(name: str, lookup: Lookup) -> Optional[Hit]:
    """The candidate keyed ``name`` itself."""
    return Hit(name) if name in lookup.candidates else None


def fallback(key: str) -> Step:
    """A step that finds the candidate ``key`` for any name, such as OpenFOAM's ``default``.

    Use it last: every name it is asked for hits, as long as ``key`` is a candidate.

    Example::

        Lookup(schemes, (exact, fallback("default")))("div(phi,U)")  # Hit("default")
    """

    def step(name: str, lookup: Lookup) -> Optional[Hit]:
        return Hit(key) if key in lookup.candidates else None

    return step


def aliases(attr: str) -> Step:
    """A step that finds the candidate whose mapping ``attr`` lists the name as an alias.

    The candidates are classes; ``attr`` maps each alias to the defaults it implies, which
    the hit carries. The first candidate listing the name wins.

    Example::

        Lookup(plugins, (exact, aliases("openfoam_aliases")))("GAMG")  # Hit("Cg", {...})
    """

    def step(name: str, lookup: Lookup) -> Optional[Hit]:
        return next(
            (
                Hit(key, getattr(candidate, attr)[name])
                for key, candidate in lookup.candidates.items()
                if name in getattr(candidate, attr, {})
            ),
            None,
        )

    return step


class Remembered(BaseModel):
    """A model that can hold the input it was validated from, for :func:`remember_as_read`.

    Use it as the base of every plugin a :class:`Lookup` may find under another name, so
    the plugin dumps as the user spelled it. The input travels with the model: a
    ``model_copy``, ``copy.deepcopy`` or pickle round trip keeps it. It does not count
    towards equality: a model read from an alias equals the same model built directly.

    Example::

        class CgConfig(Remembered):
            solver: Literal["Cg"] = "Cg"
    """

    # The input as read and the fields as validated from it; None when not read via a lookup.
    _as_read: Optional[tuple[Any, dict[str, Any]]] = PrivateAttr(None)

    def __eq__(self, other: object) -> bool:
        """Equal as pydantic models are, whatever input either was read from."""
        return super(Remembered, _unread(self)).__eq__(_unread(other))


def _unread(value: Any) -> Any:
    """``value``, or a copy of it that holds no input as read."""
    if not isinstance(value, Remembered) or value._as_read is None:
        return value
    unread = value.model_copy()
    unread._as_read = None
    return unread


def remember_as_read(read: Any, model: _Remembered) -> _Remembered:
    """``model``, remembered as validated from ``read``, so :func:`as_read` gives ``read``.

    Use it on a model validated under the key a :class:`Lookup` found for the name ``read``
    gives, so a dump writes the name as the user spelled it. ``read`` is copied, so a later
    change to it is not dumped. The model holds the record (:class:`Remembered`), so its
    copies and pickles keep it; any other model raises a ``TypeError``.

    Example::

        remember_as_read({"solver": "GAMG"}, Cg(preconditioner="Multigrid"))
    """
    if not isinstance(model, Remembered):
        raise TypeError(
            f"{type(model).__name__} cannot remember the input {read!r} it was read from: "
            "derive it from neofoam.core.lookup.Remembered"
        )
    model._as_read = (copy.deepcopy(read), copy.deepcopy(dict(model)))
    return model


def as_read(value: Any) -> Any:
    """The input ``value`` was remembered from, unless it changed since; else ``value`` itself.

    Use it in the serializer of a container whose items a validator passed to
    :func:`remember_as_read`; :func:`dump_as_read` does it for one item. The input is
    given as a copy, and as read: the model's serializer and the dump's options, such as
    ``exclude``, do not apply to it. Thread-safe.

    Example::

        handler({key: as_read(block) for key, block in blocks.items()})
    """
    held = value._as_read if isinstance(value, Remembered) else None
    return copy.deepcopy(held[0]) if held is not None and dict(value) == held[1] else value


def dump_as_read(value: Any, handler: SerializerFunctionWrapHandler) -> Any:
    """A wrap serializer that writes ``value`` as read (:func:`as_read`), else its dump.

    Use it as ``core_schema.wrap_serializer_function_ser_schema(dump_as_read)`` on a schema
    whose validator passes what it renamed to :func:`remember_as_read`. Thread-safe.

    Example::

        serialization = core_schema.wrap_serializer_function_ser_schema(dump_as_read)
        core_schema.no_info_wrap_validator_function(validate, schema, serialization=serialization)
    """
    read = as_read(value)
    return handler(value) if read is value else read
