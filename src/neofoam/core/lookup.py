# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Find the entry a name stands for among keyed candidates, through injectable steps."""

from __future__ import annotations

import copy
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, TypeVar

from pydantic import BaseModel, SerializerFunctionWrapHandler

_Model = TypeVar("_Model", bound=BaseModel)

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


# A model validated from a name it was looked up by -> (its input, a copy as validated).
_AS_READ: dict[int, tuple[Any, BaseModel]] = {}


def remember_as_read(read: Any, model: _Model) -> _Model:
    """``model``, remembered as validated from ``read``, so :func:`as_read` gives ``read``.

    Use it on a model validated under the key a :class:`Lookup` found for the name ``read``
    gives, so a dump writes the name as the user spelled it. ``read`` is copied, so a later
    change to it is not dumped. The record lives as long as ``model``; a copy of ``model``
    is not remembered. Recording is thread-safe.

    Example::

        remember_as_read({"solver": "GAMG"}, Cg(preconditioner="Multigrid"))
    """
    _AS_READ[id(model)] = (copy.deepcopy(read), model.model_copy(deep=True))
    weakref.finalize(model, _AS_READ.pop, id(model), None)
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
    held = _AS_READ.get(id(value))
    return copy.deepcopy(held[0]) if held is not None and value == held[1] else value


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
