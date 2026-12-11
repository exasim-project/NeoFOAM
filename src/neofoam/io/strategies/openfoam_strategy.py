# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

"""OpenFOAM dictionary reading and writing strategy via pybFoam.

Read path: convert the pybFoam dictionary to a plain ``dict`` of strings and
nested dicts, then coerce primitive scalars (``int``, ``float``, ``bool``)
to the types the Pydantic model declares via :data:`READ_DISPATCH` — so
callers using ``BaseConfig.load(validate=False)`` see typed values
(matching the JSON/YAML strategies, which get them for free from their
native formats). Failing coercions (``count not_an_integer;`` for a field
typed as ``int``) raise ``ValueError`` eagerly with file context, ahead of
Pydantic validation. Discriminated-union schemes (``DivScheme = Annotated[
Union[...], BeforeValidator(...)]``) parse themselves from the raw string,
and ``ConfigDict(extra="allow")`` extras pass through unchanged (no schema
to guide their type).

Write path: ``model_dump(by_alias=True)`` produces a ``dict`` tree which one
walker pushes into the pybFoam dictionary, dispatching scalars through
:data:`WRITE_DISPATCH` (``bool`` → ``yes``/``no``, OpenFOAM's Switch
encoding).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Literal,
    Optional,
    Union,
    get_args,
    get_origin,
)

import pybFoam as pyf
from pydantic import BaseModel, TypeAdapter
from pydantic.fields import FieldInfo

from neofoam.io.dictionary import Dictionary, _is_pattern
from neofoam.io.switch import Switch


def _read_scalar(raw: str) -> float:
    """Parse a plain (``1e-05``) or dimensioned (``[ 0 2 -1 0 0 0 0 ] 1e-05``) entry."""
    return float(raw.rsplit("]", 1)[-1].split()[-1])


_SWITCH_ADAPTER: TypeAdapter[bool] = TypeAdapter(Switch)


READ_DISPATCH: dict[type, Callable[[str], Any]] = {
    str: lambda v: v,
    int: int,
    float: _read_scalar,
    bool: _SWITCH_ADAPTER.validate_python,
}


def foam_key(key: str) -> Union[str, pyf.Pattern]:
    """The pybFoam key for ``key``: a double-quoted key is the regex entry it spells."""
    if len(key) > 1 and key.startswith('"') and key.endswith('"'):
        return pyf.Pattern(key[1:-1])
    return key


WRITE_DISPATCH: dict[type, Callable[[Any, Any, Any], None]] = {
    str: lambda d, key, v: d.set(key, v),
    int: lambda d, key, v: d.set(key, v),
    float: lambda d, key, v: d.set(key, v),
    bool: lambda d, key, v: d.set(key, "yes" if v else "no"),
}


def foam_header(path: Path) -> dict[str, str]:
    """A minimal ``FoamFile`` header for a plain OpenFOAM dictionary file.

    Field configs synthesise their own header (``class`` = ``volVectorField``
    etc., see :mod:`neofoam.fields.schema`); generic dict configs
    (``controlDict``, ``fvSchemes``, ``transportProperties``, …) carry no
    header field, so the writer injects this one — ``class dictionary`` with
    ``object`` taken from the file name — making a from-scratch case readable
    by OpenFOAM without copying a template.
    """
    return {
        "version": "2.0",
        "format": "ascii",
        "class": "dictionary",
        "object": path.stem,
    }


def _alias(name: str, field_info: FieldInfo) -> str:
    """The key a field is read from: its validation alias, its alias or its name."""
    return str(field_info.validation_alias or field_info.alias or name)


def _field_aliases(section: type[BaseModel]) -> list[str]:
    """The keys the fields of ``section`` are read from."""
    return [_alias(name, info) for name, info in section.model_fields.items()]


def _to_python(foam_dict: Any, section: Optional[type[BaseModel]] = None) -> dict[str, Any]:
    """Convert a dictionary into a plain ``dict`` of strings/sub-dicts.

    Only literal entries are taken: a regex entry such as ``"(U|k)"`` is no key of
    the result. A key a field of ``section`` is read from that no literal entry
    spells is read through OpenFOAM's own matching, so ``"(U|k)"`` gives ``U`` when
    ``section`` declares it. Nested sections declared as models resolve their keys
    the same way.
    """
    if not isinstance(foam_dict, Dictionary):
        foam_dict = Dictionary(foam_dict)  # callers on develop pass a pybFoam dictionary
    out: dict[str, Any] = {}
    for key in foam_dict._backend.keys():
        if not _is_pattern(key):
            out[key] = _entry(foam_dict, key, section)
    if section is None:
        return out
    for key in _field_aliases(section):
        if key not in out and key in foam_dict:
            out[key] = _entry(foam_dict, key, section)
    return out


def _entry(foam_dict: Dictionary, key: str, section: Optional[type[BaseModel]]) -> Any:
    """One leaf as OpenFOAM text, or a sub-dict converted with its declared section model."""
    value = foam_dict[key]
    if isinstance(value, Dictionary):
        return _to_python(value, _section_model(section, key))
    if isinstance(value, list) and _is_list_field(section, key):
        return value  # NeoN / mapping: the typed list (pybFoam gives a list as text)
    return _as_text(value)


def _as_text(value: Any) -> str:
    """A leaf as OpenFOAM text: config schemas parse text (schemes, dimensioned values)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def _is_list_field(section: Optional[type[BaseModel]], key: str) -> bool:
    """Whether ``section`` reads ``key`` into a ``list``/``tuple`` field."""
    if section is None:
        return False
    for name, info in section.model_fields.items():
        if _alias(name, info) == key:
            return get_origin(info.annotation) in (list, tuple)
    return False


@dataclass(frozen=True)
class DeclaredEntries:
    """Marks a ``dict``-typed sub-dict with the model whose fields name its declared entries.

    Use it as ``Annotated[dict[str, ...], DeclaredEntries(model)]`` where a sub-dict keeps
    every entry under its own key, yet some keys are declared: reading resolves those
    through the declared field keys of ``model``, as for a sub-dict declared as a model.
    Immutable and thread-safe.

    Example::

        solvers: Annotated[dict[str, Any], DeclaredEntries(create_model("U", U=(Any, None)))]
    """

    model: type[BaseModel]


def _section_model(section: Optional[type[BaseModel]], key: str) -> Optional[type[BaseModel]]:
    """The model that ``section`` declares for the sub-dict ``key``, if any."""
    if section is None:
        return None
    for name, field_info in section.model_fields.items():
        if _alias(name, field_info) != key:
            continue
        typ = _unwrap_type(field_info.annotation)
        if isinstance(typ, type) and issubclass(typ, BaseModel):
            return typ
        if get_origin(typ) is Annotated:
            marks = [mark for mark in get_args(typ)[1:] if isinstance(mark, DeclaredEntries)]
            return marks[0].model if marks else None
    return None


def _unwrap_type(tp: Any) -> Any:
    """Peel ``Annotated``, ``Optional``, ``Union``, and ``Literal`` wrappers."""
    if get_origin(tp) is Annotated:
        tp = get_args(tp)[0]
    if get_origin(tp) in (Optional, Union):
        args = [a for a in get_args(tp) if a is not type(None)]
        # A union that accepts ``str`` can hold the raw OpenFOAM text (e.g.
        # ``FieldValue`` = ``float | list | str | NonUniform``, whose on-disk form
        # is ``"uniform (0 0 0)"``); leave it uncoerced and let Pydantic validate.
        if str in args:
            return str
        if args:
            tp = args[0]
    if get_origin(tp) is Literal:
        return str
    return tp


def _read_fields(model_cls: type[BaseModel], data: dict[str, Any]) -> dict[str, Any]:
    """Walk the model schema; coerce string scalars via :data:`READ_DISPATCH`.

    OpenFOAM is a textual format — every leaf comes back as a string. The
    dispatch table maps a declared primitive type to its parser; a missing
    entry leaves the value untouched (e.g. ``dict[str, Any]`` fields, raw
    sub-dicts for downstream `BeforeValidator` parsing). Nested
    ``BaseModel`` fields recurse; ``extra="allow"`` extras pass through
    unchanged.
    """
    out: dict[str, Any] = {}
    for name, field_info in model_cls.model_fields.items():
        key = _alias(name, field_info)
        if key not in data:
            continue
        value = data[key]
        typ = _unwrap_type(field_info.annotation)
        if isinstance(value, dict) and isinstance(typ, type) and issubclass(typ, BaseModel):
            out[key] = _read_fields(typ, value)
            continue
        if get_origin(typ) is Annotated:  # Optional[Switch]: the Switch under the Optional
            typ = get_args(typ)[0]
        reader = READ_DISPATCH.get(typ) if isinstance(value, str) else None
        out[key] = reader(value) if reader is not None else value
    # Extras under ``ConfigDict(extra="allow")`` pass through untouched.
    for k, v in data.items():
        if k not in out:
            out[k] = v
    return out


class OpenFOAMStrategy:
    """Format marker for OpenFOAM dictionary files.

    Reads and writes go through :class:`neofoam.io.DictFile`; this class survives
    as the format tag stored in ``IOMetadata`` (carrying the optional
    ``subdict_path``) and hosts :meth:`_write`, the ``dict`` → pybFoam-dictionary
    walker that ``DictFile`` reuses.
    """

    def __init__(self, subdict_path: Optional[str] = None):
        self.subdict_path = subdict_path

    def _write(self, foam_dict: Any, data: dict[str, Any]) -> None:
        """Push a Pydantic-dumped ``dict`` into a pybFoam dictionary.

        Dispatch is on the runtime type of each value: ``dict`` becomes a
        sub-dict (recurse); scalars route through :data:`WRITE_DISPATCH`,
        which encodes ``bool`` as OpenFOAM's Switch (``yes``/``no``) and
        forwards the rest to ``set`` for pybFoam to stringify. Values whose
        type isn't in the table raise ``TypeError`` — explicit beats silent
        coercion. ``None`` values are dropped (unset Optional fields).

        ``model_dump`` iterates declared fields in declaration order and
        appends ``extra="allow"`` extras at the end, so on-disk ordering
        matches the Python model.
        """
        for name, value in data.items():
            if value is None:
                continue
            key = foam_key(name)
            if isinstance(value, dict):
                sub = foam_dict.subDictOrAdd(key)
                sub.clear()
                self._write(sub, value)
                continue
            writer = WRITE_DISPATCH.get(type(value))
            if writer is None:
                raise TypeError(
                    f"Unsupported value type for OpenFOAM dictionary write "
                    f"at key '{key}': {type(value).__name__}"
                )
            writer(foam_dict, key, value)
