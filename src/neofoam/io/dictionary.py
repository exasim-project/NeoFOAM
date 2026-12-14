# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Dictionary``: one read-only Python view of pybFoam, NeoN and plain dictionaries."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import (
    Any,
    Generic,
    Optional,
    Protocol,
    TypeVar,
    Union,
    get_origin,
    overload,
)

from neofoam.io.switch import _SWITCH

__all__ = ["Dictionary", "Key"]

T = TypeVar("T")

#: An entry address: a bare key or a tuple of keys (a nested path).
Key = Union[str, tuple[str, ...]]

_MISSING: Any = object()

# The getter for each type name that NeoN's ``entryType`` reports.
_NEON_GETTERS = {
    "string": "get_string", "int": "get_int", "double": "get_double", "bool": "get_bool",
    "TokenList": "get_token_list", "Vec3": "get_vec3",
}  # fmt: skip
_NEON_TOKEN_GETTERS = {
    "string": "get_string", "int": "get_int", "double": "get_double", "bool": "get_bool",
}  # fmt: skip

# The Python type of each single-token kind that pybFoam's ``entryType`` reports.
_PYFOAM_KINDS: dict[str, type] = {"label": int, "scalar": float, "bool": bool, "word": str}


class _Backend(Protocol):
    """What ``Dictionary`` dispatches to. Each backend meets the contract or raises."""

    name: str

    def keys(self) -> list[str]: ...  # as stored: regex keys quoted
    def find(self, key: str) -> Optional[str]: ...  # Foam::dictionary lookup
    def is_dict(self, key: str) -> bool: ...
    def sub(self, key: str) -> Any: ...
    def value(self, key: str) -> Any: ...  # a leaf as a plain Python value
    def get(self, key: str, typ: Any) -> Any: ...  # a typed leaf; TypeError if it is no typ


def _is_pattern(stored: str) -> bool:
    """A quoted key is an OpenFOAM regex key (``"(U|k|epsilon)"``)."""
    return len(stored) > 1 and stored[0] == stored[-1] == '"'


def _pyfoam_key(stored: str) -> Any:
    """The pybFoam key for a stored key: a quoted one is the regex entry it spells."""
    import pybFoam as pyf  # noqa: PLC0415

    return pyf.Pattern(stored[1:-1]) if _is_pattern(stored) else stored


def _type_name(typ: Any) -> str:
    return str(getattr(get_origin(typ) or typ, "__name__", typ))


def _refused(backend: str, key: str, typ: Any, err: Exception) -> TypeError:
    return TypeError(f"{backend} backend cannot read {key!r} as {_type_name(typ)}: {err}")


class _PyFoamBackend:
    """A ``pybFoam.dictionary``: lookup (literal, then regex) and typed reads are its own."""

    name = "pybFoam"

    def __init__(self, native: Any) -> None:
        self.native = native

    def keys(self) -> list[str]:
        return [k if isinstance(k, str) else f'"{k}"' for k in self.native.keys()]

    def find(self, key: str) -> Optional[str]:
        # A regex key as iteration spells it (unquoted) addresses that entry itself.
        stored = self.keys()
        if key not in stored and f'"{key}"' in stored:
            return f'"{key}"'
        return key if self.native.found(_pyfoam_key(key)) else None

    def is_dict(self, key: str) -> bool:
        return bool(self.native.isDict(_pyfoam_key(key)))

    def sub(self, key: str) -> Any:
        return self.native.subDict(_pyfoam_key(key))

    def value(self, key: str) -> Any:
        kind = self.native.entryType(_pyfoam_key(key))
        # pybFoam reads a multi-token entry (Gauss linear, (0 0 1)) only as its text.
        return self.get(key, _PYFOAM_KINDS.get(kind, str))

    def get(self, key: str, typ: Any) -> Any:
        try:
            return self.native.get[typ](_pyfoam_key(key))
        except (TypeError, RuntimeError) as err:
            raise _refused(self.name, key, typ, err) from err


class _NeonBackend:
    """A ``neon.Dictionary``: typed reads are its own; lookup is literal (no regex keys)."""

    name = "NeoN"

    def __init__(self, native: Any) -> None:
        self.native = native

    def keys(self) -> list[str]:
        return list(self.native.keys())

    def find(self, key: str) -> Optional[str]:
        for stored in (key, f'"{key}"'):  # a regex key is stored quoted
            if self.native.contains(stored):
                return stored
        return None

    def is_dict(self, key: str) -> bool:
        return bool(self.native.isDict(key))

    def sub(self, key: str) -> Any:
        return self.native.subDict(key)

    def value(self, key: str) -> Any:
        kind = self.native.entryType(key)
        if kind not in _NEON_GETTERS:
            raise TypeError(f"Entry {key!r} holds a {kind}, which the NeoN bindings cannot read")
        value = getattr(self.native, _NEON_GETTERS[kind])(key)
        return _neon_tokens(value) if kind == "TokenList" else value

    def get(self, key: str, typ: Any) -> Any:
        try:
            return self.native.get[typ](key)
        except TypeError as err:
            raise _refused(self.name, key, typ, err) from err


def _neon_tokens(tokens: Any) -> list[Any]:
    """A ``neon.TokenList`` as a list of typed tokens."""
    out: list[Any] = []
    for i in range(tokens.size()):
        kind = tokens.type_name(i)
        if kind not in _NEON_TOKEN_GETTERS:
            raise TypeError(f"Token {i} holds a {kind}, which the NeoN bindings cannot read")
        out.append(getattr(tokens, _NEON_TOKEN_GETTERS[kind])(i))
    return out


class _MappingBackend:
    """A plain Python mapping (JSON/YAML).

    NeoFOAM owns this backend, so it implements the contract itself: OpenFOAM's
    lookup and ``Foam::Switch`` words.
    """

    name = "python"

    def __init__(self, native: Mapping[str, Any]) -> None:
        self.native = native

    def keys(self) -> list[str]:
        return list(self.native)

    def find(self, key: str) -> Optional[str]:
        stored = self.keys()
        if key in stored:
            return key
        if f'"{key}"' in stored:
            return f'"{key}"'
        for s in reversed(stored):  # Foam::dictionary: the last matching regex key
            if _is_pattern(s) and re.fullmatch(s[1:-1], key):
                return s
        return None

    def is_dict(self, key: str) -> bool:
        return isinstance(self.native[key], Mapping)

    def sub(self, key: str) -> Any:
        return self.native[key]

    def value(self, key: str) -> Any:
        return self.native[key]

    def get(self, key: str, typ: Any) -> Any:
        value = self.native[key]
        origin = get_origin(typ) or typ
        if typ is bool and isinstance(value, str) and value.strip().lower() in _SWITCH:
            return _SWITCH[value.strip().lower()]
        if typ is float and type(value) is int:
            return float(value)
        if isinstance(value, bool) != (typ is bool) or not isinstance(value, origin):
            raise TypeError(f"python backend: {key!r} = {value!r} is not a {_type_name(typ)}")
        return value


def _backend_for(native: Any) -> _Backend:
    if isinstance(native, Mapping):
        return _MappingBackend(native)
    if type(native).__module__.split(".")[0] == "neon":
        return _NeonBackend(native)
    return _PyFoamBackend(native)


class _TypedGet(Generic[T]):
    """``d.get[T]``: called with a key, and optionally the default for a missing key."""

    def __init__(self, owner: Dictionary, typ: type[T]) -> None:
        self._owner = owner
        self._typ = typ

    @overload
    def __call__(self, key: Key) -> T: ...
    @overload
    def __call__(self, key: Key, default: T) -> T: ...
    def __call__(self, key: Key, default: Any = _MISSING) -> Any:
        if default is not _MISSING and key not in self._owner:
            return default
        return self._owner._read(key, self._typ)


class _GetProxy:
    """``d.get``: ``d.get[int]("n")``, ``d.get[int]("n", 1)`` or ``d.get("n", 1)``."""

    def __init__(self, owner: Dictionary) -> None:
        self._owner = owner

    def __getitem__(self, typ: type[T]) -> _TypedGet[T]:
        return _TypedGet(self._owner, typ)

    @overload
    def __call__(self, key: Key) -> Any: ...
    @overload
    def __call__(self, key: Key, default: T) -> T: ...
    def __call__(self, key: Key, default: Any = None) -> Any:
        if key not in self._owner:
            return default
        if default is None:
            return self._owner[key]
        return self._owner._read(key, type(default))


class Dictionary(Mapping[str, Any]):
    """A read-only ``Mapping`` over a pybFoam, NeoN or plain Python dictionary.

    Use it under ``BaseConfig.from_dict`` and where code reads a dictionary that no
    typed config covers yet; parsing words (``Switch``, dimensioned scalars, schemes)
    is the configs' job. Sub-dicts come back as ``Dictionary``, leaves as the
    backend's typed values; a tuple key is a nested path.

    Contract: ``Dictionary`` is read-only and only dispatches. Lookup and typed reads
    are the backend's own: pybFoam does ``Foam::dictionary``'s (the literal key, else
    the last written regex key such as ``"(U|k|epsilon)"``); NeoN, filled in memory
    from configs, holds literal keys only; a Python mapping implements OpenFOAM's
    lookup itself. A typed read the backend cannot do raises ``TypeError`` naming
    the backend. ``d.native`` is the wrapped object, and it stays live.

    Example::

        d = Dictionary(pyf.dictionary.read("system/fvSolution"))
        tol = d["solvers", "p", "tolerance"]
        n = d.get[int](("PIMPLE", "nCorrectors"), 1)  # missing -> 1, "abc" -> TypeError
    """

    def __init__(self, native: Any) -> None:
        self._native = native
        self._backend = _backend_for(native)

    @property
    def native(self) -> Any:
        """The wrapped ``pybFoam.dictionary`` / ``neon.Dictionary`` / mapping."""
        return self._native

    @property
    def get(self) -> _GetProxy:
        """Typed reads: ``d.get[int]("n")``, ``d.get[int]("n", 1)``, ``d.get("n", 1)``."""
        return _GetProxy(self)

    def __getitem__(self, key: Key) -> Any:
        parent, stored = self._locate(key)
        if parent._backend.is_dict(stored):
            return Dictionary(parent._backend.sub(stored))
        return parent._backend.value(stored)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, (str, tuple)):
            return False
        try:
            self._locate(key)
        except KeyError:
            return False
        return True

    def __iter__(self) -> Iterator[str]:
        # Regex keys unquoted, as pybFoam's toc() spells them.
        return (k[1:-1] if _is_pattern(k) else k for k in self._backend.keys())

    def __len__(self) -> int:
        return len(self._backend.keys())

    def __repr__(self) -> str:
        return f"Dictionary({self._native!r})"

    def _locate(self, key: Key) -> tuple[Dictionary, str]:
        """The dict holding the last part of ``key`` and that part's stored key."""
        parts = (key,) if isinstance(key, str) else key
        node = self
        for part in parts[:-1]:
            stored = node._backend.find(part)
            if stored is None or not node._backend.is_dict(stored):
                raise KeyError(key)
            node = Dictionary(node._backend.sub(stored))
        stored = node._backend.find(parts[-1])
        if stored is None:
            raise KeyError(key)
        return node, stored

    def _read(self, key: Key, typ: type[T]) -> T:
        """The entry at ``key`` as ``typ``; ``TypeError`` when it does not read as one."""
        parent, stored = self._locate(key)
        if parent._backend.is_dict(stored):
            if typ is not Dictionary:
                raise TypeError(f"Entry {key!r} is a sub-dictionary, not {_type_name(typ)}")
            return Dictionary(parent._backend.sub(stored))  # type: ignore[return-value]
        return parent._backend.get(stored, typ)  # type: ignore[no-any-return]
