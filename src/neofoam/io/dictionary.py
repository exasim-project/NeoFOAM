# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Dictionary``: one read-only Python view of pybFoam, NeoN and plain dictionaries."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import (
    Any,
    Callable,
    Generic,
    Literal,
    Optional,
    Protocol,
    TypeVar,
    Union,
    get_origin,
    overload,
)

__all__ = ["Dictionary", "Key"]

T = TypeVar("T")

#: An entry address: a bare key or a tuple of keys (a nested path).
Key = Union[str, tuple[str, ...]]

Backend = Literal["python", "pybfoam", "neon"]

_MISSING: Any = object()

# Foam::Switch's names (Switch.C), plus the 0/1 labels it also accepts.
_SWITCH = {
    "true": True, "false": False, "on": True, "off": False, "yes": True, "no": False,
    "y": True, "n": False, "t": True, "f": False, "none": False, "1": True, "0": False,
}  # fmt: skip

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
    """What ``Dictionary`` needs from a native dictionary."""

    def keys(self) -> list[str]: ...  # as stored: regex keys quoted
    def find(self, key: str) -> Optional[str]: ...
    def is_dict(self, key: str) -> bool: ...
    def sub(self, key: str) -> Any: ...
    def value(self, key: str) -> Any: ...
    def text(self, key: str) -> str: ...
    def typed(self, key: str, typ: Any) -> Any: ...  # a native typed read, or _MISSING


def _read_scalar(raw: str) -> float:
    """Parse a plain (``1e-05``) or dimensioned (``[ 0 2 -1 0 0 0 0 ] 1e-05``) entry."""
    return float(raw.rsplit("]", 1)[-1].split()[-1])


def _is_pattern(stored: str) -> bool:
    """A quoted key is an OpenFOAM regex key (``"(U|k|epsilon)"``)."""
    return len(stored) > 1 and stored[0] == stored[-1] == '"'


def _pyfoam_key(stored: str) -> Any:
    """The pybFoam key for a stored key: a quoted one is the regex entry it spells."""
    import pybFoam as pyf  # noqa: PLC0415

    return pyf.Pattern(stored[1:-1]) if _is_pattern(stored) else stored


def _match(stored_keys: list[str], key: str) -> Optional[str]:
    """``Foam::dictionary``'s lookup: the literal key, else the last matching regex key."""
    if key in stored_keys:
        return key
    if f'"{key}"' in stored_keys:
        return f'"{key}"'
    for stored in reversed(stored_keys):
        if _is_pattern(stored) and re.fullmatch(stored[1:-1], key):
            return stored
    return None


def _render(value: Any) -> str:
    """A typed leaf as OpenFOAM text."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return " ".join(_render(v) for v in value)
    if hasattr(value, "x") and hasattr(value, "z"):
        return f"({value.x} {value.y} {value.z})"
    return str(value)


def _tokens(text: str) -> list[str]:
    """The words of an entry, a ``( a b c )`` list unwrapped."""
    stripped = text.strip()
    if stripped.startswith("(") and stripped.endswith(")"):
        stripped = stripped[1:-1]
    return stripped.split()


def _parse_bool(text: str) -> bool:
    return _SWITCH[text.strip().lower()]


def _parse_vec3(text: str) -> Any:
    import neon as nn  # noqa: PLC0415  # NeoN is only needed for its Vec3

    x, y, z = (float(w) for w in _tokens(text))
    return nn.Vec3(x, y, z)


def _token_list(words: list[str]) -> Any:
    import neon as nn  # noqa: PLC0415

    return nn.TokenList(words)


_PARSERS: dict[str, Callable[[str], Any]] = {
    "int": int,
    "float": _read_scalar,
    "bool": _parse_bool,
    "list": _tokens,
    "Vec3": _parse_vec3,
    "TokenList": lambda text: _token_list(_tokens(text)),
}


def _is_exact(value: Any, typ: type) -> bool:
    """``isinstance`` without ``bool`` passing for ``int``/``float``."""
    if isinstance(value, bool):
        return typ is bool
    if typ is float:
        return type(value) in (int, float)
    return typ is int and type(value) is int


def _type_name(typ: Any) -> str:
    return str(getattr(get_origin(typ) or typ, "__name__", typ))


def _convert(value: Any, typ: type[T], key: Key) -> T:
    """A leaf value as ``typ``: kept when it already is one, else parsed from its text."""
    origin = get_origin(typ) or typ
    if isinstance(origin, type) and _is_exact(value, origin):
        return float(value) if origin is float else value  # type: ignore[return-value]
    name = _type_name(typ)
    if name not in _PARSERS:
        raise TypeError(f"Dictionary.get does not support type {name}")
    try:
        return _PARSERS[name](_render(value))  # type: ignore[no-any-return]
    except (ValueError, KeyError, IndexError) as err:
        raise TypeError(f"Entry {key!r} = {_render(value)!r} is not a {name}") from err


class _PyFoamBackend:
    """A ``pybFoam.dictionary``: it does OpenFOAM's regex lookup itself.

    A quoted key (``'"(U|k)"'``) addresses the regex entry itself, as ``keys``
    spells it here; pybFoam reaches that entry only through a ``Pattern``.
    """

    def __init__(self, native: Any) -> None:
        self.native = native

    def keys(self) -> list[str]:
        return [k if isinstance(k, str) else f'"{k}"' for k in self.native.keys()]

    def find(self, key: str) -> Optional[str]:
        stored = self.keys()
        if key not in stored and f'"{key}"' in stored:
            return f'"{key}"'
        return key if self.native.found(_pyfoam_key(key)) else None

    def is_dict(self, key: str) -> bool:
        return bool(self.native.isDict(_pyfoam_key(key)))

    def sub(self, key: str) -> Any:
        return self.native.subDict(_pyfoam_key(key))

    def value(self, key: str) -> Any:
        native_key = _pyfoam_key(key)
        kind = self.native.entryType(native_key)
        if kind in _PYFOAM_KINDS:
            return self.native.get[_PYFOAM_KINDS[kind]](native_key)
        if kind == "string":
            return self.text(key)  # stays a str, even "1.0"
        # "list": several tokens (Gauss linear, (0 0 1), a dimensioned value) as words.
        return _tokens(self.text(key))

    def text(self, key: str) -> str:
        return str(self.native.get[str](_pyfoam_key(key)))  # a quoted string comes back unquoted

    def typed(self, key: str, typ: Any) -> Any:
        # Typed reads convert value() in Python: get[float] cannot read a dimensioned scalar.
        return _MISSING


class _NeonBackend:
    """A ``neon.Dictionary``: values are typed, and ``entryType`` says which type."""

    def __init__(self, native: Any) -> None:
        self.native = native

    def keys(self) -> list[str]:
        return list(self.native.keys())

    def find(self, key: str) -> Optional[str]:
        return _match(self.keys(), key)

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

    def text(self, key: str) -> str:
        return _render(self.value(key))

    def typed(self, key: str, typ: Any) -> Any:
        """``get[typ]`` of the binding; ``_MISSING`` where it cannot read the entry as one,
        e.g. a ``TokenList`` as ``str`` or ``Vec3``, which ``Dictionary`` converts itself."""
        try:
            return self.native.get[typ](key)
        except TypeError:
            return _MISSING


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
    """A plain Python mapping, e.g. from JSON/YAML or :meth:`Dictionary.from_python`."""

    def __init__(self, native: Mapping[str, Any]) -> None:
        self.native = native

    def keys(self) -> list[str]:
        return list(self.native)

    def find(self, key: str) -> Optional[str]:
        return _match(self.keys(), key)

    def is_dict(self, key: str) -> bool:
        return isinstance(self.native[key], Mapping)

    def sub(self, key: str) -> Any:
        return self.native[key]

    def value(self, key: str) -> Any:
        return self.native[key]

    def text(self, key: str) -> str:
        return _render(self.native[key])

    def typed(self, key: str, typ: Any) -> Any:
        return _MISSING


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

    Use it where code reads a dictionary that no typed config covers, and under
    ``BaseConfig.from_dict``. Sub-dicts come back as ``Dictionary``, leaves as typed
    values; a tuple key is a nested path, and keys match like ``Foam::dictionary``
    (the literal key, else a regex key such as ``"(U|k|epsilon)"``). It never writes;
    ``d.native`` is the wrapped object for bindings that need it, and it stays live.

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
        # Regex keys unquoted, as pybFoam's toc() spells them; to_python keeps the quotes.
        return (k[1:-1] if _is_pattern(k) else k for k in self._backend.keys())

    def __len__(self) -> int:
        return len(self._backend.keys())

    def __repr__(self) -> str:
        return f"Dictionary({self._native!r})"

    def to_python(self) -> dict[str, Any]:
        """A nested plain ``dict`` with typed leaves (int, float, str, list, ...).

        Regex keys stay quoted (``'"(U|k|epsilon)"'``), so :meth:`from_python` keeps them
        regex keys.
        """
        out: dict[str, Any] = {}
        for stored in self._backend.keys():
            value = self[stored]
            out[stored] = value.to_python() if isinstance(value, Dictionary) else value
        return out

    @classmethod
    def from_python(cls, data: Mapping[str, Any], backend: Backend = "python") -> Dictionary:
        """A ``Dictionary`` over a new dictionary of the given backend, filled from ``data``."""
        if backend == "neon":
            return cls(_to_neon(data))
        if backend == "pybfoam":
            return cls(_to_pybfoam(data))
        return cls(data)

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
        native = parent._backend.typed(stored, typ)
        if native is not _MISSING:
            return native  # type: ignore[no-any-return]
        if typ is str:
            return parent._backend.text(stored)  # type: ignore[return-value]
        return _convert(parent._backend.value(stored), typ, key)


def _to_neon(data: Mapping[str, Any]) -> Any:
    """A ``neon.Dictionary`` holding ``data``'s entries with their Python types."""
    import neon as nn  # noqa: PLC0415

    out = nn.Dictionary()
    for key, value in data.items():
        if isinstance(value, Mapping):
            out.insert_dict(key, _to_neon(value))
        elif isinstance(value, bool):
            out.insert_bool(key, value)
        elif isinstance(value, int):
            out.insert_int(key, value)
        elif isinstance(value, float):
            out.insert_double(key, value)
        elif isinstance(value, str):
            out.insert_string(key, value)
        elif isinstance(value, (list, tuple)):
            out.insert_token_list(key, _neon_token_list(value))
        elif isinstance(value, nn.Vec3):
            out.insert_vec3(key, value)
        else:
            raise TypeError(f"Cannot store {key!r} = {value!r} in a NeoN Dictionary")
    return out


def _neon_token_list(values: Any) -> Any:
    import neon as nn  # noqa: PLC0415

    tokens = nn.TokenList()
    inserts = {bool: tokens.insert_bool, int: tokens.insert_int, float: tokens.insert_double}
    for value in values:
        inserts.get(type(value), tokens.insert_string)(value)
    return tokens


def _to_pybfoam(data: Mapping[str, Any]) -> Any:
    """A ``pybFoam.dictionary`` holding ``data``; leaves are written as OpenFOAM text."""
    import pybFoam as pyf  # noqa: PLC0415

    out = pyf.dictionary()
    for stored, value in data.items():
        key = _pyfoam_key(stored)
        if isinstance(value, Mapping):
            out.set(key, _to_pybfoam(value))
        elif isinstance(value, (list, tuple)):
            out.set(key, pyf.wordList([_render(v) for v in value]))
        elif isinstance(value, (bool, int, float)):
            out.set(key, value)
        else:
            out.set(key, pyf.Word(_render(value)))
    return out
