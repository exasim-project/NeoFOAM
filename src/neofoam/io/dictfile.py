# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``DictFile`` -- a format-agnostic handle mirroring the OpenFOAM dictionary API.

The format (and thus backend) is inferred from the file name: ``.json`` / ``.yaml``
/ ``.yml`` are worked on as a nested Python mapping, everything else (including
suffix-less ``controlDict`` / ``fvSolution``) as a live ``pybFoam.dictionary``.
Both backends present the identical interface -- ``get[T]``, ``set``, ``remove``,
``subDict``, ``found``, ``write`` -- so calling code is oblivious to the on-disk
format. Entries are addressed by a bare string (top level) or a tuple of keys
(nested); ``subDict`` returns a live view whose edits are persisted by the
parent's ``write``.

The pydantic bridge is deliberately *not* folded into ``get`` (that stays a typed
leaf accessor): :meth:`DictFile.fill` reads a validated config out of the file and
:meth:`DictFile.save` writes one to a fresh file. Both honour the config's declared
``subdict`` and reuse the OpenFOAM strategy's coercion so ``bool`` <-> ``yes``/``no``
and field-value encodings round-trip.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol, TypeVar, Union, cast

import pybFoam as pyf
import yaml
from pydantic import BaseModel

from neofoam.io.dictionary import Dictionary
from neofoam.io.strategies.openfoam_strategy import (
    WRITE_DISPATCH,
    OpenFOAMStrategy,
    _alias,
    _field_aliases,
    _read_fields,
    _section_model,
    _to_python,
    foam_header,
    foam_key,
)

if TYPE_CHECKING:
    # Annotation-only: importing BaseConfig at runtime would close a base <-> dictfile
    # cycle (base.load/save import DictFile). The isinstance dispatch below uses
    # pydantic's BaseModel instead, and the TypeVar bound is a forward reference.
    from neofoam.io.base import BaseConfig

T = TypeVar("T")
TModel = TypeVar("TModel", bound="BaseConfig")

#: An entry address: a bare key (top level) or a tuple of keys (nested).
Key = Union[str, tuple[str, ...]]

#: Digits a number is written with by default: double precision, and ``0.1`` stays ``0.1``.
DEFAULT_PRECISION = 16

# Reused purely for its recursive ``_write`` (dict -> pybFoam dictionary) walker.
_OF_STRATEGY = OpenFOAMStrategy()


def _fmt(path: Path) -> str:
    """The backend format implied by *path*'s suffix (OpenFOAM is the default)."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in (".yaml", ".yml"):
        return "yaml"
    return "openfoam"


def _load_map(path: Path, fmt: str) -> dict[str, Any]:
    raw = json.loads(path.read_text()) if fmt == "json" else yaml.safe_load(path.read_text())
    data: dict[str, Any] = raw or {}
    return data


def _dump_map(path: Path, data: Mapping[str, Any], fmt: str) -> None:
    if fmt == "json":
        path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        path.write_text(yaml.safe_dump(dict(data), default_flow_style=False, sort_keys=False))


def _dump_model(instance: BaseModel, fmt: str, *, exclude_unset: bool = False) -> dict[str, Any]:
    """Dump a config to a plain dict, OpenFOAM-encoding field values when needed."""
    if fmt == "openfoam":
        return instance.model_dump(
            mode="python",
            exclude_none=False,
            exclude_unset=exclude_unset,
            by_alias=True,
            context={"format": "openfoam"},
        )
    return instance.model_dump(
        mode="python", exclude_none=False, exclude_unset=exclude_unset, by_alias=True
    )


def _as_tuple(key: Key) -> tuple[str, ...]:
    return (key,) if isinstance(key, str) else tuple(key)


def _plainify(value: Any) -> Any:
    """Deep-copy nested mappings into plain ``dict`` (for the JSON/YAML backend)."""
    if isinstance(value, Mapping):
        return {k: _plainify(v) for k, v in value.items()}
    return value


# --------------------------------------------------------------------------- #
# Backends: one live node within a file, plus the root/path needed to persist. #
# --------------------------------------------------------------------------- #


class _Backend(Protocol):
    root: Any
    node: Any
    path: Path

    def found(self, key: str) -> bool: ...
    def has_dict(self, key: str) -> bool: ...
    def get(self, key: str, typ: type) -> Any: ...
    def set(self, key: str, value: object) -> None: ...
    def overwrite(self, mapping: Mapping[str, Any]) -> None: ...
    def remove(self, key: str) -> None: ...
    def sub_dict(self, key: str, *, create: bool = False) -> "_Backend": ...
    def read_fields(self, model_cls: type[BaseConfig]) -> dict[str, Any]: ...
    def write(self, path: Path, precision: int) -> None: ...


def _set_foam_precision(precision: int) -> None:
    """Set the digits OpenFOAM writes numbers with in this process: 6 until this is called.

    Only a ``Foam::Time`` sets them, from its ``controlDict``, so one is built and dropped.
    The value stays until the next ``Foam::Time`` with a ``writePrecision``.
    """
    with tempfile.TemporaryDirectory() as root:
        control = Path(root, "case", "system", "controlDict")
        control.parent.mkdir(parents=True)
        control.write_text(
            "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
            "startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1;\n"
            f"writeControl timeStep; writeInterval 1; writePrecision {precision};\n"
        )
        pyf.Time(root, "case")


def _write_foam(root: Any, path: Path, precision: int = DEFAULT_PRECISION) -> None:
    """Write a pybFoam dictionary, its numbers with ``precision`` significant digits."""
    _set_foam_precision(precision)
    root.write(str(path))


class _OFBackend(_Backend):
    """Live ``pybFoam.dictionary`` node -- surgical edits, verbatim untouched."""

    def __init__(self, root: Any, node: Any, path: Path) -> None:
        self.root = root
        self.node = node
        self.path = path

    def _stored(self, key: str) -> Union[str, pyf.Pattern]:
        """A quoted key addresses the regex entry it spells, a bare one the literal entry."""
        return foam_key(key)

    def found(self, key: str) -> bool:
        return bool(self.node.found(self._stored(key)))

    def has_dict(self, key: str) -> bool:
        stored = self._stored(key)
        return bool(self.node.found(stored) and self.node.isDict(stored))

    def get(self, key: str, typ: type) -> Any:
        stored = self._stored(key)
        if not self.node.found(stored):
            raise KeyError(key)
        return self.node.get[typ](stored)

    def set(self, key: str, value: object) -> None:
        if isinstance(value, Mapping):
            self.sub_dict(key, create=True).overwrite(value)
            return
        writer = WRITE_DISPATCH.get(type(value))
        if writer is None:
            raise TypeError(
                f"Unsupported value type for key '{key}': {type(value).__name__} "
                f"(supported: str, int, float, bool, or a nested mapping)"
            )
        writer(self.node, self._stored(key), value)

    def overwrite(self, mapping: Mapping[str, Any]) -> None:
        self.node.clear()
        _OF_STRATEGY._write(self.node, dict(mapping))

    def remove(self, key: str) -> None:
        self.node.remove(self._stored(key))  # pybFoam >= 0.5.1; returns False when absent

    def sub_dict(self, key: str, *, create: bool = False) -> "_Backend":
        if create:
            return _OFBackend(self.root, self.node.subDictOrAdd(self._stored(key)), self.path)
        if self.found(key) and not self.has_dict(key):
            raise TypeError(f"Entry '{key}' is not a sub-dictionary")
        if not self.has_dict(key):
            raise KeyError(f"Subdict '{key}' not found")
        return _OFBackend(self.root, self.node.subDict(self._stored(key)), self.path)

    def read_fields(self, model_cls: type[BaseConfig]) -> dict[str, Any]:
        return _read_fields(model_cls, _to_python(Dictionary(self.node), model_cls))

    def write(self, path: Path, precision: int) -> None:
        _write_foam(self.root, path, precision)


class _MapBackend(_Backend):
    """Nested Python mapping node -- JSON/YAML, dumped whole on write."""

    def __init__(self, root: Any, node: Any, path: Path, fmt: str) -> None:
        self.root = root
        self.node = node
        self.path = path
        self.fmt = fmt

    def found(self, key: str) -> bool:
        return isinstance(self.node, dict) and key in self.node

    def has_dict(self, key: str) -> bool:
        return isinstance(self.node, dict) and isinstance(self.node.get(key), dict)

    def get(self, key: str, typ: type) -> Any:
        if key not in self.node:
            raise KeyError(key)
        return typ(self.node[key])

    def set(self, key: str, value: object) -> None:
        self.node[key] = _plainify(value)

    def overwrite(self, mapping: Mapping[str, Any]) -> None:
        self.node.clear()
        self.node.update(_plainify(mapping))

    def remove(self, key: str) -> None:
        self.node.pop(key, None)

    def sub_dict(self, key: str, *, create: bool = False) -> "_Backend":
        if create and not isinstance(self.node.get(key), dict):
            self.node[key] = {}
        if self.found(key) and not self.has_dict(key):
            raise TypeError(f"Entry '{key}' is not a sub-dictionary")
        if not self.has_dict(key):
            raise KeyError(f"Subdict '{key}' not found")
        return _MapBackend(self.root, self.node[key], self.path, self.fmt)

    def read_fields(self, model_cls: type[BaseConfig]) -> dict[str, Any]:
        return dict(self.node)  # native formats are already typed

    def write(self, path: Path, precision: int) -> None:
        _dump_map(path, self.root, self.fmt)  # JSON/YAML always hold every digit


def _open(path: Path) -> _Backend:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    fmt = _fmt(path)
    if fmt == "openfoam":
        root = pyf.dictionary.read(str(path))
        return _OFBackend(root, root, path)
    data = _load_map(path, fmt)  # root and node are the *same* object at the top
    return _MapBackend(data, data, path, fmt)


#: The value of an entry a save removes: the file holds it, the saved config does not.
_REMOVED = object()

#: What a save changes in a file: entry address -> new value (or ``_REMOVED``).
_Edits = dict[tuple[str, ...], Any]


def _nested(data: dict[str, Any], key: tuple[str, ...]) -> dict[str, Any]:
    """``data`` placed under the sub-dict path ``key``."""
    for part in reversed(key):
        data = {part: data}
    return data


def _literal_dict(node: Any, key: str) -> bool:
    """Whether ``node`` spells the sub-dict ``key`` itself, rather than a pattern matching it."""
    literal_keys = [k for k in node.keys() if isinstance(k, str)]
    return key in literal_keys and bool(node.isDict(key))


def _edits(
    node: Any, read: dict[str, Any], saved: dict[str, Any], address: tuple[str, ...] = ()
) -> _Edits:
    """The entries ``saved`` changes against ``read``, the file's entries as read.

    A sub-dict the file spells literally is compared entry by entry, so only what
    changed is written and a regex entry beside it is kept; any other changed entry
    is written whole. An entry ``read`` holds and ``saved`` does not is removed.
    """
    edits: _Edits = {}
    for key, value in saved.items():
        old = read.get(key)
        if value is None or value == old:
            continue
        if isinstance(value, dict) and _literal_dict(node, key):
            below = old if isinstance(old, dict) else {}
            edits.update(_edits(node.subDict(key), below, value, (*address, key)))
        else:
            edits[(*address, key)] = value
    for key, old in read.items():
        if old is not None and saved.get(key) is None:
            edits[(*address, key)] = _REMOVED
    return edits


def _in_config(model_cls: type[BaseModel], address: tuple[str, ...]) -> tuple[str, ...]:
    """``address`` relative to the sub-dict ``model_cls`` is read from."""
    return address[len(DictFile._model_key(cast("type[BaseConfig]", model_cls))) :]


def _declares(model_cls: type[BaseModel], keys: tuple[str, ...]) -> bool:
    """Whether the schema of ``model_cls`` declares the entry at ``keys``, or one holding it."""
    section: Optional[type[BaseModel]] = model_cls
    for key in keys:
        if section is None:
            return True  # inside the value of a declared entry
        if key not in _field_aliases(section):
            return False
        section = _section_model(section, key)
    return True


def _field_name(model: BaseModel, key: str) -> str:
    """The attribute of ``model`` read from ``key``: a field whose alias is ``key``, or ``key``."""
    names = (name for name, info in type(model).model_fields.items() if _alias(name, info) == key)
    return next(names, key)


def _set_explicitly(instance: BaseModel, keys: tuple[str, ...]) -> bool:
    """Whether ``instance`` set the entry at ``keys``, or a value holding it, explicitly."""
    node: Any = instance
    for key in keys:
        if not isinstance(node, BaseModel):
            return True  # inside a value the config set as a whole
        name = _field_name(node, key)
        if name not in node.model_fields_set:
            return False
        node = getattr(node, name, None)
    return True


def _declared_removals(instance: BaseModel, edits: _Edits) -> _Edits:
    """``edits`` without the removals of entries ``instance`` does not own."""
    # A config built from a payload never knew the file's other entries, and one it left
    # at its default says nothing of the file's: a save only removes an entry its schema
    # declares and it set (to ``None``, or as a value no longer holding it).
    model_cls = type(instance)
    return {
        address: value
        for address, value in edits.items()
        if value is not _REMOVED
        or (
            _declares(model_cls, _in_config(model_cls, address))
            and _set_explicitly(instance, _in_config(model_cls, address))
        )
    }


def _kept(
    full: dict[str, Any], spelled: dict[str, Any], explicit: dict[str, Any]
) -> dict[str, Any]:
    """``full`` cut to the entries the file spells or the saved config set explicitly."""
    out: dict[str, Any] = {}
    for key, value in full.items():
        sides = [side[key] for side in (spelled, explicit) if key in side]
        if not sides:
            continue
        if isinstance(value, dict) and all(isinstance(side, dict) for side in sides):
            value = _kept(value, spelled.get(key, {}), explicit.get(key, {}))
        out[key] = value
    return out


def _spelled_and_saved(
    loaded: BaseModel, instance: BaseModel, dump: Callable[..., dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The entries the file spells, and the entries of ``instance`` to diff against them."""
    # A field the file lacks loads as its model default, which OpenFOAM's reader may
    # not share (``writeInterval``): only a value ``instance`` set is written there.
    spelled = dump(loaded, exclude_unset=True)
    return spelled, _kept(dump(instance), spelled, dump(instance, exclude_unset=True))


def _clear_for_write(parent: Any, key: str, value: Any) -> None:
    """Remove the entries an edit of ``key`` to ``value`` replaces but cannot overwrite in place."""
    # OpenFOAM's literal lookup finds a regex entry by its own text, so a config reads
    # "dotInterpolate(S,U_0)" as that name; pybFoam refuses to write a str key that
    # spells a regex entry, so the edit drops that entry for the literal key.
    # A scalar entry cannot be turned into a sub-dict in place.
    if any(isinstance(stored, pyf.Pattern) and str(stored) == key for stored in parent.keys()):
        parent.remove(pyf.Pattern(key))
    if isinstance(value, dict) and key in parent.keys() and not parent.isDict(key):
        parent.remove(key)


def _apply(root: Any, edits: _Edits) -> None:
    """Write ``edits`` into ``root`` by literal key; a regex entry goes only if spelled as one."""
    for address, value in edits.items():
        parent = root
        for part in address[:-1]:
            parent = parent.subDict(part)
        _clear_for_write(parent, address[-1], value)
        if value is _REMOVED:
            parent.remove(address[-1])
        else:
            _OF_STRATEGY._write(parent, {address[-1]: value})


def _header_first(path: Path, root: Any, edits: _Edits) -> _Edits:
    """``edits`` led by a ``FoamFile`` header: OpenFOAM rejects a file whose header is not first."""
    header = edits.get(("FoamFile",))
    if header is None and not root.isDict("FoamFile"):
        header = foam_header(path)
    if header is None:
        return edits
    rest = {address: value for address, value in edits.items() if address != ("FoamFile",)}
    return {("FoamFile",): header, **rest}


def _write_edits(path: Path, root: Any, edits: _Edits, *, header: bool = True) -> None:
    """Apply ``edits`` to the file's ``root`` and write it; an unchanged file is not rewritten."""
    # The header frames the file, it is no config entry: a config built rather than
    # loaded carries none, and that must not strip the file's.
    if edits.get(("FoamFile",)) is _REMOVED:
        edits = {address: value for address, value in edits.items() if address != ("FoamFile",)}
    if not edits:
        return
    _apply(root, _header_first(path, root, edits) if header else edits)
    _write_foam(root, path)


def _read_or_new(path: Path) -> Any:
    """The pybFoam dictionary of ``path``, or an empty one for a new file."""
    return pyf.dictionary.read(str(path)) if path.is_file() else pyf.dictionary()


def _loaded_as_saved(instance: BaseModel, path: Path) -> Optional[BaseModel]:
    """``path`` read back through the class of ``instance``: the baseline a save is diffed against.

    ``None`` when the file is missing or holds no valid config of that class (a new
    or partly filled slice); then every entry of the saved config is written.
    """
    if _fmt(path) != "openfoam" or not path.is_file():
        return None
    try:
        return cast(BaseModel, type(instance).load(case_dir=path))  # type: ignore[attr-defined]
    except (KeyError, ValueError):
        return None


def _write_payload(
    path: Path,
    data: dict[str, Any],
    key: tuple[str, ...],
    fmt: str,
    *,
    read: Optional[dict[str, Any]] = None,
    saved: Optional[BaseModel] = None,
) -> None:
    """Persist a pre-dumped model payload to *path* under *key*, creating as needed.

    The shared engine behind :meth:`DictFile.save` and ``BaseConfig.save``. An
    OpenFOAM file is edited entry by entry against ``read``, the payload as the
    file reads back: only changed entries are written by their literal key, an
    entry ``read`` holds and ``data`` lacks is removed when ``saved`` owns it,
    and regex entries are never touched; an unchanged file is left as it was.
    Without ``read`` (a new file, or one that does not hold the config yet) every
    entry is written, and a whole-file write gets a ``FoamFile`` header if the
    file has none. An OpenFOAM sub-dict write requires the file to already exist
    (its header cannot be synthesised). JSON/YAML sub-dict writes merge into the file, preserving
    sibling sections.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "openfoam":
        if key and not path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {path} "
                f"(required for subdict write {'.'.join(key)!r})"
            )
        root = _read_or_new(path)
        edits = _edits(root, _nested(read or {}, key), _nested(data, key))
        if saved is not None:
            edits = _declared_removals(saved, edits)
        _write_edits(path, root, edits, header=not key)
        return
    if key:
        existing = _load_map(path, fmt) if path.is_file() else {}
        cursor = existing
        for part in key[:-1]:
            child = cursor.get(part)
            if not isinstance(child, dict):
                child = {}
                cursor[part] = child
            cursor = child
        cursor[key[-1]] = dict(data)
        _dump_map(path, existing, fmt)
    else:
        _dump_map(path, data, fmt)


# --------------------------------------------------------------------------- #
# Facade                                                                       #
# --------------------------------------------------------------------------- #


class _GetProxy:
    """Backs ``d.get[T](key)`` -- subscript picks the type, the call the key."""

    def __init__(self, owner: "DictFile") -> None:
        self._owner = owner

    def __getitem__(self, typ: type[T]) -> Callable[[Key], T]:
        def getter(key: Key) -> T:
            return cast(T, self._owner._get(typ, key))

        return getter


class DictFile:
    """A dictionary file, edited through the OpenFOAM ``dictionary`` interface."""

    def __init__(self, path: Union[str, Path]) -> None:
        self._backend = _open(Path(path))

    @classmethod
    def _wrap(cls, backend: _Backend) -> "DictFile":
        obj = cls.__new__(cls)
        obj._backend = backend
        return obj

    @property
    def path(self) -> Path:
        return self._backend.path

    # -- read: get[T] / subDict / found --------------------------------------

    @property
    def get(self) -> _GetProxy:
        return _GetProxy(self)

    def _get(self, typ: type, key: Key) -> Any:
        keys = _as_tuple(key)
        node = self._backend
        for part in keys[:-1]:
            node = node.sub_dict(part)
        return node.get(keys[-1], typ)

    def found(self, key: Key) -> bool:
        keys = _as_tuple(key)
        node = self._backend
        for part in keys[:-1]:
            if not node.has_dict(part):
                return False
            node = node.sub_dict(part)
        return node.found(keys[-1])

    def subDict(self, key: Key) -> "DictFile":
        node = self._backend
        for part in _as_tuple(key):
            node = node.sub_dict(part)
        return DictFile._wrap(node)

    # -- write: set / remove / write -----------------------------------------

    def set(self, key: Key, value: Any) -> None:
        """Set the entry at *key* (a bare key or a tuple address) to *value*."""
        keys = _as_tuple(key)
        node = self._backend
        for part in keys[:-1]:
            node = node.sub_dict(part, create=True)
        node.set(keys[-1], value)

    def remove(self, key: Key) -> None:
        keys = _as_tuple(key)
        node = self._backend
        for part in keys[:-1]:
            if not node.has_dict(part):
                return  # a missing parent means the entry is already absent
            node = node.sub_dict(part)
        node.remove(keys[-1])

    def write(
        self, path: Optional[Union[str, Path]] = None, *, precision: int = DEFAULT_PRECISION
    ) -> None:
        """Write the file, to *path* when given.

        An OpenFOAM file's numbers get *precision* significant digits.
        """
        self._backend.write(Path(path) if path is not None else self._backend.path, precision)

    # -- pydantic bridge -----------------------------------------------------

    def fill(
        self,
        model_cls: type[TModel],
        *,
        validate: bool = True,
        subdict: Optional[tuple[str, ...]] = None,
    ) -> TModel:
        """Read a config out of the file (dict -> validated model).

        The sub-dict is ``subdict`` when given, else the model's declared ``subdict``
        (the model's *file* is ignored -- this ``DictFile`` owns the file). Each level
        is found as OpenFOAM finds it, so ``("solvers", "alpha.water")`` reaches a
        ``"alpha.water.*"`` block. With ``validate=False`` the data is coerced but not
        validated (``model_construct``), mirroring :meth:`BaseConfig.load`.
        """
        scope = self._scope(subdict if subdict is not None else self._model_key(model_cls))
        data = scope._backend.read_fields(model_cls)
        if validate:
            return model_cls.model_validate(data)
        return cast(TModel, model_cls.model_construct(**data))

    @classmethod
    def save(cls, instance: BaseConfig, path: Union[str, Path]) -> None:
        """Persist *instance* to *path*, creating the file/dirs as needed.

        The file format comes from the suffix and the sub-dict from the config's
        declared metadata. An existing OpenFOAM file is diffed against the entries
        it spells: only the entries *instance* changed are written, an entry the
        file lacks only when *instance* set it explicitly, and a file saved
        unchanged keeps its text. A new file is created from
        scratch -- with a ``FoamFile`` header for header-less OpenFOAM dict
        configs. This is the engine behind :meth:`BaseConfig.save`.
        """
        p = Path(path)
        fmt = _fmt(p)
        loaded = _loaded_as_saved(instance, p)
        read, data = None, _dump_model(instance, fmt)
        if loaded is not None:
            read, data = _spelled_and_saved(loaded, instance, partial(_dump_model, fmt=fmt))
        _write_payload(p, data, cls._model_key(type(instance)), fmt, read=read, saved=instance)

    @staticmethod
    def _model_key(model_cls: type[BaseConfig]) -> tuple[str, ...]:
        io = model_cls.io_config
        subdict = io.subdict if io is not None else None
        return tuple(subdict.split(".")) if subdict else ()

    def _scope(self, key: Key) -> "DictFile":
        keys = _as_tuple(key)
        return self.subDict(keys) if keys else self
