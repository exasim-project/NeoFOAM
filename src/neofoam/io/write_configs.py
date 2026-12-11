# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Write a batch of configs, combining co-owners of a file into one write.

Several ``BaseConfig`` classes can declare the same ``io_config.file``:
``TransportPropertiesConfig`` + ``BoussinesqConfig`` → ``constant/transportProperties``;
the PIMPLE + boussinesq ``fvSchemes`` slices → ``system/fvSchemes``. Every slice
of a file holds the file's other entries too, so writing each slice whole would
let one undo another's edit. :func:`write_configs` therefore groups instances by
their target file and, for an existing OpenFOAM file, diffs each slice against the
entries of the file that slice reads: only the entries a slice changed are written
(one the file lacks only if the slice set it explicitly),
an entry is removed only if the slice's schema declares it and the slice set it
explicitly (to ``None``, or as a value no longer holding it: a BC flipped from
``fixedValue`` to ``zeroGradient`` leaves no stale ``value``), so an entry the
slice never knew or left at its default stays, regex entries are never touched, and
an unchanged file is not rewritten. Two slices changing one entry to different
values raise. A slice the file does not hold yet (a new file, or a slice that
does not load from it) contributes its whole
``model_dump(by_alias=True, exclude_none=True)``, deep-merged last-wins with the
other such slices. A co-owner that declares a ``subdict`` contributes its payload
nested under that block. Writing to a new case, pass the case the configs were
loaded from as ``source``: a file the new case lacks starts as its copy, so the
entries no config holds (regex keys) carry over.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from neofoam.io.dictfile import (
    _declared_removals,
    _Edits,
    _edits,
    _loaded_as_saved,
    _read_or_new,
    _spelled_and_saved,
    _write_edits,
    _write_payload,
)
from neofoam.io.strategies.openfoam_strategy import OpenFOAMStrategy
from neofoam.io.strategies.yaml_strategy import YAMLStrategy

if TYPE_CHECKING:
    from neofoam.io.base import BaseConfig

__all__ = ["merged_config", "write_configs"]


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Recursive last-wins merge: keys in ``src`` overwrite ``dst`` in place."""
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], value)
        else:
            dst[key] = value
    return dst


def _overlay(base: Any, update: Any) -> Any:
    """``update`` laid over ``base``: mappings merge per key, equal-length lists per item."""
    # Lists merge item by item only when both have the same length, so ``blocks:
    # [{cells: …}]`` over a one-block dict keeps that block's vertices and grading; any
    # other value replaces what was there.
    if isinstance(base, Mapping) and isinstance(update, Mapping):
        merged = dict(base)
        for key, value in update.items():
            merged[key] = _overlay(base[key], value) if key in base else value
        return merged
    if isinstance(base, (list, tuple)) and isinstance(update, (list, tuple)):
        if len(base) == len(update) and all(isinstance(u, Mapping) for u in update):
            return [_overlay(b, u) for b, u in zip(base, update)]
    return update


def _spelled_as_aliases(annotation: Any, value: Any) -> Any:
    """``value`` with each key naming a model field by its Python name spelled as its alias."""
    # The overlay matches the payload's keys against the base's alias-keyed dump, so a
    # payload naming ``merge_patch_pairs`` must say ``mergePatchPairs`` or be ignored.
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _model_keys_as_aliases(annotation, value)
    args = get_args(annotation)
    if get_origin(annotation) in (list, tuple) and isinstance(value, (list, tuple)) and args:
        return [_spelled_as_aliases(args[0], item) for item in value]
    if get_origin(annotation) is dict and isinstance(value, Mapping) and len(args) == 2:
        return {key: _spelled_as_aliases(args[1], item) for key, item in value.items()}
    for arm in args:  # Union / Optional: the first arm whose shape fits the value
        if _fits(arm, value):
            return _spelled_as_aliases(arm, value)
    return value


def _fits(annotation: Any, value: Any) -> bool:
    """Whether ``value`` has the container shape of ``annotation`` (model, list, dict)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return isinstance(value, Mapping)
    origin = get_origin(annotation)
    if origin in (list, tuple):
        return isinstance(value, (list, tuple))
    return origin is dict and isinstance(value, Mapping)


def _model_keys_as_aliases(model: type[BaseModel], value: Any) -> Any:
    """``value``'s keys for ``model`` spelled as aliases, nested values likewise."""
    if not isinstance(value, Mapping):
        return value
    fields: dict[str, tuple[str, Any]] = {}
    for name, info in model.model_fields.items():
        spelled = (info.alias or name, info.annotation)
        fields[name] = fields[spelled[0]] = spelled
    spelled_value: dict[str, Any] = {}
    for key, item in value.items():
        alias, annotation = fields.get(key, (key, None))
        spelled_value[alias] = _spelled_as_aliases(annotation, item)
    return spelled_value


def merged_config(
    cls: "type[BaseConfig]", case_dir: Union[Path, str], payload: Mapping[str, Any]
) -> "BaseConfig":
    """The config ``cls`` holds in ``case_dir`` with ``payload`` laid over it, validated.

    Use it to apply a *partial* payload (only ``executor``, only the blocks' cell
    counts) without resetting the keys it does not name to their defaults; validate
    ``payload`` alone (``cls.model_validate``) to replace the config instead. Nested
    mappings merge per key and equal-length lists of mappings per item; every other
    value replaces. Payload keys may use a field's name or its alias. A case that does
    not hold the config (no file, no sub-dict, required keys missing) yields
    ``payload`` alone; one whose config is invalid raises ``ValueError``. OpenFOAM reads
    expand ``#include`` and ``$var``, so writing the result stores the expanded values.

    Example::

        write_configs([merged_config(NeoNControlConfig, case, {"executor": "GPU"})], case)
    """
    current = _held_config(cls, case_dir)
    return cls.model_validate(_overlay(current, _spelled_as_aliases(cls, payload)))


def _held_config(cls: "type[BaseConfig]", case_dir: Union[Path, str]) -> dict[str, Any]:
    """The config ``cls`` holds in ``case_dir`` as an alias-keyed dict, ``{}`` if it holds none."""
    try:
        loaded = cls.load(case_dir=case_dir)
    except (FileNotFoundError, KeyError):
        return {}  # no file, no sub-dict: the payload alone has to make the config
    except ValidationError as exc:
        if all(error["type"] == "missing" for error in exc.errors()):
            return {}  # not its required keys: the case does not hold this config yet
        msg = f"{cls.__name__} in {case_dir} is invalid, so no payload can be merged over it"
        raise ValueError(msg) from exc
    return loaded.model_dump(mode="python", by_alias=True, exclude_none=True)


def _under_subdict(payload: dict[str, Any], subdict: Optional[str]) -> dict[str, Any]:
    """Nest ``payload`` under its declared sub-dict path, if it has one.

    The merged write below emits one whole-file payload, so a config owning only
    a block has to be lifted into place first or its keys land beside the block
    the reader takes them from. Dotted paths nest one level per component, as
    ``BaseConfig.load`` reads them.
    """
    if not subdict:
        return payload
    for part in reversed(subdict.split(".")):
        payload = {part: payload}
    return payload


def _payload(inst: BaseModel, *, exclude_unset: bool = False) -> dict[str, Any]:
    """The whole-file payload ``inst`` writes: its OpenFOAM dump, nested under its sub-dict."""
    return _under_subdict(
        inst.model_dump(
            mode="python",
            exclude_none=True,
            exclude_unset=exclude_unset,
            by_alias=True,
            # OpenFOAM literal mapping for FieldValue types (write_configs
            # only writes OpenFOAM strategies — see _write_merged_payload).
            context={"format": "openfoam"},
        ),
        type(inst).io_config.subdict,  # type: ignore[attr-defined]
    )


def _one_inside_other(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    """Whether one of two different entry addresses lies inside the other."""
    shorter, longer = sorted((first, second), key=len)
    return shorter != longer and longer[: len(shorter)] == shorter


def _refuse_enclosing(
    claims: dict[tuple[str, ...], tuple[str, Any]], owner: str, address: tuple[str, ...]
) -> None:
    """Raise when another owner edits an entry that holds, or lies inside, ``address``."""
    for held_address, (held_owner, _value) in claims.items():
        if held_owner != owner and _one_inside_other(address, held_address):
            outer, inner = sorted((held_address, address), key=len)
            raise ValueError(
                f"{held_owner} and {owner} change {'.'.join(outer)} and {'.'.join(inner)}"
            )


def _claim(claims: dict[tuple[str, ...], tuple[str, Any]], owner: str, edits: _Edits) -> None:
    """Record ``owner``'s edits; another owner's differing or enclosing edit of an entry raises."""
    for address, value in edits.items():
        _refuse_enclosing(claims, owner, address)
        held = claims.get(address)
        if held is not None and held[1] != value:
            raise ValueError(
                f"{held[0]} and {owner} change {'.'.join(address)} to different values"
            )
        claims[address] = (owner, value)


def _file_edits(root: Any, path: Path, contribs: list[BaseModel]) -> _Edits:
    """The edits a group of co-owners makes to the file at ``path``.

    A slice the file reads back as contributes what it changed; the others are
    deep-merged and written whole, under the changes of the first kind.
    """
    unread: dict[str, Any] = {}
    claims: dict[tuple[str, ...], tuple[str, Any]] = {}
    for inst in contribs:
        loaded = _loaded_as_saved(inst, path)
        if loaded is None:
            _deep_merge(unread, _payload(inst))
            continue
        spelled, saved = _spelled_and_saved(loaded, inst, _payload)
        edits = _declared_removals(inst, _edits(root, spelled, saved))
        _claim(claims, type(inst).__name__, edits)
    edits = _edits(root, {}, unread)
    edits.update({address: value for address, (_owner, value) in claims.items()})
    return edits


def _start_from(source: Optional[Union[Path, str]], path: Path, file: str) -> None:
    """Copy ``file`` of the ``source`` case to ``path`` when ``path`` does not exist yet."""
    origin = Path(source) / file if source is not None else None
    if origin is None or path.exists() or not origin.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(origin, path)


def write_configs(
    instances: Iterable[BaseModel],
    case_dir: Union[Path, str],
    *,
    source: Optional[Union[Path, str]] = None,
) -> dict[str, list[str]]:
    """Group ``instances`` by ``io_config.file`` and write one file per group.

    For an existing OpenFOAM file each instance contributes the entries it changed
    against the file as it reads back; an instance the file does not hold yet
    contributes its whole ``model_dump(by_alias=True, exclude_none=True)`` payload,
    deep-merged last-wins with the others of its kind.

    Args:
        instances: Configs to persist. Instances without ``io_config`` (no IO
            strategy registered) are skipped.
        case_dir: Case directory; each ``io_config.file`` resolves relative to it.
        source: Case the configs were loaded from. A file ``case_dir`` lacks starts
            as its copy there, so the entries no config holds (a regex patch or
            solver entry no declared key resolves) are kept.

    Returns:
        Mapping of ``relative_file_path`` → contributing class names.

    Raises:
        TypeError: If two contributors to the same file declare different
            strategy classes (e.g. one YAML + one OpenFOAM into the same path).
        ValueError: If two contributors change one entry to different values.
        NotImplementedError: For strategies without a merged-write path (only
            :class:`OpenFOAMStrategy` is wired up; extend
            :func:`_write_merged_payload` when adding more).
    """
    groups: dict[str, list[BaseModel]] = defaultdict(list)
    for inst in instances:
        io = getattr(type(inst), "io_config", None)
        if io is None:
            continue
        groups[io.file].append(inst)

    case_dir_path = Path(case_dir)
    report: dict[str, list[str]] = {}
    for file, contribs in groups.items():
        writers = {
            type(type(c).io_config.writer)  # type: ignore[attr-defined]
            for c in contribs
        }
        if len(writers) > 1:
            names = ", ".join(sorted(s.__name__ for s in writers))
            raise TypeError(f"Cannot write {file!r}: contributors use mixed strategies ({names})")

        strategy = type(contribs[0]).io_config.writer  # type: ignore[attr-defined]
        _start_from(source, case_dir_path / file, file)
        _write_merged_payload(strategy, case_dir_path / file, contribs)
        report[file] = [type(c).__name__ for c in contribs]
    return report


def _write_merged_payload(strategy: Any, path: Path, contribs: list[BaseModel]) -> None:
    """Emit one file's co-owners through the shared write engine.

    OpenFOAM files are edited entry by entry (:func:`_file_edits`) through the
    engine behind ``BaseConfig.save``, which puts the ``FoamFile`` header first and
    synthesises one for a header-less dict config.
    """
    if isinstance(strategy, OpenFOAMStrategy):
        root = _read_or_new(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_edits(path, root, _file_edits(root, path, contribs))
        return
    if isinstance(strategy, YAMLStrategy):
        # Whole-file YAML (e.g. ``system/preprocess.yaml``): no ``FoamFile`` header,
        # dumped through the same engine the OpenFOAM path uses (it dispatches on the
        # ``.yaml`` suffix / ``fmt``). Grouping is per file, so this is a whole-file
        # write like the OpenFOAM branch.
        merged: dict[str, Any] = {}
        for inst in contribs:
            _deep_merge(merged, _payload(inst))
        _write_payload(path, merged, (), "yaml")
        return
    raise NotImplementedError(f"write_configs: no merged-write path for {type(strategy).__name__}")
