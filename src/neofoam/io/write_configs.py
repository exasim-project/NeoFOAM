# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Write a batch of configs, combining co-owners of a file into one write.

Several ``BaseConfig`` classes can declare the same ``io_config.file``:
``TransportPropertiesConfig`` + ``BoussinesqConfig`` → ``constant/transportProperties``;
the PIMPLE + boussinesq ``fvSchemes`` slices → ``system/fvSchemes``. The OpenFOAM
writer clears a file before rewriting it (so re-saving a single config drops keys
it no longer carries — e.g. a BC flipped from ``fixedValue`` to ``zeroGradient``
must not leave a stale ``value``). That same clear would make sequential
per-config writes clobber each other, so :func:`write_configs` first groups
instances by their target file and deep-merges each group's
``model_dump(by_alias=True, exclude_none=True)`` into one payload, then writes
that payload once. A co-owner that declares a ``subdict`` contributes its payload
nested under that block.

Each slice of a loaded file also holds the other slices' keys as undeclared extras.
An entry a config declares therefore replaces any undeclared copy, whole, whatever
the order; two configs that declare one entry with different values raise. Only
entries nobody declares are last-wins in iteration order.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from pydantic import BaseModel

from neofoam.io.base import BaseConfig
from neofoam.io.dictfile import _write_payload
from neofoam.io.strategies.openfoam_strategy import OpenFOAMStrategy
from neofoam.io.strategies.yaml_strategy import YAMLStrategy

__all__ = ["write_configs"]

_EntryPath = tuple[str, ...]


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Recursive last-wins merge: keys in ``src`` overwrite ``dst`` in place."""
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], value)
        else:
            dst[key] = value
    return dst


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


def _declared_entries(instance: BaseModel, payload: dict[str, Any]) -> dict[_EntryPath, Any]:
    """The entries of ``payload`` that ``instance`` declares, by path; extras are left out."""
    entries: dict[_EntryPath, Any] = {}
    for name, info in type(instance).model_fields.items():
        key = info.alias or name
        if key not in payload:
            continue
        section = getattr(instance, name)
        if isinstance(section, BaseModel) and isinstance(payload[key], dict):
            extras = section.model_extra or {}
            entries.update({(key, k): v for k, v in payload[key].items() if k not in extras})
            continue
        own = instance.declared_keys(key) if isinstance(instance, BaseConfig) else None
        if own is None:
            entries[(key,)] = payload[key]
        else:
            entries.update({(key, k): payload[key][k] for k in own})
    return entries


def _set_entry(merged: dict[str, Any], path: _EntryPath, value: Any) -> None:
    """Replace the entry at ``path`` whole, so no key of an older copy survives in it."""
    node = merged
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value


def _merged_payload(file: str, contribs: list[BaseModel]) -> dict[str, Any]:
    """One payload for ``file``: declared entries win over the undeclared copies of them."""
    merged: dict[str, Any] = {}
    declared: dict[_EntryPath, tuple[str, Any]] = {}
    for inst in contribs:
        payload = inst.model_dump(
            mode="python",
            exclude_none=True,
            by_alias=True,
            # OpenFOAM literal mapping for FieldValue types (write_configs
            # only writes OpenFOAM strategies — see _write_merged_payload).
            context={"format": "openfoam"},
        )
        subdict = type(inst).io_config.subdict  # type: ignore[attr-defined]
        prefix = tuple(subdict.split(".")) if subdict else ()
        for path, value in _declared_entries(inst, payload).items():
            owner, owned = declared.setdefault((*prefix, *path), (type(inst).__name__, value))
            if owned != value:
                raise ValueError(
                    f"Cannot write {file!r}: {owner} and {type(inst).__name__} both declare "
                    f"{'.'.join((*prefix, *path))} with different values"
                )
        # A copy: the merge shares the payload's blocks and later merges mutate them.
        _deep_merge(merged, _under_subdict(deepcopy(payload), subdict))
    # Shortest first, so an entry declared inside a block lands in the declared block.
    for path in sorted(declared, key=len):
        _set_entry(merged, path, declared[path][1])
    return merged


def write_configs(
    instances: Iterable[BaseModel],
    case_dir: Union[Path, str],
) -> dict[str, list[str]]:
    """Group ``instances`` by ``io_config.file`` and write one file per group.

    Each instance contributes its ``model_dump(by_alias=True, exclude_none=True)``
    payload; co-owners of a file are merged, a declared entry replacing the
    undeclared copies of it.

    Args:
        instances: Configs to persist. Instances without ``io_config`` (no IO
            strategy registered) are skipped.
        case_dir: Case directory; each ``io_config.file`` resolves relative to it.

    Returns:
        Mapping of ``relative_file_path`` → contributing class names.

    Raises:
        TypeError: If two contributors to the same file declare different
            strategy classes (e.g. one YAML + one OpenFOAM into the same path).
        ValueError: If two contributors declare the same entry with different
            values.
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
        merged = _merged_payload(file, contribs)

        writers = {
            type(type(c).io_config.writer)  # type: ignore[attr-defined]
            for c in contribs
        }
        if len(writers) > 1:
            names = ", ".join(sorted(s.__name__ for s in writers))
            raise TypeError(f"Cannot write {file!r}: contributors use mixed strategies ({names})")

        strategy = type(contribs[0]).io_config.writer  # type: ignore[attr-defined]
        _write_merged_payload(strategy, case_dir_path / file, merged)
        report[file] = [type(c).__name__ for c in contribs]
    return report


def _write_merged_payload(strategy: Any, path: Path, data: dict[str, Any]) -> None:
    """Emit a pre-merged (whole-file) payload through the shared write engine.

    The caller already merged co-owners in Python, so this hands the payload to
    :func:`neofoam.io.dictfile._write_payload` -- the same engine behind
    ``BaseConfig.save`` -- which injects a ``FoamFile`` header for header-less
    dict configs. A payload that round-tripped through ``load(...)`` (e.g. the
    AI-fill push) carries ``FoamFile`` as its last key; hoist it to the front so
    the header leads the file (OpenFOAM rejects a non-leading header).
    """
    if isinstance(strategy, OpenFOAMStrategy):
        if "FoamFile" in data:
            data = {"FoamFile": data["FoamFile"], **data}
        # merge: a pre-existing file (e.g. fill_case's mirrored fvSolution) keeps
        # the entries no config models; only the payload's sections are rewritten.
        _write_payload(path, data, (), "openfoam", merge=True)
        return
    if isinstance(strategy, YAMLStrategy):
        # Whole-file YAML (e.g. ``system/preprocess.yaml``): no ``FoamFile`` header,
        # dumped through the same engine the OpenFOAM path uses (it dispatches on the
        # ``.yaml`` suffix / ``fmt``). Grouping is per file, so this is a whole-file
        # write like the OpenFOAM branch.
        _write_payload(path, data, (), "yaml")
        return
    raise NotImplementedError(f"write_configs: no merged-write path for {type(strategy).__name__}")
