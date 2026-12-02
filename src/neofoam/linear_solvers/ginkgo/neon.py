# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The run-start conversion of the ``fvSolution`` solver blocks to the Ginkgo configs NeoN runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, Iterable, Optional, cast

import pybFoam as pyf
from pydantic import TypeAdapter, ValidationError

from neofoam import neofoam_bindings as nfb
from neofoam.io.strategies.openfoam_strategy import foam_key
from neofoam.linear_solvers import SOLVERS, Keyed, RunsOnGinkgo, find_plugin

# A NeoN field's block, as its slice types it.
_GINKGO_BLOCK: TypeAdapter[Any] = TypeAdapter(Annotated[Any, Keyed(SOLVERS, "ginkgo", "solver")])


def _read_leaf(settings: Any, key: str) -> Any:
    """One word, number or sub-dictionary of a NeoN dictionary."""
    # The binding has no type query, and a failed typed get logs; the sub-dictionary
    # check is silent, so it goes first.
    try:
        return _read_block(settings.subDict(key))
    except TypeError:
        pass
    for getter in (settings.get_string, settings.get_int, settings.get_double, settings.get_bool):
        try:
            return getter(key)
        except (RuntimeError, TypeError, ValueError):
            continue
    raise ValueError(f"linear-solver entry {key!r} cannot be read")


def _read_block(settings: Any) -> dict[str, Any]:
    """A NeoN dictionary as plain values."""
    return {key: _read_leaf(settings, key) for key in settings.keys()}


def _as_file(config: dict[str, Any]) -> dict[str, Any]:
    """``config``, or its reference to a JSON file when it holds a switch."""
    # NeoN's Ginkgo parser takes no bool from its dictionary, but reads a
    # sub-dictionary's ``configFile`` in its place. The name follows the content, and the
    # file is moved into place, so the ranks of a parallel run can share it. NeoN #753
    # (8d2e2f4fc2) passes bools on: drop this once the NeoN submodule is past it.
    if not any(isinstance(value, bool) for value in config.values()):
        return config
    text = json.dumps(config, indent=2, sort_keys=True)
    path = Path(f"ginkgo.{hashlib.sha256(text.encode()).hexdigest()[:12]}.json")
    scratch = path.with_suffix(f".{os.getpid()}")
    scratch.write_text(text)
    scratch.replace(path)
    reference = {"configFile": str(path)}
    # The mapper names a preconditioner in its report label by the type.
    return {"type": config["type"], **reference} if "type" in config else reference


def _to_neon(values: dict[str, Any], target: Any) -> Any:
    """``target`` filled with ``values``, keeping each value's type."""
    inserters = {
        str: target.insert_string,
        int: target.insert_int,
        float: target.insert_double,
        bool: target.insert_bool,
    }
    for key, value in values.items():
        if isinstance(value, dict):
            target.insert_dict(key, _to_neon(_as_file(value), type(target)()))
        else:
            inserters[type(value)](key, value)
    return target


def _ginkgo_block(settings: Any) -> Optional[RunsOnGinkgo]:
    """The Ginkgo plugin of one block, ``None`` for a block left to the mapper as written."""
    name = settings.get_string("solver") if settings.contains("solver") else ""
    found = find_plugin(SOLVERS, "ginkgo", name)
    # A native ``solver Ginkgo`` block is the mapper's as written.
    if found is None or not issubclass(found[0], RunsOnGinkgo):
        return None
    try:
        return cast(RunsOnGinkgo, _GINKGO_BLOCK.validate_python(_read_block(settings)))
    except ValidationError:
        if found[0].model_fields["solver"].default == name:
            raise
        # An OpenFOAM block with no Ginkgo counterpart (``preconditioner FDIC``, a nested
        # ``preconditioner { ... }``) stays the mapper's.
        return None


def _selected_keys(solvers: Any, fields: tuple[str, ...]) -> list[str]:
    """The keys of ``solvers`` that ``fields`` select, each once, as OpenFOAM selects them."""
    keys = list(solvers.keys())
    # pybFoam matches a name as OpenFOAM does: the literal key, else the last regex key
    # (a quoted one). Each key holds its position, which gives the NeoN key back.
    index = pyf.dictionary()
    for position, key in enumerate(keys):
        index.set(foam_key(key), position)
    return list(dict.fromkeys(keys[index.get[int](name)] for name in fields if index.found(name)))


def build_neon_solver_settings(solvers: Any, fields: Iterable[str]) -> None:
    """Convert the ``solvers`` entries of ``fields`` to NeoN solver dictionaries, in place.

    Call it once at NeoN solver start with the fields the solver reads. The block each
    of them selects (its own key, else the regex key OpenFOAM matches it by) is read as
    the Ginkgo plugin it names, an OpenFOAM name as its equivalent (``openfoam_aliases``),
    and becomes that plugin's ``as_ginkgo_json``.
    The deprecated NeoN mapper finishes the entry each field selects: the controls as
    Ginkgo criteria, the report label and, for a block without a Ginkgo plugin, the
    translation. The file is not touched. A part of a Ginkgo config that holds a switch
    is written to ``ginkgo.<hash>.json`` in the working directory, as NeoN cannot pass a
    bool on to Ginkgo. Not thread-safe: it mutates ``solvers``.

    Example::

        solvers = rt.fv_solution_dict.subDict("solvers")
        build_neon_solver_settings(solvers, ("p", "U"))
    """
    fields = tuple(fields)
    distributed = bool(pyf.Pstream.parRun()) and int(pyf.Pstream.nProcs()) > 1
    for key in _selected_keys(solvers, fields):
        block = _ginkgo_block(solvers.subDict(key))
        if block is not None:
            solvers.insert_dict(key, _to_neon(block.as_ginkgo_json(distributed), type(solvers)()))
    for field in fields:
        nfb.map_solver_settings(solvers, field)
