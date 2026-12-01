# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The run-start conversion of the ``fvSolution`` solver blocks to what NeoN runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pybFoam as pyf
from pydantic import ValidationError

from neofoam import neofoam_bindings as nfb
from neofoam.core.plugin_system import Registered
from neofoam.linear_solvers import GinkgoSolver, LinearSolver, OpenFoamSolver

_GINKGO_SOLVERS = Registered(LinearSolver, backend="ginkgo")
_FOAM_SOLVERS = Registered(LinearSolver, backend="openfoam")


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


def _names(registered: Registered, base: type) -> set[str]:
    """The ``solver`` names of the plugins of ``registered`` derived from ``base``."""
    plugins = [plugin for plugin in registered.plugins() if issubclass(plugin, base)]
    return {plugin.model_fields["solver"].default for plugin in plugins}


def _ginkgo_block(settings: Any) -> Any:
    """The Ginkgo plugin of one block, ``None`` for a block left to the mapper as written."""
    name = settings.get_string("solver") if settings.contains("solver") else None
    if name in _names(_GINKGO_SOLVERS, GinkgoSolver):
        return _GINKGO_SOLVERS.adapter().validate_python(_read_block(settings))
    if name not in _names(_FOAM_SOLVERS, OpenFoamSolver):
        return None
    try:
        return _FOAM_SOLVERS.adapter().validate_python(_read_block(settings)).as_ginkgo()
    except ValidationError:
        # A block the OpenFOAM plugin cannot hold (``smoother { ... }``) stays the mapper's.
        return None


def build_neon_solver_settings(solvers: Any, fields: tuple[str, ...]) -> None:
    """Convert the ``solvers`` entries of ``fields`` to NeoN solver dictionaries, in place.

    Call it once at NeoN solver start. A block under an OpenFOAM plugin's name first
    becomes its Ginkgo plugin (``as_ginkgo``); every block under a Ginkgo plugin's name
    then becomes that plugin's ``to_ginkgo``. The deprecated NeoN mapper finishes the
    entry each field selects: the controls as Ginkgo criteria, the report label and, for
    an OpenFOAM block without a Ginkgo plugin, the translation. The file is not touched.
    A part of a Ginkgo config that holds a switch is written to ``ginkgo.<hash>.json``
    in the working directory, as NeoN cannot pass a bool on to Ginkgo.
    Not thread-safe: it mutates ``solvers``.

    Example::

        build_neon_solver_settings(rt.fv_solution_dict.subDict("solvers"), ("p", "U"))
    """
    distributed = bool(pyf.Pstream.parRun()) and int(pyf.Pstream.nProcs()) > 1
    for key in solvers.keys():
        block = _ginkgo_block(solvers.subDict(key))
        if block is not None:
            solvers.insert_dict(key, _to_neon(block.to_ginkgo(distributed), type(solvers)()))
    for field in fields:
        nfb.map_solver_settings(solvers, field)
