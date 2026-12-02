# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Shared helpers of the linear-solver specs.

Blocks live on disk in ``test/foam/cases/neonLinearSolvers/system`` so they go through the
real OpenFOAM parser, which is why expected values compare against the parsed file.
"""

import shutil
from pathlib import Path
from typing import Annotated, Any

import pybFoam as pyf
from pydantic import TypeAdapter

from neofoam.foam import fvSolution
from neofoam.framework.model import Model
from neofoam.io import write_configs
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.linear_solvers import SOLVERS, Keyed

_CASE = Path(__file__).parents[1] / "foam" / "cases" / "neonLinearSolvers"
_FILE = {"format": "openfoam"}


def _blocks(name: str) -> dict[str, Any]:
    """Every block of one fixture file, as the OpenFOAM parser returns them."""
    return _to_python(pyf.dictionary.read(str(_CASE / "system" / name)))


def _solvers_of(backend: str) -> TypeAdapter[Any]:
    """The solver plugins of ``backend``, selected by a block's key as a slice selects them."""
    return TypeAdapter(Annotated[Any, Keyed(SOLVERS, backend, "solver")])


_NEON = ("ginkgo",)
_OPENFOAM = ("openfoam",)


def _slice(name: str, backends: tuple[str, ...] = _NEON) -> Any:
    """A per-spec slice declaring ``p`` and ``U`` on ``backends``, as operations build it."""
    slice_cls = Model(name).config(fvSolution)
    for backend in backends:
        slice_cls.add("p", "U", backend=backend)
    return slice_cls


def _case_with_p(tmp_path: Path, block: dict[str, Any]) -> Path:
    """A case copy whose ``solvers.p`` is ``block``."""
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    path = case / "system" / "fvSolution"
    root = pyf.dictionary.read(str(path))
    solvers = root.subDict("solvers")
    solvers.remove("p")
    solvers.subDictOrAdd("p")
    _fill(solvers.subDict("p"), block)
    root.write(str(path))
    return case


def _fill(node: Any, block: dict[str, Any]) -> None:
    """Copy a parsed block into a pybFoam dictionary."""
    for key, value in block.items():
        if isinstance(value, dict):
            node.subDictOrAdd(key)
            _fill(node.subDict(key), value)
        else:
            node.set(key, value)


def _saved_p(slice_cls: Any, case: Path) -> dict[str, Any]:
    """``solvers.p`` of ``case`` after the slice loaded and wrote it back."""
    write_configs([slice_cls.load(case_dir=case)], case)
    return _to_python(pyf.dictionary.read(str(case / "system/fvSolution")))["solvers"]["p"]
