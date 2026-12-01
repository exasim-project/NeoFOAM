# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec that the typed slices load every tutorial's ``system/fvSolution`` as written.

The tutorials use OpenFOAM's names: both slices type them as the OpenFOAM plugins; NeoN's
fvSolution mapper translates them to Ginkgo when the NeoN solver starts.
"""

import re
from pathlib import Path
from typing import Any, Optional

import pybFoam as pyf
import pytest
from pydantic import TypeAdapter

from neofoam.foam import neonFvSolution, openfoamFvSolution
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.linear_solvers import LinearSolver

_ROOT = Path(__file__).parents[2]
_TUTORIALS = sorted((_ROOT / "tutorials").glob("**/system/fvSolution"))
_FIELDS = ("p", "pFinal", "U", "UFinal")
_SLICES = {"neon": neonFvSolution, "openfoam": openfoamFvSolution}


def _block(solvers: dict[str, Any], field: str) -> Optional[dict[str, Any]]:
    """The block selecting ``field``: its literal key, else a regex key."""
    if field in solvers:
        return solvers[field]
    return next((solvers[key] for key in solvers if re.fullmatch(key.strip('"'), field)), None)


@pytest.mark.parametrize("backend", ["openfoam", "neon"])
@pytest.mark.parametrize(
    "path", _TUTORIALS, ids=lambda path: str(path.parents[1].relative_to(_ROOT / "tutorials"))
)
def test_tutorial_blocks_are_typed(path: Path, backend: str) -> None:
    solvers = _to_python(pyf.dictionary.read(str(path)))["solvers"]
    blocks = {field: _block(solvers, field) for field in _FIELDS}
    validated = [
        TypeAdapter(_SLICES[backend]._block_type()).validate_python(block)
        for field, block in blocks.items()
        if block is not None
    ]
    assert all(isinstance(block, LinearSolver) for block in validated)
