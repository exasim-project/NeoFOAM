# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""How an ``fvSolution`` block under OpenFOAM's names becomes what NeoN runs.

``build_neon_solver_settings`` converts such a block to its Ginkgo plugin in Python and
runs it through the Ginkgo path; before, the deprecated C++ mapper translated the names.
The final NeoN dictionary must not change, so the reference is the C++ mapper alone on
the same block: it is still there and it is not the code under test. Each fixture block
of ``test/foam/cases/neonLinearSolvers`` and each tutorial is converted both ways in the
same process. A file value becomes an int, a real or a word, as the OpenFOAM to NeoN
conversion reads its token. Everything runs in-process: the conversion is a pure
function of a ``NeoN::Dictionary``, and the single-process run is not distributed.
"""

import json
from pathlib import Path
from typing import Any

import neon._neon as nn  # NeoN Python bindings
import pybFoam as pyf
import pytest

from neofoam import neofoam_bindings as nfb
from neofoam.io import to_neon
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.linear_solvers.ginkgo.neon import (
    _read_block,
    build_neon_solver_settings,
)

_ROOT = Path(__file__).parents[3]
_SYSTEM = _ROOT / "test" / "foam" / "cases" / "neonLinearSolvers" / "system"
_TUTORIALS = sorted((_ROOT / "tutorials").glob("**/system/fvSolution"))

# The fields a NeoN run solves for: pressure-velocity, Boussinesq buoyancy and the turbulence
# closures.
_FIELDS = tuple(
    name
    for field in ("p", "U", "p_rgh", "T", "k", "epsilon", "nuTilda", "omega")
    for name in (field, f"{field}Final")
)


def _token(value: Any) -> Any:
    """A parsed value as the OpenFOAM to NeoN conversion types it: label, scalar or word."""
    if isinstance(value, dict):
        return {key: _token(entry) for key, entry in value.items()}
    for number in (int, float):
        try:
            return number(value)
        except ValueError:
            continue
    return value


def _read(path: Path) -> dict[str, Any]:
    """An OpenFOAM dictionary file with its values typed as NeoN reads them."""
    return _token(_to_python(pyf.dictionary.read(str(path))))  # type: ignore[no-any-return]


def _fixture_solvers(file: str, name: str) -> Any:
    """A NeoN ``solvers`` dictionary holding one fixture block as ``p``."""
    return to_neon({"p": _read(_SYSTEM / file)[name]}, nn.Dictionary())


def _tutorial_solvers(path: Path) -> Any:
    """The ``solvers`` blocks of ``_FIELDS`` in an ``fvSolution`` file, as a NeoN run holds them.

    Each field is looked up as OpenFOAM looks it up, a pattern key included, and the
    block it finds is stored under the field's own name: NeoN holds literal keys only.
    """
    solvers = pyf.dictionary.read(str(path)).subDict("solvers")
    blocks = {
        field: _token(_to_python(solvers.subDict(field)))
        for field in _FIELDS
        if solvers.found(field)
    }
    return to_neon(blocks, nn.Dictionary())


def _mapped(solvers: Any) -> str:
    """The entries a field selected, which the mapper stamped with its report label."""
    entries = {key: block for key, block in _read_block(solvers).items() if "reportName" in block}
    return json.dumps(entries, sort_keys=True)


def _by_mapper(solvers: Any, fields: tuple[str, ...]) -> Any:
    """``solvers`` as the C++ mapper alone translates it."""
    for field in fields:
        nfb.map_solver_settings(solvers, field)
    return solvers


def _block_names(file: str) -> list[str]:
    """The block names of one fixture file, its header left out."""
    return [
        name for name in _to_python(pyf.dictionary.read(str(_SYSTEM / file))) if name != "FoamFile"
    ]


# The mapper refuses a solver it does not know, so a library solver has no reference.
_FIXTURE_BLOCKS = [
    (file, name)
    for file in ("legacyBlocks", "openfoamBlocks")
    for name in _block_names(file)
    if name != "LibrarySolver"
]


@pytest.mark.parametrize(("file", "name"), _FIXTURE_BLOCKS)
def test_openfoam_block_gives_the_settings_the_mapper_builds(file: str, name: str) -> None:
    expected = _mapped(_by_mapper(_fixture_solvers(file, name), ("p",)))
    solvers = _fixture_solvers(file, name)
    build_neon_solver_settings(solvers, ("p",))
    assert _mapped(solvers) == expected


@pytest.mark.parametrize(
    "path", _TUTORIALS, ids=lambda path: str(path.parents[1].relative_to(_ROOT / "tutorials"))
)
def test_tutorial_gives_the_settings_the_mapper_builds(path: Path) -> None:
    expected = _mapped(_by_mapper(_tutorial_solvers(path), _FIELDS))
    solvers = _tutorial_solvers(path)
    build_neon_solver_settings(solvers, _FIELDS)
    assert _mapped(solvers) == expected
