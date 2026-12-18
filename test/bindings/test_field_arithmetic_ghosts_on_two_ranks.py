# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A field arithmetic result has exchanged ghost cells only if every input has.

The volume fields store the neighbour rank's cells as ghost cells behind the owned cells, and
an interpolation refuses a field whose ghost cells were never exchanged. A pointwise result
(``nut + nu``) computes its ghost cells from those of its inputs, so they hold the neighbour
values exactly when the inputs' do; an input without them must not be hidden by the result.

Only two ranks show it: on one rank there are no ghost cells and no field is ever exchanged.
T is read with processor patches, so its ghost cells are exchanged; a field constructed with
calculated patches has none. The flags do not depend on the executor, so the worker runs on
Serial. ``_field_arithmetic_parallel_worker.py`` writes them per rank.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from _templates.control import CONTROL
from _templates.meshes import ONE_WALL

from neofoam.fields.bc import ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Pipeline,
    block_mesh,
    box,
    copy,
    field,
    from_template,
    run,
    write,
)

_CASES = Path(__file__).parents[1] / "operators" / "cases"
_WORKER = Path(__file__).parent / "_field_arithmetic_parallel_worker.py"
_NPROCS = 2


def _case() -> Pipeline:
    """A cube with T, split in two along x."""
    return (
        from_template(_CASES / "common")
        | write(
            "system/controlDict",
            CONTROL | {"application": "none", "endTime": 1, "deltaT": 1, "writeInterval": 1},
        )
        | copy(_CASES / "split_x" / "decomposeParDict", "system/decomposeParDict")
        | block_mesh(box(n=(4, 4, 4), dims=(1.0, 1.0, 1.0), patches=ONE_WALL))
        | field("T", dimensions=Dim.TEMPERATURE, internal=1.0, bc={ALL_PATCHES: ZeroGradientBC()})
        | run("decomposePar")
        | run(sys.executable, str(_WORKER), "-parallel", np=_NPROCS)
    )


@pytest.fixture(scope="module")
def flags(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, bool]]:
    """The flags of every rank."""
    case = _case().build_at(tmp_path_factory.mktemp("field_arithmetic"))
    return [json.loads((case.path / f"flags_{rank}.json").read_text()) for rank in range(_NPROCS)]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("T", True),
        ("unexchanged", False),
        ("T * T", True),
        ("T + unexchanged", False),
        ("unexchanged * T", False),
    ],
)
def test_field_arithmetic_ghosts_exchanged_only_if_every_input_is(
    flags: list[dict[str, bool]], expression: str, expected: bool
) -> None:
    for rank, rank_flags in enumerate(flags):
        assert rank_flags[expression] is expected, f"{expression} on rank {rank} of 2"
