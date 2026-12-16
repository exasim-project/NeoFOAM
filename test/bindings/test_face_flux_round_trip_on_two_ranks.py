# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A face flux read into NeoN and written back on two ranks equals the flux OpenFOAM read.

NeoN orders the faces [internal | processor | physical]: the processor faces are internal
faces whose neighbour is a ghost cell, stored in a surface field's internal vector behind
the internal faces, while OpenFOAM keeps them in processor patches behind the physical
ones. The reader and the writer permute between the two; a permutation applied on one side
only, or a processor patch read in the wrong order, changes a written value. Only a
decomposed case has processor patches, so the worker runs on two ranks.

Every face of ``phi`` holds its own value before decomposePar (the internal faces 1, 2, ...,
the wall faces 1001, 1002, ...), so a face that lands on another face's slot shows. The
values pass through unchanged, so the comparison is exact. Besides the round trip, the
NeoN layout in between is checked against the values OpenFOAM read. The layout does not
depend on the executor: the worker runs on Serial.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from _templates.control import CONTROL
from _templates.meshes import ONE_WALL

from neofoam.fields.bc import CalculatedBC, ZeroGradientBC
from neofoam.fields.value_types import NonUniform
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    SURFACE,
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
_WORKER = Path(__file__).parent / "_face_flux_round_trip_worker.py"
_NPROCS = 2
#: A 4 x 4 x 4 cube: 144 internal faces, 96 wall faces.
_N_INTERNAL_FACES = 144
_N_WALL_FACES = 96


def _case() -> Pipeline:
    """A cube with U and a phi of distinct face values, split in two along x."""
    return (
        from_template(_CASES / "common")
        | write(
            "system/controlDict",
            CONTROL | {"application": "none", "endTime": 1, "deltaT": 1, "writeInterval": 1},
        )
        | copy(_CASES / "split_x" / "decomposeParDict", "system/decomposeParDict")
        | block_mesh(box(n=(4, 4, 4), dims=(1.0, 1.0, 1.0), patches=ONE_WALL))
        | field(
            "U",
            dimensions=Dim.VELOCITY,
            internal=(0.0, 0.0, 0.0),
            bc={ALL_PATCHES: ZeroGradientBC()},
        )
        | field(
            "phi",
            kind=SURFACE,
            dimensions=Dim(length=3, time=-1),
            internal=np.arange(1.0, _N_INTERNAL_FACES + 1.0),
            bc={
                "walls": CalculatedBC(
                    value=NonUniform(nonuniform=list(np.arange(1001.0, 1001.0 + _N_WALL_FACES)))
                )
            },
        )
        | run("decomposePar")
        | run(sys.executable, str(_WORKER), "-parallel", np=_NPROCS)
    )


@pytest.fixture(scope="module")
def dumps(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, np.ndarray]]:
    """The arrays of every rank."""
    case = _case().build_at(tmp_path_factory.mktemp("face_flux_round_trip"))
    return [dict(np.load(case.path / f"round_trip_{rank}.npz")) for rank in range(_NPROCS)]


def test_face_flux_written_back_equals_the_flux_read(dumps: list[dict[str, np.ndarray]]) -> None:
    for rank, arrays in enumerate(dumps):
        read = {
            key[len("read/") :]: value for key, value in arrays.items() if key.startswith("read/")
        }
        assert "walls" in read and len(arrays["processor"]) == 1, f"rank {rank}"
        for name, values in read.items():
            np.testing.assert_array_equal(
                arrays[f"written/{name}"], values, err_msg=f"phi {name}, rank {rank} of 2"
            )


def test_face_flux_holds_processor_faces_behind_the_internal_faces(
    dumps: list[dict[str, np.ndarray]],
) -> None:
    for rank, arrays in enumerate(dumps):
        processor = [arrays[f"read/{name}"] for name in arrays["processor"]]
        np.testing.assert_array_equal(
            arrays["neon_internal"],
            np.concatenate([arrays["read/internal"], *processor]),
            err_msg=f"phi internal vector, rank {rank} of 2",
        )
        np.testing.assert_array_equal(
            arrays["neon_boundary"], arrays["read/walls"], err_msg=f"phi boundary, rank {rank} of 2"
        )
