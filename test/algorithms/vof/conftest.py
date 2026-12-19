# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The workers and the parametrization of the VoF parity tests.

Every variant of a test runs on one mesh, a few representative ones on the other meshes,
and all of them on every executor (:func:`variants_on_meshes`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from _parity import Worker, WorkerPool, require_executor
from _templates.meshes import PARITY_MESHES, TWO_RANKS

from ._case import parity_case

_TEST_DIR = Path(__file__).parent

EXECUTORS = ["Serial", "CPU", "GPU"]

#: The VoF kernels refuse processor faces.
SERIAL_MESHES = [mesh for mesh in PARITY_MESHES if not mesh.endswith(TWO_RANKS)]

Workers = Callable[[str, str], tuple[Worker, Worker]]


def variants_on_meshes(
    variants: Sequence[tuple[Any, ...]],
    representatives: Sequence[tuple[Any, ...]],
    meshes: Sequence[str] = ("cartesian_nx5", "cartesian_nx20", "sheared"),
) -> list[Any]:
    """``(mesh, *variant)`` rows: all *variants* on the first mesh, *representatives* elsewhere."""
    rows = [(meshes[0], *variant) for variant in variants]
    rows += [(mesh, *variant) for mesh in meshes[1:] for variant in representatives]
    return [pytest.param(*row, id="-".join(map(str, row))) for row in rows]


def _stage(mesh: str, dest: Path) -> Path:
    return parity_case(mesh).build_at(dest).path


@pytest.fixture(scope="session")
def workers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workers]:
    """``workers(mesh, executor)``: the pybFoam and the NeoN worker; skips an absent GPU."""
    pool = WorkerPool(
        tmp_path_factory,
        _stage,
        _TEST_DIR / "_openfoam_worker.py",
        _TEST_DIR / "_neon_worker.py",
    )

    def on(mesh: str, executor: str) -> tuple[Worker, Worker]:
        require_executor(executor)
        return pool.of_worker(mesh), pool.neon_worker(mesh, executor)

    yield on
    pool.close()
