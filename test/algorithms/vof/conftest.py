# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The workers of the VoF parity tests: one case on one mesh, one NeoN worker per executor.

The parametrizations hold one row per code path of the kernels, not a grid of variants:
``neofoam_tutorials`` runs the solver on real cases.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import pytest
from _parity import Worker, WorkerPool

from neofoam.tooling.casebuild import run, write

from ._case import MESH, parity_case

_TEST_DIR = Path(__file__).parent

#: The kernels are the same code on every executor; CPU and GPU differ from Serial in the
#: order of atomic sums, the GPU also in device memory. The GPU skips without a device.
EXECUTORS = ["Serial", "CPU", "GPU"]


class Workers(Protocol):
    """The type of the :func:`workers` fixture."""

    def __call__(self, executor: str, mesh: str = MESH) -> tuple[Worker, Worker]: ...


def _stage(mesh: str, dest: Path) -> Path:
    return parity_case(mesh).build_at(dest).path


@pytest.fixture(scope="session")
def workers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workers]:
    """``workers(executor, mesh)``: the pybFoam and the NeoN worker; skips an absent GPU."""
    pool = WorkerPool(
        tmp_path_factory,
        _stage,
        _TEST_DIR / "_openfoam_worker.py",
        _TEST_DIR / "_neon_worker.py",
    )

    def on(executor: str, mesh: str = MESH) -> tuple[Worker, Worker]:
        pool.require(executor)
        return pool.of_worker(mesh), pool.neon_worker(mesh, executor)

    yield on
    pool.close()


@pytest.fixture(scope="session")
def ranks(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    """What ``_parallel_worker`` wrote on each rank of the case split in two along x."""
    case = (
        parity_case()
        | write(
            "system/decomposeParDict",
            {"numberOfSubdomains": 2, "method": "simple", "coeffs": {"n": "(2 1 1)"}},
        )
        | run("decomposePar")
        | run(sys.executable, str(_TEST_DIR / "_parallel_worker.py"), np=2)
    ).build_at(tmp_path_factory.mktemp("parallel") / "case")
    return [json.loads((case.path / f"rank_{rank}.json").read_text()) for rank in range(2)]
