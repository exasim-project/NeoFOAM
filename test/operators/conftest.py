# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Session plumbing for the cross-backend operator parity tests.

Tests build their own setup in the test body: ``simulation(mesh, executor)``
(from ``case_setup``) returns the session-cached case handle, fields are
loaded by name and seeded with numpy, and the backend singletons ``pyb`` /
``nb`` (from ``backends``) evaluate the operators. This module only provides
the parametrization constants and the session ``WorkerPool``.

Per mesh the case is staged once per session: ``cases/common`` (its dictionaries)
plus the mesh — a shared ``parity_mesh`` or ``cases/<mesh>/blockMeshDict`` — is meshed in
a temp dir and given placeholder fields the tests seed (zeroGradient walls, ``empty`` on
the 2D meshes). Each backend/executor then gets one persistent worker on that case
(``_parity.WorkerPool``).

pybFoam and neon are hard requirements — nothing here is guarded or skipped
except GPU-executor runs on hosts without a GPU device.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import backends
import pytest
from _parity import WorkerPool
from _templates.control import CONTROL
from _templates.meshes import PARITY_MESHES, parity_mesh

from neofoam.fields.bc import ZeroGradientBC
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    Dim,
    Pipeline,
    block_mesh,
    copy,
    empty,
    field,
    from_template,
    write,
)

TEST_DIR = Path(__file__).parent
CASES_DIR = TEST_DIR / "cases"

OF_WORKER = TEST_DIR / "of_worker.py"
NEON_WORKER = TEST_DIR / "neon_worker.py"

MESH_NAMES = PARITY_MESHES
EXECUTORS = ["Serial", "GPU"]

#: The placeholder fields, by name: their dimensions and uniform value.
_FIELDS: dict[str, tuple[Dim, float | tuple[float, float, float]]] = {
    "T": (Dim.TEMPERATURE, 0.0),
    "U": (Dim.VELOCITY, (0.0, 0.0, 0.0)),
    "Gamma": (Dim(length=2, time=-1), 1.0),
    "rAU": (Dim(time=1), 1.0),
    "rAtU": (Dim(time=1), 1.0),
}


def _meshing(mesh: str) -> Pipeline:
    """Mesh a parity mesh, or one of this directory's from its ``blockMeshDict``."""
    if mesh in PARITY_MESHES:
        return parity_mesh(mesh)
    return empty() | copy(CASES_DIR / mesh / "blockMeshDict", "system/blockMeshDict") | block_mesh()


def _stage_case(mesh: str, dest: Path) -> Path:
    """The common dictionaries on *mesh*, meshed, with the placeholder fields."""
    pipeline = (
        from_template(CASES_DIR / "common")
        | write(
            "system/controlDict",
            CONTROL
            | {
                "application": "none",
                "endTime": 1,
                "deltaT": 1,
                "writeControl": "runTime",
                "writeInterval": 1,
                # 17 significant digits: the seeded fields round-trip unchanged, so
                # both backends read exactly the values the stager computed.
                "writePrecision": 17,
                "timePrecision": 16,
            },
        )
        | _meshing(mesh)
    )
    for name, (dimensions, value) in _FIELDS.items():
        pipeline = pipeline | field(
            name, dimensions=dimensions, internal=value, bc={ALL_PATCHES: ZeroGradientBC()}
        )
    return pipeline.build_at(dest).path


@pytest.fixture(scope="session", autouse=True)
def _worker_pool(tmp_path_factory: pytest.TempPathFactory) -> "Iterator[None]":
    """Install the session's WorkerPool behind the ``pyb``/``nb`` singletons."""
    backends.POOL = WorkerPool(tmp_path_factory, _stage_case, OF_WORKER, NEON_WORKER)
    yield
    backends.POOL.close()
    backends.POOL = None
