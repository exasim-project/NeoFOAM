# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: an incompressibleVoFNeoN case's declared tables become ``postProcessing/<name>.csv``.

**Integration, real NeoN + OpenFOAM.** ``test/solver/incompressibleFluidNeoN/test_post_process``
pins the NeoN ``internal`` source; this module pins the VoF solver's seam — that
``incompressibleVoFNeoN`` loads the case's declaration, steps it after ``write_output``, puts
the adapter's mesh on ``Context.mesh`` for the cell geometry, and that the tables name the
solver's registry fields (``alpha1``, not the on-disk ``alpha.water``).

**The case.** ``cases/stationaryDroplet`` (40 x 40 cells, ``setAlphaField`` cuts the droplet)
run for three steps of its ``deltaT 2e-5`` on Serial with a write every step, so the last time
directory and the last CSV row describe the same state. ``cases/postprocess_yaml`` overlays the
declaration; without it the run must create no ``postProcessing/`` directory. NeoN/Kokkos and
OpenFOAM keep per-process global state, so each solve runs in a fresh interpreter. The
time-loop order tests run ``execution_graph`` on stub models only, no solve.

**Tolerance.** The reference values are recomputed from the *written* time directory, so the
error budget is the ASCII round-trip of ``writePrecision 12``; ``_RTOL`` leaves two decades of
headroom over a sum of 1600 such values.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neofoam.framework.context import Context
from neofoam.framework.model import ModelRuntime
from neofoam.framework.operations import Operation, SequentialOp
from neofoam.framework.types import OperationMetadata
from neofoam.solver.incompressibleVoFNeoN.incompressibleVoFNeoN import execution_graph
from neofoam.tooling.casebuild import CaseDir, block_mesh, from_template, patch

from ..incompressibleFluid.comparison_helpers import read_internal_fields
from ..incompressibleFluid.solved_case import read_table

_CASES = Path(__file__).parent / "cases"

#: ``cases/stationaryDroplet/system/blockMeshDict``: 8 mm x 8 mm x 0.2 mm in 40 x 40 x 1 cells.
_CELL_VOLUME = 8e-3 / 40 * 8e-3 / 40 * 2e-4

#: Three steps of the case's ``deltaT 2e-5``.
_END_TIME = "6e-05"

#: See the module docstring: ASCII round-trip of ``writePrecision 12``.
_RTOL = 1e-9


def _run(command: list[str], case: CaseDir) -> None:
    completed = subprocess.run(
        command,
        cwd=str(case.path),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, (
        f"{command[0]} failed in {case.path}:\n"
        f"{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}"
    )


def _overlay(source: Path) -> Any:
    """Copy a checked-in declaration directory over the built case."""

    def step(case: CaseDir) -> None:
        shutil.copytree(source, case.path, dirs_exist_ok=True)

    return step


def _initial_fields(case: CaseDir) -> None:
    shutil.copytree(case.path / "0.orig", case.path / "0", dirs_exist_ok=True)
    _run(["setAlphaField"], case)


def _solved_droplet(path: Path, *declarations: Path) -> CaseDir:
    """The droplet meshed, cut, overlaid with *declarations* and solved for three steps."""
    pipeline = from_template(_CASES / "stationaryDroplet") | patch(
        "system/controlDict", endTime=_END_TIME, writeControl="timeStep", writeInterval=1
    )
    for declaration in declarations:
        pipeline = pipeline | _overlay(declaration)
    case = (pipeline | block_mesh() | _initial_fields).build_at(path)
    _run(
        [
            sys.executable,
            "-c",
            "from neofoam.solver.incompressibleVoFNeoN import run; run(['incompressibleVoFNeoN'])",
        ],
        case,
    )
    return case


def _written(case: CaseDir, field_name: str) -> np.ndarray:
    """The internal field at the end time, read in a fresh interpreter with a deadline."""
    return read_internal_fields(case.path, case.path / _END_TIME, [field_name])[field_name]


@pytest.fixture(scope="module")
def droplet_with_tables(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    return _solved_droplet(
        tmp_path_factory.mktemp("postprocess") / "droplet", _CASES / "postprocess_yaml"
    )


def test_a_declared_table_gets_one_row_per_time_step(droplet_with_tables: CaseDir) -> None:
    header, rows = read_table(droplet_with_tables, "volume_alpha1")

    assert header == ["time", "volume_alpha1"]
    assert_allclose(
        [float(row[0]) for row in rows],
        [2e-5, 4e-5, 6e-5],
        rtol=_RTOL,
        err_msg="stationaryDroplet: volume_alpha1 times",
    )


def test_the_alpha1_row_is_the_water_volume_as_written(droplet_with_tables: CaseDir) -> None:
    written_alpha = _written(droplet_with_tables, "alpha.water")

    _, rows = read_table(droplet_with_tables, "volume_alpha1")

    assert float(rows[-1][1]) == pytest.approx(
        float(written_alpha.sum()) * _CELL_VOLUME, rel=_RTOL
    ), "volume_alpha1 at the last step is not the volume integral of the written alpha.water"


def test_the_max_row_is_the_peak_speed_as_written(droplet_with_tables: CaseDir) -> None:
    written_u = _written(droplet_with_tables, "U")

    _, rows = read_table(droplet_with_tables, "max_mag_U")

    assert float(rows[-1][1]) == pytest.approx(
        float(np.linalg.norm(written_u, axis=1).max()), rel=_RTOL
    ), "max_mag_U at the last step is not the peak of the written |U|"


def test_the_max_table_names_its_columns(droplet_with_tables: CaseDir) -> None:
    header, _ = read_table(droplet_with_tables, "max_mag_U")

    assert header == ["time", "max_mag_U"]


def test_a_case_without_a_declaration_writes_no_post_processing(tmp_path: Path) -> None:
    case = _solved_droplet(tmp_path / "droplet")

    assert not (case.path / "postProcessing").exists()


def _operations(op_names: list[str]) -> list[Operation]:
    return [
        Operation(func=SequentialOp(lambda _ctx: None), metadata=OperationMetadata(op_name=name))
        for name in op_names
    ]


def _core_model(spec_name: str, op_names: list[str]) -> ModelRuntime:
    """A built core model as the graph step reads it: a spec name and named ops."""
    operations = _operations(op_names)
    return ModelRuntime(
        spec=SimpleNamespace(name=spec_name, _build_operations_for=lambda _rt: operations),
        name=spec_name,
        config=None,
    )


def _solver_with_core_models() -> SimpleNamespace:
    """The solver as the graph step reads it: the core models, no optional ones."""
    state = SimpleNamespace(
        core_models=[
            _core_model("MULESNeoN", ["alpha_advection"]),
            _core_model(
                "PimpleVoFNeoN", ["frame_gravity", "rotate_old_times", "momentum", "continuity"]
            ),
            _core_model("SurfaceForcesNeoN", ["surface_forces"]),
            _core_model("solutionLoop", ["set_time_step", "increment_time"]),
            _core_model("fieldWriter", ["write_output"]),
            _core_model("postProcess", ["post_process"]),
        ],
        optional_models=[],
    )
    return SimpleNamespace(state=state)


def test_the_time_loop_ends_with_write_output_then_post_process() -> None:
    builder, _ = execution_graph(_solver_with_core_models(), Context(fields={}, models={}))

    time_loop = builder.operations["time_loop"]
    assert [op.operation_name for op in time_loop.sub_operations][-2:] == [
        "write_output",
        "post_process",
    ]


def test_the_time_loop_rotates_old_times_once_before_u_and_phi_are_read() -> None:
    builder, _ = execution_graph(_solver_with_core_models(), Context(fields={}, models={}))

    names = [op.operation_name for op in builder.operations["time_loop"].sub_operations]
    assert names.count("rotate_old_times") == 1
    rotate = names.index("rotate_old_times")
    assert names.index("increment_time") < rotate < names.index("alpha_advection")
    assert rotate < names.index("momentum")
