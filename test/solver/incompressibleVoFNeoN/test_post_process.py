# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: an incompressibleVoFNeoN case's declared tables become ``postProcessing/<name>.csv``.

``test/solver/incompressibleFluidNeoN/test_post_process`` pins the NeoN ``internal`` source; this
module pins the VoF solver's seam: it loads the declaration, steps it after ``write_output``,
puts the adapter's mesh on ``Context.mesh``, and the tables name its registry fields (``alpha1``,
not the on-disk ``alpha.water``). ``STATIONARY_DROPLET`` runs three steps with a write every
step, so the last time directory and the last CSV row describe the same state. The time-loop
order test runs ``execution_graph`` on stub models only.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pytest
from _helpers import run_solver
from _templates.meshes import simple_decomposition
from numpy.testing import assert_allclose

from neofoam.framework.context import Context
from neofoam.framework.model import ModelRuntime
from neofoam.framework.operations import Operation, SequentialOp
from neofoam.framework.types import OperationMetadata
from neofoam.solver.incompressibleVoFNeoN.incompressibleVoFNeoN import execution_graph
from neofoam.tooling.casebuild import CaseDir, Pipeline, copy, empty, patch

from ..incompressibleFluid.solved_case import read_table
from .vof_neon_cases import STATIONARY_DROPLET, solve_on_ranks

_CASES = Path(__file__).parent / "cases"

#: ``STATIONARY_DROPLET``: 8 mm x 8 mm x 0.2 mm in 40 x 40 x 1 cells.
_CELL_VOLUME = 8e-3 / 40 * 8e-3 / 40 * 2e-4

#: Three steps of the case's ``deltaT 2e-5``.
_END_TIME = "6e-05"

#: The ASCII round trip of ``writePrecision 12``, with two decades of headroom for a sum of
#: 1600 values.
_RTOL = 1e-9


def _solved_droplet(path: Path, declaration: Pipeline, ranks: int = 1) -> CaseDir:
    """The droplet with *declaration* on it, solved for three steps on *ranks* ranks."""
    case = (
        STATIONARY_DROPLET
        | patch("system/controlDict", endTime=_END_TIME, writeControl="timeStep", writeInterval=1)
        | declaration
        | simple_decomposition(ranks, {"n": f"({ranks} 1 1)"})
    ).build_at(path)
    if ranks > 1:
        solve_on_ranks("incompressibleVoFNeoN", case, ranks)
        return case
    return run_solver("incompressibleVoFNeoN", case).case


@pytest.fixture(scope="module", params=[1, 2], ids=["serial", "two_ranks"])
def droplet_with_tables(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> CaseDir:
    return _solved_droplet(
        tmp_path_factory.mktemp("postprocess") / "droplet",
        empty() | copy(_CASES / "postprocess_yaml", "."),
        request.param,
    )


# Each declared table: the written field it reduces and the reduction its last row holds.
TABLES: dict[str, tuple[str, Callable[[np.ndarray], float]]] = {
    "volume_alpha1": ("alpha.water", lambda alpha: alpha.sum() * _CELL_VOLUME),
    "max_mag_U": ("U", lambda velocity: np.linalg.norm(velocity, axis=1).max()),
}


@pytest.mark.parametrize("table", list(TABLES))
def test_a_declared_table_gets_one_row_per_time_step(
    table: str, droplet_with_tables: CaseDir
) -> None:
    header, rows = read_table(droplet_with_tables, table)

    assert header == ["time", table]
    assert_allclose(
        [float(row[0]) for row in rows], [2e-5, 4e-5, 6e-5], rtol=_RTOL, err_msg=f"{table} times"
    )


@pytest.mark.parametrize("table", list(TABLES))
def test_the_last_row_is_the_reduction_of_the_written_field(
    table: str, droplet_with_tables: CaseDir
) -> None:
    field_name, reduction = TABLES[table]
    written = droplet_with_tables.read_field(field_name, time=_END_TIME)

    _, rows = read_table(droplet_with_tables, table)

    assert_allclose(float(rows[-1][1]), reduction(written), rtol=_RTOL, err_msg=table)


def test_a_case_without_a_declaration_writes_no_post_processing(tmp_path: Path) -> None:
    case = _solved_droplet(tmp_path / "droplet", empty())

    assert not (case.path / "postProcessing").exists()


def _core_model(spec_name: str, op_names: list[str]) -> ModelRuntime:
    """A built core model as the graph step reads it: a spec name and named ops."""
    operations = [
        Operation(func=SequentialOp(lambda _ctx: None), metadata=OperationMetadata(op_name=name))
        for name in op_names
    ]
    return ModelRuntime(
        spec=SimpleNamespace(name=spec_name, _build_operations_for=lambda _rt: operations),
        name=spec_name,
        config=None,
    )


_CORE_MODELS = {
    "MULESNeoN": ["alpha_advection"],
    "PimpleVoFNeoN": ["rotate_old_times", "momentum", "continuity"],
    "solutionLoop": ["set_time_step", "increment_time"],
    "fieldWriter": ["write_output"],
    "postProcess": ["post_process"],
}


@pytest.mark.parametrize("frame", [["move_frame"], []], ids=["frame", "no_frame"])
def test_the_time_loop_of_a_fixed_step_moves_a_frame_before_alpha(frame: list[str]) -> None:
    core_models = [_core_model(name, ops) for name, ops in _CORE_MODELS.items()]
    optional_models = [_core_model("frameAcceleration", frame)] if frame else []
    solver = SimpleNamespace(
        state=SimpleNamespace(core_models=core_models, optional_models=optional_models)
    )

    builder, _ = execution_graph(solver, Context(fields={}, models={}))

    assert [op.operation_name for op in builder.operations["time_loop"].sub_operations] == [
        "report_courant_numbers",
        "set_time_step",
        "increment_time",
        "rotate_old_times",
        *frame,
        "alpha_advection",
        "momentum",
        "continuity",
        "write_output",
        "post_process",
    ]
