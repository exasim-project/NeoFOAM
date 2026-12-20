# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: a NeoN case's declared tables become ``postProcessing/<name>.csv``.

**Integration, real NeoN + OpenFOAM.** The unit tests under ``test/postprocess``
pin the package; this module pins the *NeoN* seam — that ``incompressibleFluidNeoN``
loads the case's declaration, that the ``internal`` source reads a NeoN volume
field (a host copy of its internal vector, not ``internalField()``), that the
cell geometry comes off the adapter's ``MeshAdapter`` on ``Context.mesh``, and
that the number in the CSV is the volume integral of the field as it was written.

**The case.** The ``lid_driven_cavity_20x20`` template under the ``casebuild`` pipeline, the same
cavity ``test_cavity_run.py`` runs: 20x20x1 uniform cells in a 0.1 m box, so
every cell carries the same volume. Three steps of 0.005 s with
``writeInterval 1`` so the last time directory and the last CSV row describe the
same state.

**Tolerance.** The reference value is recomputed from the *written* time
directory, so its error budget is the ASCII round-trip of those files — the case
writes ``writePrecision 16``, and ``_RTOL`` leaves several decades of headroom
over the sum of 400 cell values.

**Loop order.** That ``post_process`` is stepped *after* ``write_output`` is what
a CSV row would mean, and it is asserted on the built graph with the core models
the graph step reads faked down to their spec name and op names — case-free.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _cases.cpp import CASES
from _helpers import FPE_TRAP_OFF, run_solver

from neofoam.framework.context import Context
from neofoam.framework.model import ModelRuntime
from neofoam.framework.operations import Operation, SequentialOp
from neofoam.framework.types import OperationMetadata
from neofoam.solver.incompressibleFluidNeoN import config_classes
from neofoam.solver.incompressibleFluidNeoN.incompressibleFluidNeoN import execution_graph
from neofoam.tooling.casebuild import block_mesh, copy, patch

_CASES = Path(__file__).parent / "cases"

#: ``CAVITY_20X20`` in ``test/_templates/meshes.py``: 20x20x1 cells in a 0.1 m box, so
#: every cell is (0.1/20) x (0.1/20) x 0.1 m.
_CELL_VOLUME = 0.1 / 20 * 0.1 / 20 * 0.1

#: Three steps of the case's ``deltaT 0.005``.
_END_TIME = 0.015

#: See the module docstring: ASCII round-trip of ``writePrecision 16``.
_RTOL = 1e-10


#: The cavity solved for three steps, declaring the tables ``volume_p`` and ``volume_mag_U``.
_CAVITY = (
    CASES["setup_pimple"]
    | patch("system/controlDict", endTime=_END_TIME, writeInterval=1)
    | copy(_CASES / "postprocess_yaml", ".")
    | block_mesh()
)


def test_a_declared_table_gets_one_row_per_time_step(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    neon = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)

    table = neon.table("volume_p")
    assert list(table) == ["time", "volume_p"]
    assert table["time"] == pytest.approx(np.array([0.005, 0.01, 0.015]))


def test_the_scalar_row_is_the_volume_integral_of_p_as_written(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    neon = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)

    assert neon.time == _END_TIME
    volume_integral = neon.p.sum() * _CELL_VOLUME
    assert neon.table("volume_p")["volume_p"][-1] == pytest.approx(volume_integral, rel=_RTOL)


def test_the_vector_row_is_the_volume_integral_of_mag_U_as_written(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    neon = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)

    assert neon.time == _END_TIME
    volume_integral = np.linalg.norm(neon.U, axis=1).sum() * _CELL_VOLUME
    last = neon.table("volume_mag_U")["volume_mag_U"][-1]
    assert last == pytest.approx(volume_integral, rel=_RTOL)


def test_post_process_config_is_part_of_the_solver_schema() -> None:
    assert "PostProcessConfig" in {c.__name__ for c in config_classes()}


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


def test_the_time_loop_ends_with_write_output_then_post_process() -> None:
    state = SimpleNamespace(
        core_models=[
            _core_model(
                "Pimple",
                ["rotate_and_report", "inner_loop", "momentum", "continuity", "turbulence_correct"],
            ),
            _core_model("solutionLoop", ["set_time_step", "increment_time"]),
            _core_model("fieldWriter", ["write_output"]),
            _core_model("postProcess", ["post_process"]),
        ],
        optional_models=[],
    )

    builder, _ = execution_graph(SimpleNamespace(state=state), Context(fields={}, models={}))

    time_loop = builder.operations["time_loop"]
    assert [op.operation_name for op in time_loop.sub_operations][-2:] == [
        "write_output",
        "post_process",
    ]
