# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: a case's declared tables become ``postProcessing/<name>.csv``.

**Integration, real OpenFOAM.** The unit tests under ``test/postprocess`` pin the
package; this module pins the *seam* — that ``incompressibleFluid`` loads the
case's declaration, steps ``post_process`` last in the time loop, and that the
number in the CSV is the volume integral of the field as it was written.

Both front doors declare the same table (``cases/postprocess_yaml`` and
``cases/postprocess_script``), so covering the second one is a ``parametrize``
entry, not a second test body.

**The case.** :func:`solved_case.cavity`, shared with the ``test/postprocess`` e2e
modules, with a declaration copied over it.

**Actions.** ``cases/postprocess_action`` registers an action type from its
script that logs each call to ``actions.log``, so the log shows the solver
finalizing the action exactly once, after the last step.

**Parallel.** A decomposed run of the same case is
``test_post_process_parallel.py``; nothing here needs MPI.

**Tolerance.** The reference value is recomputed from the *written* ``0.003/p``,
so its error budget is the ASCII round-trip of that file — the case writes
``writePrecision 16``, leaving ~1e-16 relative, and ``_RTOL`` keeps several decades
of headroom over the sum of nine cell values.

**Cadence.** ``cases/postprocess_runtime`` declares a ``runTime`` policy of
0.002 on a ``deltaT`` of 0.001, and ``RunTimeWriteControl`` fires when the
current time has advanced a full interval past the last write — so on a six-step
run the rows land at 0.002, 0.004 and 0.006, and never at an odd step.

**Placement.** That ``post_process`` (and ``actions``, when the case declares
actions) is stepped *after* ``write_output`` is what
the CSV rows mean, and a solved case cannot show it (nothing mutates the fields
between the two). It is asserted on the built graph instead, case-free, with the
core models the graph step reads faked down to their spec name and op names.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import run as run_case
from _solver_cases import solve_fluid_case

from neofoam.framework.context import Context
from neofoam.framework.operations import Operation, SequentialOp
from neofoam.framework.types import OperationMetadata
from neofoam.solver.incompressibleFluid.incompressibleFluid import execution_graph
from neofoam.tooling.casebuild import copy

from .solved_case import cavity

_CASES = Path(__file__).parent / "cases"

#: ``CAVITY_3X3`` (``test/_templates/meshes.py``): 3x3x1 uniform cells in a
#: 0.1 x 0.1 x 0.01 m box, so every cell carries the same volume.
_CELL_VOLUME = 1e-4 / 9

#: See the module docstring: ASCII round-trip of ``writePrecision 16``.
_RTOL = 1e-10


#: Both front doors, declaring the same ``volume_p`` table.
_DECLARATIONS = pytest.mark.parametrize(
    "declaration",
    ["postprocess_yaml", "postprocess_script"],
    ids=["declared_in_yaml", "declared_in_a_script"],
)


@_DECLARATIONS
def test_a_declared_table_gets_one_row_per_time_step(declaration: str, tmp_path: Path) -> None:
    case = (cavity() | copy(_CASES / declaration, ".")).build_at(tmp_path / "cavity")

    solved = run_case(case, solve_fluid_case)

    table = solved.table("volume_p")
    assert list(table) == ["time", "volume_p"]
    assert table["time"] == pytest.approx(np.array([0.001, 0.002, 0.003]))


@_DECLARATIONS
def test_the_row_is_the_volume_integral_of_the_field_as_written(
    declaration: str, tmp_path: Path
) -> None:
    case = (cavity() | copy(_CASES / declaration, ".")).build_at(tmp_path / "cavity")

    solved = run_case(case, solve_fluid_case)

    assert solved.time == 0.003
    volume_integral = solved.p.sum() * _CELL_VOLUME
    assert solved.table("volume_p")["volume_p"][-1] == pytest.approx(volume_integral, rel=_RTOL)


def test_a_run_time_cadence_writes_only_on_its_own_interval(tmp_path: Path) -> None:
    six_steps = cavity(end_time=0.006) | copy(_CASES / "postprocess_runtime", ".")
    case = six_steps.build_at(tmp_path / "cavity")

    solved = run_case(case, solve_fluid_case)

    times = solved.table("volume_p_run_time")["time"]
    assert times == pytest.approx(np.array([0.002, 0.004, 0.006]))


def test_a_case_declaring_no_table_writes_no_output_directory(tmp_path: Path) -> None:
    case = cavity().build_at(tmp_path / "cavity")

    solved = run_case(case, solve_fluid_case)

    assert not (solved.case.path / "postProcessing").exists()


def test_a_declared_action_is_finalized_once_after_the_time_loop(tmp_path: Path) -> None:
    case = (cavity() | copy(_CASES / "postprocess_action", ".")).build_at(tmp_path / "cavity")

    run_case(case, solve_fluid_case)

    log = (case.path / "actions.log").read_text().splitlines()

    assert log == ["execute 0.001", "execute 0.002", "execute 0.003", "finalize"]


def _core_model(spec_name: str, op_names: list[str]) -> SimpleNamespace:
    """A built core model as the graph step reads it: a spec name and named ops."""
    operations = [
        Operation(func=SequentialOp(lambda _ctx: None), metadata=OperationMetadata(op_name=name))
        for name in op_names
    ]
    return SimpleNamespace(
        spec=SimpleNamespace(name=spec_name),
        operations=operations,
        _build_operations_for=lambda _self: operations,
    )


@pytest.mark.parametrize(
    "post_ops",
    [["post_process"], ["post_process", "actions"]],
    ids=["tables_only", "with_actions"],
)
def test_the_time_loop_ends_with_write_output_then_every_post_process_op(
    post_ops: list[str],
) -> None:
    state = SimpleNamespace(
        core_models=[
            _core_model("pimple", ["inner_loop", "momentum", "continuity"]),
            _core_model("solutionLoop", ["set_time_step", "increment_time"]),
            _core_model("fieldWriter", ["write_output"]),
            _core_model("postProcess", post_ops),
        ],
        optional_models=[],
    )
    ctx = Context(
        fields={},
        models={
            "viscosity": SimpleNamespace(operations=[]),
            "turbulence": SimpleNamespace(operations=[]),
        },
    )

    builder, _ = execution_graph(SimpleNamespace(state=state, coupling=None), ctx)

    time_loop = builder.operations["time_loop"]
    names = [op.operation_name for op in time_loop.sub_operations]
    assert names[-1 - len(post_ops) :] == ["write_output", *post_ops]
