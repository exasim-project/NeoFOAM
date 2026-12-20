# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: a VoF case's declared table becomes ``postProcessing/<name>.csv``.

**Integration, real OpenFOAM.** ``test/postprocess`` pins the package and
``test/solver/incompressibleFluid/test_post_process.py`` pins the same seam for
the single-phase solver; this module pins it for ``incompressibleVoF`` — that
the solver loads the case's declaration, steps ``post_process`` last in its own
(solver-owned) time loop, and that the number in the CSV is the volume integral
of the phase fraction as it was written.

**The case.** The conftest's ``DAM_BREAK_BOX`` pipeline:
the interFoam damBreak physical properties and dictionaries of ``VOF_FOUR_CELL_CHANNEL`` on a
4x4x1 unit box
whose only patches are ``noSlip`` walls and one ``empty`` pair, plus a water
column filling the two left-hand cell columns. It is the smallest VoF case that
both *moves* and *conserves*: ``VOF_FOUR_CELL_CHANNEL`` is a through-flow (water
enters at the inlet) and its closed sibling ``CLOSED_BOX`` is one cell tall, where a horizontal
density step is exactly hydrostatic and nothing ever moves. Here the column
collapses to the right under gravity, while every boundary flux is zero — so
``volIntegrate(alpha.water)`` is a genuine mass-conservation check on a field
that is genuinely changing.

**Tolerances.** Two different budgets:

* the *drift* over the run is bounded by the alpha equation's own linear-solver
  tolerance, ``1e-8`` in ``system/fvSolution``'s ``alpha.water`` dicts, once
  per step for five steps — hence ``_CONSERVATION_RTOL`` of 1e-7. Measured drift
  on this case is 5.7e-10, two decades inside it.
* the *last row against a recomputation from disk* is limited only by the ASCII
  round-trip of the written field; the case writes
  ``writePrecision 17``, so ``_READBACK_RTOL`` of 1e-12 is loose by orders of
  magnitude and only covers the summation order.

The cell volume is a pre-written literal: a unit box cut into 4x4x1 cells, so
every cell holds exactly 1/16.

**Placement.** That ``post_process`` is stepped *after* ``write_output`` is what
the CSV rows mean, and a solved case cannot show it (nothing mutates the fields
between the two). It is asserted on the built graph instead, case-free, with the
core models the graph step reads faked down to their names and op names.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import run_solver

from neofoam.framework.context import Context
from neofoam.framework.operations import Operation, Operations, SequentialOp
from neofoam.framework.types import OperationMetadata
from neofoam.solver.incompressibleVoF.incompressibleVoF import execution_graph
from neofoam.tooling.casebuild import copy, patch

from .conftest import DAM_BREAK_BOX

_CASES = Path(__file__).parent / "cases"

#: ``DAM_BREAK_BOX``: a unit box cut into 4x4x1 cells.
_CELL_VOLUME = 1.0 / 16.0

#: Eight of the sixteen cells start full of water.
_INITIAL_WATER_VOLUME = 8 * _CELL_VOLUME

#: Five steps of 0.005 s: enough for the column to collapse across two cells.
_END_TIME = 0.025
_DELTA_T = 0.005

#: See the module docstring: the alpha solver's own 1e-8, once per step.
_CONSERVATION_RTOL = 1e-7

#: See the module docstring: ASCII round-trip of ``writePrecision 17``.
_READBACK_RTOL = 1e-12

#: The water column, which collapses for five steps.
_COLLAPSE = DAM_BREAK_BOX | patch("system/controlDict", endTime=_END_TIME, deltaT=_DELTA_T)

#: Declares the ``water_volume`` table.
_WATER_VOLUME = copy(_CASES / "postprocess_yaml", ".")


def test_a_declared_table_gets_one_row_per_time_step(tmp_path: Path) -> None:
    case = (_COLLAPSE | _WATER_VOLUME).build_at(tmp_path / "damBreakBox")

    solved = run_solver("incompressibleVoF", case)

    table = solved.table("water_volume")
    assert list(table) == ["time", "water_volume"]
    assert table["time"] == pytest.approx(np.array([0.005, 0.010, 0.015, 0.020, 0.025]))


def test_the_water_volume_is_conserved_over_the_run(tmp_path: Path) -> None:
    case = (_COLLAPSE | _WATER_VOLUME).build_at(tmp_path / "damBreakBox")

    solved = run_solver("incompressibleVoF", case)

    volume = solved.table("water_volume")["water_volume"]
    conserved = np.full(5, _INITIAL_WATER_VOLUME)
    assert volume == pytest.approx(conserved, rel=_CONSERVATION_RTOL, abs=0)


def test_the_last_row_is_the_volume_integral_of_the_field_as_written(tmp_path: Path) -> None:
    case = (_COLLAPSE | _WATER_VOLUME).build_at(tmp_path / "damBreakBox")

    solved = run_solver("incompressibleVoF", case)

    assert solved.time == _END_TIME
    volume_integral = solved["alpha.water"].sum() * _CELL_VOLUME
    last = solved.table("water_volume")["water_volume"][-1]
    assert last == pytest.approx(volume_integral, rel=_READBACK_RTOL, abs=0)


def test_a_case_declaring_no_table_writes_no_output_directory(tmp_path: Path) -> None:
    case = _COLLAPSE.build_at(tmp_path / "damBreakBox")

    solved = run_solver("incompressibleVoF", case)

    assert not (solved.case.path / "postProcessing").exists()


def _operation(name: str) -> Operation:
    return Operation(func=SequentialOp(lambda _ctx: None), metadata=OperationMetadata(op_name=name))


def _core_runtime(spec_name: str, op_names: list[str]) -> SimpleNamespace:
    """An instantiated core model as the graph step reads it (``ModelRuntime``)."""
    return SimpleNamespace(
        spec=SimpleNamespace(name=spec_name),
        name=f"{spec_name}_main",
        operations=[_operation(op_name) for op_name in op_names],
    )


def test_the_time_loop_ends_with_write_output_then_post_process() -> None:
    state = SimpleNamespace(
        core_models=[
            _core_runtime("MULES", ["alpha_advection"]),
            _core_runtime("Pimple", ["inner_loop", "mesh_update", "momentum", "continuity"]),
            _core_runtime("postProcess", ["post_process"]),
        ],
        optional_models=[],
    )
    solver = SimpleNamespace(
        state=state,
        operations=Operations(
            [
                _operation(name)
                for name in (
                    "set_time_step",
                    "increment_time",
                    "turbulence_correction",
                    "write_output",
                )
            ]
        ),
    )

    builder, _ = execution_graph(solver, Context(fields={}, models={}))

    time_loop = builder.operations["time_loop"]
    assert [op.operation_name for op in time_loop.sub_operations][-2:] == [
        "write_output",
        "post_process",
    ]
