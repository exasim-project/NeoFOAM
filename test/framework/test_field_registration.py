# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Solver and model field factories participate in the same initialization DAG."""

import pytest

from neofoam import Model, Solver
from neofoam.framework.initialization.execution import execute_initialization


@pytest.mark.parametrize("owner", [Solver, Model])
def test_fields_are_created_per_context(owner: type) -> None:
    spec = owner("transport")
    spec.fields.register("T", lambda _: object())

    first = execute_initialization([*spec.fields])
    second = execute_initialization([*spec.fields])

    assert first.fields["T"] is not second.fields["T"]


def test_model_field_depends_on_solver_field() -> None:
    solver = Solver("temperatureTransport")
    transport = Model("transport")
    solver.fields.register("T", lambda _: 300.0)
    transport.fields.register("phi", lambda work: work["fields.T"] / 2, depends_on=["fields.T"])

    # Supply the consumer first so only the DAG can establish the correct order.
    ctx = execute_initialization([*transport.fields, *solver.fields])

    assert ctx.fields == {"T": 300.0, "phi": 150.0}
