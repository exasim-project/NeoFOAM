# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The iteration state of the NeoN fluid: the fields a repeated coupling pass starts from.

A pass of the PIMPLE loop changes ``U``, ``p`` and ``phi``, with the Boussinesq model
also ``p_rgh`` and ``rhok``, which the momentum predictor reads before the pass updates
it from ``T``. ``T`` is not restored: every pass solves it again, and its equation
relaxation must relax against the previous coupling iterate (``test_buoyant_cht_relaxed``).
The other fields of the context are set anew within a pass (``alphat`` from ``nut``),
stay constant (``gh``, ``ghf``) or are handed between the pass's operations (``UEqn``,
``grad_u``, ``prev_p``, ``prev_p_rgh``). numpy arrays stand in for the NeoN fields and
a laminar model for the turbulence, which declares no state: the test is which fields
come back; the NeoN copy and the turbulence model's state are tested in
``test/solver/test_neon_runtime.py``.
"""

import numpy as np
import pytest

from neofoam.framework.context import Context
from neofoam.framework.coupling import IterationState
from neofoam.solver.incompressibleFluidNeoN.incompressibleFluidNeoN import (
    _declare_iteration_state,
)


class _Laminar:
    """A turbulence model whose ``correct`` changes nothing."""

    def state_fields(self) -> tuple[str, ...]:
        return ()


@pytest.mark.parametrize(
    ("fields", "restored"),
    [
        pytest.param(
            ["U", "p", "phi", "UEqn", "prev_p", "grad_u"], ["U", "p", "phi"], id="isothermal"
        ),
        pytest.param(
            [
                "U",
                "p",
                "phi",
                "p_rgh",
                "T",
                "alphat",
                "rhok",
                "gh",
                "ghf",
                "UEqn",
                "prev_p_rgh",
                "grad_u",
            ],
            ["U", "p", "p_rgh", "phi", "rhok"],
            id="boussinesq",
        ),
    ],
)
def test_neon_fluid_iteration_state_restores_what_a_pass_changes_and_reads(
    fields: list[str], restored: list[str]
) -> None:
    values = {name: np.zeros(1) for name in fields}
    state = IterationState()
    _declare_iteration_state(state, Context(fields=values, models={"turbulence": _Laminar()}))
    snapshot = state.snapshot(values)
    for value in values.values():
        value += 1.0

    snapshot.restore(values)

    assert sorted(name for name, value in values.items() if value[0] == 0.0) == restored
