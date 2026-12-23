# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A region that accumulates in place repeats its coupling passes from the declared state.

Region ``a`` adds what it receives to its field ``x`` in place (a history
variable); ``b`` sends ``1`` and solves nothing. Without a declared state every
pass adds again and ``x`` ends at the number of passes; restored before every
repeated pass, it ends at one pass's result. ``never`` converges, so every run
takes exactly ``max_iterations`` passes, the last one final.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from framework.coupling.regions import (
    CoupledInstance,
    add_coupled,
    contexts,
    fixed,
    never,
    run,
    solve,
)

from neofoam.framework.context import Context
from neofoam.framework.coupling import (
    CouplingNotConvergedWarning,
    Exchange,
    IterationState,
    coupling,
)

EXCHANGES = [Exchange("a-b", (("a", "p"), ("b", "p")))]
PASSES = 4


def _accumulating(ctx: Context, received: list[float]) -> CoupledInstance:
    """Sends ``ctx.fields["x"]``, keeps what it receives in ``received``."""
    instance = fixed()
    return CoupledInstance(
        instance.sends,
        instance.receives,
        lambda: instance.sends.model_validate({"v": ctx.fields["x"]}),  # type: ignore[union-attr]
        lambda data: received.__setitem__(0, float(data.v[0])),
        instance.coordinates,
    )


def _nothing(state: IterationState, ctx: Context) -> None:
    """Declare no state."""
    pass


def _by_name(state: IterationState, ctx: Context) -> None:
    """Declare ``x`` by its name in ``ctx.fields``."""
    state.declare("x")


def _explicit(state: IterationState, ctx: Context) -> None:
    """Declare ``x``'s object explicitly."""
    state.declare(x=ctx.fields["x"])


@pytest.mark.filterwarnings("ignore", category=CouplingNotConvergedWarning)
@pytest.mark.parametrize("scheme", ["serial", "parallel"])
@pytest.mark.parametrize(
    "declare, expected",
    [
        pytest.param(_nothing, float(PASSES), id="nothing declared: every pass adds"),
        pytest.param(_by_name, 1.0, id="x by name"),
        pytest.param(_explicit, 1.0, id="x as object"),
    ],
)
def test_a_region_repeats_its_passes_from_its_declared_state(
    declare: Callable[[IterationState, Context], None], expected: float, scheme: Any
) -> None:
    regions = contexts(
        ["a", "b"], EXCHANGES, scheme=scheme, convergence=[never], max_iterations=PASSES
    )
    a, b = regions["a"], regions["b"]
    a.fields["x"] = x = np.zeros(1)
    received = [1.0]

    def accumulate(ctx: Context) -> None:
        ctx.fields["x"] += received[0]

    add_coupled(a, "p", _accumulating(a, received))
    add_coupled(b, "p", fixed(1.0))
    declare(coupling(a).iteration_state, a)

    run({"a": (a, [solve("x", accumulate)]), "b": (b, [solve("x", lambda ctx: None)])})

    assert a.fields["x"] is x
    np.testing.assert_array_equal(x, [expected], err_msg=f"x of region a, {scheme}")
