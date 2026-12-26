# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A native coupling loop accelerated by preCICE's IQN-ILS, against Aitken.

Regions ``a`` and ``b`` exchange 40 values over one exchange, serially: ``a``
sends back what it receives (``f = d``), ``b`` answers ``d = J f + b``, whose
three modes of ``|eigenvalue| > 1`` make the plain iteration diverge. The
leader relaxes what ``b`` sends; the loop converges on ``d`` to 1e-8: ``a``'s last
value is the fixed point to ``CONVERGED`` 1e-7 of its peak (the change amplified by the
unstable modes, and a margin).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from framework.coupling.regions import (
    CoupledInstance,
    Outcomes,
    add_coupled,
    contexts,
    run,
    solve,
    value_model,
)

from neofoam.framework.context import Context
from neofoam.framework.coupling import CouplingNotConvergedWarning, Exchange
from neofoam.framework.coupling.config import CouplingLoopConfig
from neofoam.framework.coupling.loop._leader import CouplingOutcome
from neofoam.framework.execution_observer import observe

pytest.importorskip(
    "neofoam.precice_algorithms", reason="NeoFOAM built without NEOFOAM_WITH_PRECICE_ALGORITHMS"
)

SIZE = 40
CONVERGED = 1e-7
EXCHANGES = [Exchange("a-b", (("a", "p"), ("b", "p")))]


def _partner() -> tuple[Any, Any]:
    """``J`` and ``b`` of the spike's 40-value problem."""
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((SIZE, SIZE)))
    eigenvalues = np.r_[-2.5, -1.8, 1.5, 0.9, -0.7, rng.uniform(-0.3, 0.3, SIZE - 5)]
    return q @ np.diag(eigenvalues) @ q.T, rng.standard_normal(SIZE)


class _Region:
    """Sends ``answer(received)`` as ``sends``; receives ``receives``."""

    def __init__(self, sends: str, receives: str, answer: Any) -> None:
        self.sends, self.receives, self.answer = sends, receives, answer
        self.received = np.zeros(SIZE)
        self.value = np.zeros(SIZE)

    def solve(self, ctx: Context) -> None:
        self.value = self.answer(self.received)

    def receive(self, data: Any) -> None:
        self.received = np.asarray(getattr(data, self.receives), dtype=float)

    def instance(self) -> CoupledInstance:
        sends, receives = value_model(self.sends), value_model(self.receives)
        faces = np.column_stack([np.arange(SIZE), np.zeros(SIZE), np.zeros(SIZE)])
        return CoupledInstance(
            sends,
            receives,
            lambda: sends.model_validate({self.sends: self.value}),
            self.receive,
            faces,
        )


def _couple(acceleration: dict[str, Any]) -> tuple[CouplingOutcome, Any, Any]:
    """One time step of the loop with ``acceleration``: its outcome, ``a``'s last value and the
    fixed point."""
    jacobian, b = _partner()
    loop = CouplingLoopConfig.model_validate(
        {
            "name": "coupling",
            "scheme": "serial",
            "maxIterations": 60,
            "exchanges": [{"name": "a-b", "acceleration": acceleration}],
            "convergence": [{"type": "relative", "data": "d", "limit": 1.0e-8}],
        }
    ).coupling_loop()
    regions = contexts(["a", "b"], EXCHANGES, loops=[loop])
    tests = {
        "a": _Region("f", "d", lambda d: d),
        "b": _Region("d", "f", lambda f: jacobian @ f + b),
    }
    for name, ctx in regions.items():
        add_coupled(ctx, "p", tests[name].instance())
    outcomes = Outcomes()
    with observe(outcomes):
        run({name: (ctx, [solve("x", tests[name].solve)]) for name, ctx in regions.items()})
    (outcome,) = outcomes.of("b.coupling")
    return outcome, tests["a"].received, np.linalg.solve(np.eye(SIZE) - jacobian, b)


def test_iqn_ils_converges_a_native_loop_aitken_cannot_within_its_iterations() -> None:
    outcome, received, fixed_point = _couple({"type": "iqn-ils", "time-windows-reused": 2})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aitken, _received, _fixed_point = _couple({"type": "aitken", "relaxation": 0.1})

    assert outcome.converged and outcome.iterations == 18
    assert_close(received, fixed_point, CONVERGED, "a's last value, IQN-ILS")
    assert not aitken.converged and aitken.iterations == 60
    assert any(issubclass(warning.category, CouplingNotConvergedWarning) for warning in caught)
