# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""One IQN-ILS over two interfaces of a native loop, against an acceleration per interface.

Regions ``a``, ``b`` and ``c`` step in this order, serially, over the exchanges
``a-b`` and ``b-c``, 3 values each. ``a`` and ``c`` send back what they receive;
``b`` answers both from both: ``(r, s) = J (u, w) + b``. The leader relaxes what
steps later than its receiver: ``r`` (``b`` to ``a``) and ``w`` (``c`` to ``b``),
an affine fixed-point map of ``n = 6`` values, ``J`` with a dense eigenbasis, so
each interface's residual depends on the other's data. Its spectral radius 0.95
lets the plain iteration converge, slowly; the loop converges on ``r`` and ``w`` to
a relative 1e-8.

IQN-ILS on all 6 values solves an affine map exactly once its least-squares system
spans the 6 directions: at most ``n + 1`` evaluations after the first, plus the
loop's final pass (9). One IQN-ILS per interface sees 3 values each and fits the
other interface's influence, which changes as that one is accelerated, into its
own Jacobian: it does worse than none. Aitken per interface fits one mode each and
is no better. The iteration counts are this problem's, measured (final pass
included). Parallel, every stream is carried, ``u`` and ``s`` too (``n = 12``),
and the plain iteration, a Jacobi one, does not converge in 400 iterations. The
converged data of every run is the fixed point to ``FIXED_POINT`` 1e-6 of its peak: the
1e-8 relative change, amplified by up to ``1 / (1 - 0.95) = 20``, and a margin.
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
from neofoam.framework.coupling import Exchange
from neofoam.framework.coupling.config import CouplingLoopConfig
from neofoam.framework.execution_observer import observe

pytest.importorskip(
    "neofoam.precice_algorithms", reason="NeoFOAM built without NEOFOAM_WITH_PRECICE_ALGORITHMS"
)

SIZE = 3
FIXED_POINT = 1e-6
EXCHANGES = [
    Exchange("a-b", (("a", "p"), ("b", "pa"))),
    Exchange("b-c", (("b", "pc"), ("c", "p"))),
]
IQN = {"type": "iqn-ils", "initial-relaxation": 0.5, "time-windows-reused": 0}
AITKEN = {"type": "aitken", "relaxation": 0.5}


def _map() -> tuple[Any, Any]:
    """``J`` and ``b`` of ``(r, s) = J (u, w) + b``, spectral radius 0.95."""
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((2 * SIZE, 2 * SIZE)))
    eigenvalues = np.array([0.95, -0.9, 0.8, 0.6, -0.5, 0.3])
    return q @ np.diag(eigenvalues) @ q.T, rng.standard_normal(2 * SIZE)


def _faces() -> Any:
    return np.column_stack([np.arange(SIZE), np.zeros(SIZE), np.zeros(SIZE)])


class _Mirror:
    """Sends back as ``sends`` what it received as ``receives``."""

    def __init__(self, sends: str, receives: str) -> None:
        self.sends, self.receives = sends, receives
        self.received = np.zeros(SIZE)

    def receive(self, data: Any) -> None:
        self.received = np.asarray(getattr(data, self.receives), dtype=float)

    def add(self, ctx: Context) -> None:
        sends, receives = value_model(self.sends), value_model(self.receives)
        instance = CoupledInstance(
            sends,
            receives,
            lambda: sends.model_validate({self.sends: self.received}),
            self.receive,
            _faces(),
        )
        add_coupled(ctx, "p", instance)


class _Middle:
    """Region ``b``: ``r`` to ``a`` and ``s`` to ``c`` from ``u`` and ``w``."""

    def __init__(self, jacobian: Any, b: Any) -> None:
        self.jacobian, self.b = jacobian, b
        self.received = {"u": np.zeros(SIZE), "w": np.zeros(SIZE)}
        self.answer = np.zeros(2 * SIZE)

    def solve(self, ctx: Context) -> None:
        self.answer = self.jacobian @ np.r_[self.received["u"], self.received["w"]] + self.b

    def add(self, ctx: Context) -> None:
        for port, sends, receives, part in (("pa", "r", "u", 0), ("pc", "s", "w", 1)):
            sent, taken = value_model(sends), value_model(receives)
            instance = CoupledInstance(
                sent,
                taken,
                lambda sent=sent, sends=sends, part=part: sent.model_validate(
                    {sends: self.answer[part * SIZE : (part + 1) * SIZE]}
                ),
                lambda data, receives=receives: self._receive(receives, data),
                _faces(),
            )
            add_coupled(ctx, port, instance)

    def _receive(self, name: str, data: Any) -> None:
        self.received[name] = np.asarray(getattr(data, name), dtype=float)


def _couple(loop_entry: dict[str, Any]) -> tuple[int, Any]:
    """One time step of the loop ``loop_entry`` adds to: its iterations, ``(u, w)`` at its end."""
    jacobian, b = _map()
    loop = CouplingLoopConfig.model_validate(
        {
            "name": "coupling",
            "scheme": "serial",
            "maxIterations": 400,
            "exchanges": ["a-b", "b-c"],
            "convergence": [
                {"type": "relative", "data": name, "limit": 1.0e-8} for name in ("r", "w")
            ],
            **loop_entry,
        }
    ).coupling_loop()
    regions = contexts(["a", "b", "c"], EXCHANGES, loops=[loop])
    a, middle, c = _Mirror("u", "r"), _Middle(jacobian, b), _Mirror("w", "s")
    a.add(regions["a"])
    middle.add(regions["b"])
    c.add(regions["c"])
    outcomes = Outcomes()
    with observe(outcomes), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # preCICE warns of nothing here; Aitken may not converge
        run(
            {
                "a": (regions["a"], [solve("x", lambda ctx: None)]),
                "b": (regions["b"], [solve("x", middle.solve)]),
                "c": (regions["c"], [solve("x", lambda ctx: None)]),
            }
        )
    (outcome,) = outcomes.of("c.coupling")
    assert outcome.converged, f"{loop_entry}: not converged in {outcome.iterations} iterations"
    return outcome.iterations, np.r_[a.received, c.received]


def _fixed_point() -> Any:
    """``(r, w)`` with ``(r, w) = J (r, w) + b``: ``a`` and ``c`` mirror."""
    jacobian, b = _map()
    return np.linalg.solve(np.eye(2 * SIZE) - jacobian, b)


@pytest.mark.parametrize(
    ("loop_entry", "iterations"),
    [
        ({}, 304),
        (
            {
                "exchanges": [
                    {"name": "a-b", "acceleration": AITKEN},
                    {"name": "b-c", "acceleration": AITKEN},
                ]
            },
            339,
        ),
        (
            {
                "exchanges": [
                    {"name": "a-b", "acceleration": IQN},
                    {"name": "b-c", "acceleration": IQN},
                ]
            },
            385,
        ),
        ({"acceleration": IQN}, 9),
        ({"scheme": "parallel", "acceleration": IQN}, 15),
    ],
    ids=[
        "none",
        "aitken-per-exchange",
        "iqn-ils-per-exchange",
        "iqn-ils-joint",
        "parallel-iqn-ils-joint",
    ],
)
def test_iqn_ils_joint_converges_two_interfaces_in_fewest_iterations(
    loop_entry: dict[str, Any], iterations: int
) -> None:
    taken, converged = _couple(loop_entry)

    assert taken == iterations
    assert_close(converged, _fixed_point(), FIXED_POINT, f"{loop_entry}")


@pytest.mark.parametrize(("scheme", "carried"), [("serial", 2 * SIZE), ("parallel", 4 * SIZE)])
def test_iqn_ils_joint_needs_at_most_n_plus_one_evaluations_on_a_linear_map(
    scheme: str, carried: int
) -> None:
    taken, _converged = _couple({"scheme": scheme, "acceleration": IQN})

    # the first evaluation, n + 1 quasi-Newton steps at most, the final pass
    assert taken <= 1 + (carried + 1) + 1
