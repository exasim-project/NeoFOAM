# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""IQN-ILS through ``neofoam.precice_algorithms``: preCICE's own unit-test values and two
fixed-point problems that diverge without acceleration.

A time step is iterated the way a coupling loop does it: iteration 1 takes what
the partner sent last, every later one what it sends back for the value last
delivered, until two deliveries agree to 1e-8; then ``converged`` closes the time
step.

Tolerances, fractions of the expected peak: a relaxation is a few operations per value
(``ROUND_OFF``); preCICE's unit-test values after a quasi-Newton step, a least-squares
solve, are given to about 15 digits (``QUASI_NEWTON``); IQN-ILS solves the affine toy
problem exactly once it has its columns, so the delivered value is its fixed point to the
round-off of that solve (``EXACT_FIXED_POINT``); the random 40-value problem converges to
the loop's 1e-8 (``CONVERGED``).
"""

from typing import Any, Callable

import numpy as np
import pytest
from _compare import assert_close
from pydantic import TypeAdapter

from neofoam.framework.coupling import (
    AitkenRelaxation,
    CouplingAcceleration,
    IQNILSAcceleration,
)
from neofoam.framework.coupling.config import AccelerationConfig

precice_algorithms = pytest.importorskip(
    "neofoam.precice_algorithms", reason="NeoFOAM built without NEOFOAM_WITH_PRECICE_ALGORITHMS"
)

ROUND_OFF = 1e-14
QUASI_NEWTON = 1e-12
EXACT_FIXED_POINT = 1e-10
CONVERGED = 1e-8


def _solve(
    acceleration: CouplingAcceleration,
    partner: Callable[[Any, int], Any],
    size: int,
    time_steps: int,
) -> tuple[list[int], Any]:
    """Evaluations of ``partner(d, step)`` per time step until convergence, and the last value."""
    # as the leader iterates: iteration 1 takes what the partner sent last (zeros at first),
    # every later one what it sent back for the value last delivered
    sent = np.zeros(size)
    iterations = []
    for step in range(time_steps):
        delivered = acceleration([{"d": sent}], 1)[0]["d"]
        for iteration in range(2, 200):
            sent = partner(delivered, step)
            relaxed = acceleration([{"d": sent}], iteration)[0]["d"]
            change = np.linalg.norm(relaxed - delivered)
            delivered = relaxed
            if change <= 1e-8 * np.linalg.norm(relaxed):
                break
        iterations.append(iteration - 1)
        sent = partner(delivered, step)
        acceleration.converged([{"d": sent}])
    return iterations, delivered


def _iqn(**options: Any) -> Any:
    """preCICE's IQN-ILS on two data of 4 values, as its unit tests configure it."""
    defaults: dict[str, Any] = {
        "sizes": [4, 4],
        "primary": [True, True],
        "initial_relaxation": 0.01,
        "enforce_initial_relaxation": False,
        "max_used_iterations": 50,
        "time_windows_reused": 6,
        "filter": "QR1",
        "filter_limit": 1e-10,
        "preconditioner": "constant",
        "freeze_after": -1,
        "update_on_threshold": True,
    }
    return precice_algorithms.IQNILS(**{**defaults, **options})


@pytest.mark.parametrize(
    ("options", "displacements", "forces"),
    [
        # AccelerationSerialTest.cpp, testVIQNPPWithoutSubsteps
        (
            {},
            [
                -5.63401340929692295845e-01,
                6.10309919173607440257e-01,
                1.78402117927690717636e00,
                2.95773243938020513610e00,
            ],  # fmt: skip
            8.28025852497733944046e-02,
        ),
        # testILSQR1WithSecondaryData: the forces are secondary data
        (
            {
                "primary": [True, False],
                "filter_limit": 1e-3,
                "preconditioner": "residual-sum",
                "update_on_threshold": False,
            },  # fmt: skip
            [-0.565217391304349, 0.608695652173912, 1.78260869565217, 2.95652173913043],
            0.0827826086956522,
        ),
        # the same with a constant preconditioner: a factor per primary data only (one here),
        # and a single primary data's factor cancels in the least-squares step
        (
            {"primary": [True, False], "filter_limit": 1e-3, "preconditioner": "constant"},
            [-0.565217391304349, 0.608695652173912, 1.78260869565217, 2.95652173913043],
            0.0827826086956522,
        ),
    ],
    ids=["two-primary", "secondary-forces", "secondary-forces-constant"],
)
def test_iqn_ils_gives_the_values_of_precices_unit_tests(
    options: dict[str, Any], displacements: list[float], forces: float
) -> None:
    iqn = _iqn(**options)
    initial = [np.ones(4), np.full(4, 0.2)]
    iqn.initialize(initial)

    relaxed = iqn.accelerate(initial, [np.array([1.0, 2.0, 3.0, 4.0]), np.full(4, 0.1)])
    assert_close(relaxed[0], np.array([1.0, 1.01, 1.02, 1.03]), ROUND_OFF, "relaxed displacements")
    assert_close(relaxed[1], np.full(4, 0.199), ROUND_OFF, "relaxed forces")

    # preCICE's test keeps the previous iteration: a quasi-Newton step from both
    updated = iqn.accelerate(initial, [np.full(4, 10.0), relaxed[1]])
    assert_close(updated[0], np.array(displacements), QUASI_NEWTON, f"displacements, {options}")
    assert_close(updated[1], np.full(4, forces), QUASI_NEWTON, f"forces, {options}")


def test_iqn_ils_stabilises_a_partner_that_diverges_alone() -> None:
    # the spike's toy: per value d -> 1.35 (1 + x - d) + 0.1, factor -1.35, d = 0.61702 at x = 0;
    # preCICE coupling two participants took 4, 1 and 1 iterations; it measures the partner's
    # answer against what it took in, which agrees one evaluation after two deliveries do
    x = np.linspace(0.0, 1.0, 20)
    acceleration = IQNILSAcceleration(time_windows_reused=2)

    iterations, delivered = _solve(
        acceleration, lambda d, _step: 1.35 * (1.0 + x - d) + 0.1, size=20, time_steps=3
    )

    assert iterations == [3, 1, 1]
    fixed_point = (1.35 * (1.0 + x) + 0.1) / 2.35
    assert_close(delivered, fixed_point, EXACT_FIXED_POINT, "the toy's fixed point")
    assert delivered[0] == pytest.approx(0.61702, abs=1e-5)


def _unstable_partner() -> tuple[Callable[[Any, int], Any], Any]:
    """The spike's 40 values: d -> J d + b (1 + 0.05 step), three modes of |eigenvalue| > 1."""
    rng = np.random.default_rng(0)
    size = 40
    q, _ = np.linalg.qr(rng.standard_normal((size, size)))
    eigenvalues = np.r_[-2.5, -1.8, 1.5, 0.9, -0.7, rng.uniform(-0.3, 0.3, size - 5)]
    jacobian = q @ np.diag(eigenvalues) @ q.T
    b = rng.standard_normal(size)
    solution = np.linalg.solve(np.eye(size) - jacobian, b * 1.15)
    return (lambda d, step: jacobian @ d + b * (1.0 + 0.05 * step)), solution


def test_iqn_ils_reuses_past_time_steps_where_aitken_stalls() -> None:
    partner, solution = _unstable_partner()

    iqn_iterations, delivered = _solve(
        IQNILSAcceleration(time_windows_reused=2), partner, size=40, time_steps=4
    )
    aitken_iterations, _ = _solve(AitkenRelaxation(relaxation=0.1), partner, size=40, time_steps=4)

    # the spike's native port took 17, 3, 3, 3: preCICE takes a quasi-Newton step with the past
    # time steps' columns right after the first evaluation of a time step
    assert iqn_iterations == [17, 2, 2, 2]
    assert_close(delivered, solution, CONVERGED, "the 40-value problem's solution")
    # no single factor suits the modes -2.5 (needs 0 < w < 4/7) and 1.5 (needs w < 0): Aitken
    # takes 155, 134, 143, 152; such counts follow round-off, so only the ratio is pinned
    assert sum(iqn_iterations) * 10 < sum(aitken_iterations)


def test_iqn_ils_takes_a_quasi_newton_step_in_a_time_steps_second_iteration() -> None:
    # accelerating what a time step starts from added a column of the step before, and the
    # second iteration got its first one's data back: a wasted pass
    partner, _solution = _unstable_partner()
    acceleration = IQNILSAcceleration(time_windows_reused=2)
    _iterations, delivered = _solve(acceleration, partner, size=40, time_steps=1)
    start = partner(delivered, 0)
    solution = np.linalg.solve(np.eye(40) - _jacobian(partner), partner(np.zeros(40), 1))

    first = acceleration([{"d": start}], 1)[0]["d"]
    second = acceleration([{"d": partner(first, 1)}], 2)[0]["d"]

    assert np.linalg.norm(second - solution) < 1e-3 * np.linalg.norm(first - solution)
    np.testing.assert_array_equal(first, start)


def _jacobian(partner: Callable[[Any, int], Any]) -> Any:
    """The Jacobian of the affine ``partner``, column by column."""
    zero = partner(np.zeros(40), 0)
    return np.column_stack([partner(column, 0) - zero for column in np.eye(40)])


def test_iqn_ils_takes_precices_xml_options() -> None:
    acceleration = TypeAdapter(AccelerationConfig).validate_python(
        {
            "type": "iqn-ils",
            "initial-relaxation": 0.5,
            "max-used-iterations": 10,
            "time-windows-reused": 2,
            "filter": {"type": "QR2", "limit": 1e-3},
            "preconditioner": {"type": "residual-sum", "freeze-after": 5},
            "data": ["T"],
        }
    )

    assert isinstance(acceleration, IQNILSAcceleration)
    assert (acceleration.initial_relaxation, acceleration.max_used_iterations) == (0.5, 10)
    assert (acceleration.filter.type, acceleration.preconditioner.freeze_after) == ("QR2", 5)


def test_iqn_ils_relaxes_secondary_data_with_the_primary() -> None:
    acceleration = IQNILSAcceleration(initial_relaxation=0.5, data=["T"])
    acceleration([{"T": np.zeros(2), "q": np.zeros(3)}], 1)

    relaxed = acceleration([{"T": np.full(2, 2.0), "q": np.full(3, 4.0)}], 2)[0]

    assert_close(relaxed["T"], np.ones(2), ROUND_OFF, "relaxed primary T")
    assert_close(relaxed["q"], np.full(3, 2.0), ROUND_OFF, "relaxed secondary q")


def test_iqn_ils_names_primary_data_no_stream_sends() -> None:
    acceleration = IQNILSAcceleration(data=["p"])

    with pytest.raises(ValueError, match=r"none of its data \['p'\] is sent .* \['T'\]"):
        acceleration([{"T": np.zeros(2)}], 1)


def test_iqn_ils_needs_converged_between_time_steps() -> None:
    acceleration = IQNILSAcceleration()
    acceleration([{"T": np.zeros(2)}], 1)
    acceleration([{"T": np.ones(2)}], 2)

    with pytest.raises(RuntimeError, match="before converged"):
        acceleration([{"T": np.ones(2)}], 1)
