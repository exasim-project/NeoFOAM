# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The relaxations of a coupling, each on a few hand-checked values.

The relaxations are fed the fixed-point iteration ``x -> 0.5 * x + 1`` (fixed
point 2), the way a coupling feeds them: what the partner sends back for the
value last delivered. Aitken's factor is exact for a linear map of one value, so
its second relaxed iteration lands on the fixed point. Values compare through
``assert_close`` in units of the expected peak: the constant relaxation only adds
and scales O(1) values (``ROUND_OFF`` 1e-15), Aitken's factor divides residual
differences, which amplifies round-off (``AITKEN`` 1e-12). The first data of a
time step passes unchanged, so it compares exactly.
"""

import numpy as np
import pytest
from _compare import assert_close

from neofoam.framework.coupling import (
    AitkenRelaxation,
    ConstantRelaxation,
)

ROUND_OFF = 1e-15
AITKEN = 1e-12


def _iterations(relaxation: ConstantRelaxation, count: int, slope: float = 0.5) -> list[float]:
    """The values delivered in ``count`` iterations of one time step of ``x -> slope * x + 1``."""
    delivered = [float(relaxation([{"x": np.zeros(1)}], 1)[0]["x"][0])]
    for iteration in range(2, count + 1):
        sent_back = slope * delivered[-1] + 1.0
        delivered.append(float(relaxation([{"x": np.full(1, sent_back)}], iteration)[0]["x"][0]))
    return delivered


def test_constant_relaxation_moves_by_the_factor() -> None:
    delivered = _iterations(ConstantRelaxation(relaxation=0.5), 3)

    assert_close(np.array(delivered), np.array([0.0, 0.5, 0.875]), ROUND_OFF, "omega 0.5")


def test_aitken_relaxation_reaches_the_fixed_point_of_a_linear_map() -> None:
    delivered = _iterations(AitkenRelaxation(relaxation=0.5), 3)

    assert_close(np.array(delivered), np.array([0.0, 0.5, 2.0]), AITKEN, "Aitken")


def test_aitken_relaxation_restarts_from_initial_each_time_step() -> None:
    relaxation = AitkenRelaxation(relaxation=0.5)
    _iterations(relaxation, 3)

    first_iteration = relaxation([{"x": np.full(1, 4.0)}], 1)[0]["x"]

    np.testing.assert_array_equal(first_iteration, [4.0], err_msg="unchanged, no 2 kept")


def test_aitken_relaxation_relaxes_each_time_step_as_the_first() -> None:
    """A residual of the time step before would scale iteration 2 by -6 instead of 0.5."""
    relaxation = AitkenRelaxation(relaxation=0.5)
    _iterations(relaxation, 3)

    delivered = _iterations(relaxation, 3)

    assert_close(np.array(delivered), np.array([0.0, 0.5, 2.0]), AITKEN, "time step 2")


def test_aitken_relaxation_keeps_its_factor_within_max_relaxation() -> None:
    """For x -> x/4 + 1 Aitken's factor is 4/3; capped at 1 the third value is 0.5 + 0.625."""
    relaxation = AitkenRelaxation(relaxation=0.5, max_relaxation=1.0)

    delivered = _iterations(relaxation, 3, slope=0.25)

    assert_close(np.array(delivered), np.array([0.0, 0.5, 1.125]), AITKEN, "omega 1")


@pytest.mark.parametrize(
    "relaxation",
    [ConstantRelaxation(relaxation=0.5), AitkenRelaxation(relaxation=0.5)],
    ids=["constant", "aitken"],
)
def test_relaxation_passes_the_first_data_of_every_time_step_unchanged(
    relaxation: ConstantRelaxation,
) -> None:
    _iterations(relaxation, 3)

    first_iteration = relaxation([{"x": np.full(1, 7.0)}], 1)[0]["x"]

    np.testing.assert_array_equal(first_iteration, [7.0], err_msg=type(relaxation).__name__)


def test_aitken_relaxation_restarts_after_a_round_off_residual() -> None:
    relaxation = AitkenRelaxation(relaxation=0.5)
    relaxation([{"x": np.full(1, 2.0)}], 1)
    relaxation([{"x": np.full(1, 2.0)}], 2)

    relaxed = relaxation([{"x": np.full(1, 4.0)}], 3)[0]["x"]

    assert_close(np.array(relaxed), np.array([3.0]), AITKEN, "2 + 0.5 * (4 - 2)")


def test_relaxation_keeps_the_names_and_shapes_of_the_data() -> None:
    sent = [{"T_sink": np.zeros(2), "h": np.ones(2)}, {"T_sink": np.full(2, 3.0)}]

    relaxed = ConstantRelaxation(relaxation=0.5)(sent, 1)

    assert [{name: values.tolist() for name, values in data.items()} for data in relaxed] == [
        {"T_sink": [0.0, 0.0], "h": [1.0, 1.0]},
        {"T_sink": [3.0, 3.0]},
    ]
