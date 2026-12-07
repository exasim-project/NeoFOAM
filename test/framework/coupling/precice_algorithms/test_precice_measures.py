# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""preCICE's convergence measures through ``neofoam.precice_algorithms``, on hand-computed changes.

``T`` changes from ``(0, 0)`` to ``(3, 4)`` (by 5), then to ``(3, 4.5)`` (by 0.5,
relative to ``|(3, 4.5)| = 5.408``: 0.0925). The residual is one norm and a division:
``ROUND_OFF`` of its value.
"""

from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from pydantic import TypeAdapter

from neofoam.framework.coupling import (
    AbsoluteConvergence,
    AbsoluteOrRelativeConvergence,
    CouplingConvergence,
    RelativeConvergence,
    ResidualRelativeConvergence,
    StreamChange,
)
from neofoam.framework.coupling.config import ConvergenceConfig

precice_algorithms = pytest.importorskip(
    "neofoam.precice_algorithms", reason="NeoFOAM built without NEOFOAM_WITH_PRECICE_ALGORITHMS"
)

ROUND_OFF = 1e-14
FIRST = [StreamChange({"T": np.zeros(2)}, {"T": np.array([3.0, 4.0])})]
SECOND = [StreamChange({"T": np.array([3.0, 4.0])}, {"T": np.array([3.0, 4.5])})]


@pytest.mark.parametrize(
    ("measure", "first", "second"),
    [
        (AbsoluteConvergence(data="T", limit=5.0), True, True),
        (AbsoluteConvergence(data="T", limit=4.9), False, True),
        (AbsoluteConvergence(data="T", limit=0.4), False, False),
        (AbsoluteOrRelativeConvergence(data="T", abs_limit=0.6, rel_limit=0.01), False, True),
        (AbsoluteOrRelativeConvergence(data="T", abs_limit=0.4, rel_limit=0.1), False, True),
        (AbsoluteOrRelativeConvergence(data="T", abs_limit=0.4, rel_limit=0.09), False, False),
        # relative to the first change of the time step: 5 / 5, then 0.5 / 5
        (ResidualRelativeConvergence(data="T", limit=0.5), False, True),
        (ResidualRelativeConvergence(data="T", limit=0.09), False, False),
    ],
    ids=["abs-5", "abs-4.9", "abs-0.4", "or-abs", "or-rel", "or-neither", "res-0.5", "res-0.09"],
)
def test_a_precice_measure_converges_as_computed_by_hand(
    measure: CouplingConvergence, first: bool, second: bool
) -> None:
    measure.new_series()

    assert (measure(FIRST), measure(SECOND)) == (first, second)


@pytest.mark.parametrize(("limit", "converged"), [(0.1, True), (0.09, False)])
def test_preCICEs_relative_measure_is_the_native_one(limit: float, converged: bool) -> None:
    precice = precice_algorithms.ConvergenceMeasure("relative", limit=limit)

    assert precice.measure(SECOND[0].previous["T"], SECOND[0].current["T"]) == converged
    assert RelativeConvergence(data="T", limit=limit)(SECOND) == converged


def test_preCICEs_relative_measure_s_residual_is_relative_to_the_current_values() -> None:
    precice = precice_algorithms.ConvergenceMeasure("relative", limit=0.09)

    precice.measure(SECOND[0].previous["T"], SECOND[0].current["T"])

    expected = np.array(0.5 / np.hypot(3.0, 4.5))
    assert_close(np.array(precice.norm_residual), expected, ROUND_OFF, "relative residual")


def test_a_residual_relative_measure_restarts_with_each_time_step() -> None:
    measure = ResidualRelativeConvergence(data="T", limit=0.5)
    measure.new_series()
    measure(FIRST)
    assert measure(SECOND)

    measure.new_series()

    # the change of 0.5 is the time step's first again: relative 1
    assert not measure(SECOND)


def test_a_precice_measure_needs_every_stream_of_its_data_converged() -> None:
    measure = AbsoluteConvergence(data="T", limit=1.0)
    other = StreamChange({"q": np.zeros(1)}, {"q": np.full(1, 9.0)})

    assert measure([SECOND[0], other])
    assert not measure([SECOND[0], FIRST[0]])


def _created(options: dict[str, Any]) -> CouplingConvergence:
    """The convergence measure ``options`` selects, as a coupling.yaml entry."""
    return TypeAdapter(ConvergenceConfig).validate_python(options)


def test_precice_measures_take_their_xml_options() -> None:
    either = _created(
        {"type": "absolute-or-relative", "data": "T", "abs-limit": 1, "rel-limit": 0.1}
    )
    residual = _created({"type": "residual-relative", "data": "T", "limit": 0.01})

    assert isinstance(either, AbsoluteOrRelativeConvergence)
    assert (either.abs_limit, either.rel_limit) == (1.0, 0.1)
    assert isinstance(residual, ResidualRelativeConvergence)


def test_a_residual_relative_measure_refuses_a_limit_above_1() -> None:
    with pytest.raises(ValueError, match="less than or equal to 1"):
        _created({"type": "residual-relative", "data": "T", "limit": 2})
