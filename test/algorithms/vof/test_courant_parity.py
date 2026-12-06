# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF Courant numbers: ``nfb.courant_numbers`` against pybFoam.

Within ``ROUND_OFF`` on every executor and on a split mesh: the binding sums each cell's faces
in OpenFOAM's order and the maximum does not depend on the order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _compare import assert_close

from ._assertions import ROUND_OFF
from .conftest import EXECUTORS, Workers

# (field, whether it has interface cells, 0.01 < alpha < 0.99)
FIELDS = [("alpha", False), ("alphaSmooth", True)]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("field, has_interface", FIELDS)
def test_courant_numbers_match_openfoam(
    workers: Workers, field: str, has_interface: bool, executor: str
) -> None:
    openfoam, neon = workers(executor)
    inputs = {"field": field, "velocity": "URotation", "delta_t": 0.02}

    expected = openfoam.evaluate("courant_numbers", **inputs)
    result = neon.evaluate("courant_numbers", **inputs)

    assert (expected[1] > 0) == has_interface, f"alphaCoNum {expected[1]}"
    assert_close(result, expected, ROUND_OFF, f"{executor} {field}")


def test_courant_numbers_on_a_split_mesh_are_the_global_maxima(
    workers: Workers, ranks: list[dict[str, Any]]
) -> None:
    """Every rank of the case split in two (the ``ranks`` fixture) returns the whole mesh's."""
    openfoam, _ = workers("Serial")

    expected = openfoam.evaluate(
        "courant_numbers", field="alphaSmooth", velocity="URotation", delta_t=0.02
    )

    for rank, result in enumerate(ranks):
        assert_close(np.array(result["courant"]), expected, ROUND_OFF, f"rank {rank}")
