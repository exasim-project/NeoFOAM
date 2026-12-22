# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF Courant numbers: ``nfb.courant_numbers`` against pybFoam.

Within ``ROUND_OFF`` on every executor: the binding sums each cell's faces in OpenFOAM's order
and the maximum does not depend on the order.
"""

from __future__ import annotations

import pytest

from ._assertions import ROUND_OFF, assert_close
from .conftest import EXECUTORS, Workers, variants_on_meshes

# (field, whether it has interface cells, 0.01 < alpha < 0.99)
FIELDS = [("alpha", False), ("alphaSmooth", True)]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize(
    "mesh, field, has_interface", variants_on_meshes(FIELDS, representatives=[FIELDS[1]])
)
def test_courant_numbers_match_openfoam(
    workers: Workers, mesh: str, field: str, has_interface: bool, executor: str
) -> None:
    openfoam, neon = workers(mesh, executor)
    inputs = {"field": field, "velocity": "URotation", "delta_t": 0.02}

    expected = openfoam.evaluate("courant_numbers", **inputs)
    result = neon.evaluate("courant_numbers", **inputs)

    assert (expected[1] > 0) == has_interface, f"{mesh}: alphaCoNum {expected[1]}"
    assert_close(result, expected, ROUND_OFF, f"{mesh}/{executor} {field}")
