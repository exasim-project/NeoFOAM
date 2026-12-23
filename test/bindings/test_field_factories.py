# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``set_patch_values``: one patch's face values, written in one call.

The Neumann side of a coupled interface (``heatConductionNeoN``'s ``coupledHeatFlux``)
reports its wall temperature as the face values while its flux enters as a source; the
binding writes them on the field's executor in one kernel. A four-cell line (patches
300 and 310 K) shows that only the named patch's faces change; the values are copied,
so they compare exactly.
"""

from typing import Any

import neon._neon as nn
import numpy as np
import pytest

from neofoam import neofoam_bindings as nfb


def _line_temperature() -> Any:
    """``T`` of a four-cell line: cells 1 to 4, patches 300 and 310."""
    executor = nn.SerialExecutor()
    T = nn.ScalarVolumeField(executor, "T", nn.create_1d_uniform_mesh(executor, 4))
    nfb.copy_from_host(T, np.array([1.0, 2.0, 3.0, 4.0]))
    T.set_patch_fixed_values(0, np.array([300.0]))
    T.set_patch_fixed_values(1, np.array([310.0]))
    return T


def _host(vector: Any) -> Any:
    return np.asarray(vector.copy_to_host())


def test_set_patch_values_writes_only_the_patch_s_faces() -> None:
    T = _line_temperature()

    nfb.set_patch_values(T, 1, np.array([320.0]))

    np.testing.assert_array_equal(_host(T.boundary_data_value()), [300.0, 320.0])
    np.testing.assert_array_equal(_host(T.internal_vector()), [1.0, 2.0, 3.0, 4.0])


def test_set_patch_values_rejects_values_that_are_not_the_patch_s_faces() -> None:
    T = _line_temperature()

    with pytest.raises(ValueError, match="2 values but patch 1 has 1 faces"):
        nfb.set_patch_values(T, 1, np.array([320.0, 330.0]))
