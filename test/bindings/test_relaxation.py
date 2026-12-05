# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field relaxation through the ``relax(psi, prev, alpha)`` binding.

A 3-cell 1D NeoN mesh in-process is enough: the blend is cell-local and needs no
``Foam::Time``. The numerics are covered by the C++ test ``test/relaxation.cpp``;
these tests prove the overload dispatches and that ``field_relaxation_snapshot`` is
a copy the blend reads from. Values are exact binary fractions, so the blend is
exact and the asserts compare bitwise. The system overload ``relax(system, psi,
alpha)`` needs a ``PDESolver``, hence a ``Foam::Time``: it is tested against
OpenFOAM in ``test/operators/test_relax_parity.py``.
"""

import neon._neon as nn
import numpy as np
import pytest

from neofoam import neofoam_bindings as nfb

PREVIOUS = [1.0, 2.0, 4.0]
SOLVED = [3.0, 6.0, 12.0]


def _scalar_field(values: list[float]) -> nn.ScalarVolumeField:
    exec = nn.SerialExecutor()
    mesh = nn.create_1d_uniform_mesh(exec, len(values))
    field = nn.ScalarVolumeField(exec, "p", mesh)
    np.asarray(field.internal_vector())[:] = values
    return field


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [
        (0.5, [2.0, 4.0, 8.0]),
        (0.25, [1.5, 3.0, 6.0]),
        (1.0, SOLVED),
        (0.0, SOLVED),
        (-0.5, SOLVED),
    ],
)
def test_relax_field_blends_toward_previous_iterate(alpha: float, expected: list[float]) -> None:
    p = _scalar_field(PREVIOUS)
    prev = nfb.field_relaxation_snapshot(p)
    np.asarray(p.internal_vector())[:] = SOLVED

    nfb.relax(p, prev, alpha)

    np.testing.assert_array_equal(
        np.asarray(p.internal_vector()), expected, err_msg=f"alpha {alpha}"
    )
