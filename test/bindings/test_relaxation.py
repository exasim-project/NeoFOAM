# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field relaxation through the ``relax(psi, prev, alpha)`` binding.

A 3-cell 1D NeoN mesh in-process is enough: the blend is value-local and needs no
``Foam::Time``. The numerics are covered by the C++ test ``test/relaxation.cpp``;
these tests prove the overload dispatches and that ``field_relaxation_snapshot`` is
a copy of the internal and the boundary values the blend reads from. The patches are
``calculated``, so their values are set directly, as a boundary update between
snapshot and relax would. The asserts allow round-off: ``ROUND_OFF`` times the largest
expected value. The system overload ``relax(system, psi, alpha)`` needs a
``PDESolver``, hence a ``Foam::Time``: it is tested against OpenFOAM in
``test/operators/test_relax_parity.py``.
"""

import neon._neon as nn
import numpy as np
import pytest

from neofoam import neofoam_bindings as nfb

PREVIOUS = ([1.0, 2.0, 4.0], [0.5, 8.0])
SOLVED = ([3.0, 6.0, 12.0], [1.5, 16.0])
ROUND_OFF = 1e-12


def _scalar_field(internal: list[float], boundary: list[float]) -> nn.ScalarVolumeField:
    exec = nn.SerialExecutor()
    mesh = nn.create_1d_uniform_mesh(exec, len(internal))
    field = nn.ScalarVolumeField(exec, "p", mesh)
    _assign(field, internal, boundary)
    return field


def _assign(field: nn.ScalarVolumeField, internal: list[float], boundary: list[float]) -> None:
    np.asarray(field.internal_vector())[:] = internal
    np.asarray(field.boundary_data_value())[:] = boundary


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [
        (0.5, ([2.0, 4.0, 8.0], [1.0, 12.0])),
        (0.25, ([1.5, 3.0, 6.0], [0.75, 10.0])),
        (1.0, SOLVED),
        (0.0, PREVIOUS),
    ],
)
def test_relax_field_blends_internal_and_boundary_toward_previous_iterate(
    alpha: float, expected: tuple[list[float], list[float]]
) -> None:
    p = _scalar_field(*PREVIOUS)
    prev = nfb.field_relaxation_snapshot(p)
    _assign(p, *SOLVED)

    nfb.relax(p, prev, alpha)

    np.testing.assert_allclose(
        np.asarray(p.internal_vector()),
        expected[0],
        rtol=0,
        atol=ROUND_OFF * max(expected[0]),
        err_msg=f"internal, alpha {alpha}",
    )
    np.testing.assert_allclose(
        np.asarray(p.boundary_data_value()),
        expected[1],
        rtol=0,
        atol=ROUND_OFF * max(expected[1]),
        err_msg=f"boundary, alpha {alpha}",
    )


def test_relax_field_with_a_negative_factor_raises() -> None:
    """OpenFOAM reads no negative factor, so one is a caller error, not a no-op."""
    p = _scalar_field(*PREVIOUS)
    prev = nfb.field_relaxation_snapshot(p)

    with pytest.raises(RuntimeError, match="negative field relaxation factor"):
        nfb.relax(p, prev, -0.5)
