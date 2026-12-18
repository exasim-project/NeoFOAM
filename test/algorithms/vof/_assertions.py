# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The norm the VoF parity tests compare fluxes and phase fractions in."""

from __future__ import annotations

import numpy as np


def assert_relative_l2(
    result: np.ndarray, expected: np.ndarray, tol: float, msg: str, round_off: float = 0.0
) -> None:
    """Assert ``||result - expected||_2 <= tol*||expected||_2 + round_off`` over all entries.

    ``round_off`` is for a result that may vanish.
    """
    assert result.shape == expected.shape, f"{msg}: shape {result.shape} vs {expected.shape}"
    error = np.linalg.norm(result - expected)
    limit = tol * np.linalg.norm(expected) + round_off
    np.testing.assert_allclose(error, 0.0, rtol=0, atol=limit, err_msg=f"{msg}: L2 error")
