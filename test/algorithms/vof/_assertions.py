# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The norm the VoF parity tests compare fluxes and phase fractions in."""

from __future__ import annotations

import numpy as np


def assert_relative_l2(result: np.ndarray, expected: np.ndarray, tol: float, msg: str) -> None:
    """Assert ``||result - expected||_2 / ||expected||_2 <= tol`` over all entries."""
    assert result.shape == expected.shape, f"{msg}: shape {result.shape} vs {expected.shape}"
    error = np.linalg.norm(result - expected) / np.linalg.norm(expected)
    np.testing.assert_allclose(error, 0.0, rtol=0, atol=tol, err_msg=f"{msg}: relative L2 error")
