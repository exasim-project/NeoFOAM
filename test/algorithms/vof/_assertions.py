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


def assert_matches_openfoam(result: np.ndarray, expected: np.ndarray, *, exact: bool) -> None:
    """Equal where *exact*, else within a few ulps of the peak of *expected*.

    The kernels follow OpenFOAM's operation order, but the GPU may fuse multiply-adds, and OpenFOAM
    computes a processor face from the own cell and adds its flux last.
    """
    rtol, atol = (0.0, 0.0) if exact else (1e-12, 1e-14)
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol * np.abs(expected).max())
