# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The comparisons of the VoF parity tests: per entry within round-off, or in relative L2."""

from __future__ import annotations

import numpy as np

#: The round-off of a kernel that repeats the reference's arithmetic, relative to the field's peak:
#: fused multiply-adds, the order of a sum and the compiler change the last bits (seen: 6.3e-16 on
#: Serial and CPU, 7e-16 on the GPU, 1 ulp between GCC 15 and the OpenFOAM package).
ROUND_OFF = 5e-15


def assert_close(result: np.ndarray, expected: np.ndarray, tol: float, msg: str) -> None:
    """Assert every entry within ``tol`` times the peak of *expected*."""
    atol = tol * np.abs(expected).max()
    np.testing.assert_allclose(result, expected, rtol=0, atol=atol, err_msg=msg)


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
