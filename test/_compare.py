# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Compare a result with the expected field entry by entry, in units of its peak."""

from __future__ import annotations

import numpy as np


def assert_close(result: np.ndarray, expected: np.ndarray, tol: float, msg: str) -> None:
    """Assert every entry within ``tol`` times the peak of *expected*."""
    atol = tol * np.abs(expected).max()
    np.testing.assert_allclose(result, expected, rtol=0, atol=atol, err_msg=msg)
