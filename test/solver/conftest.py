# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Initialize NeoN for the solver tests that build NeoN meshes and fields in-process."""

import pytest

from neofoam.solver.neon_runtime import ensure_neon_initialized


@pytest.fixture(scope="session", autouse=True)
def _neon_runtime() -> None:
    """Bring up NeoN/Kokkos once: since Kokkos 5.1 any NeoN mesh aborts without it."""
    ensure_neon_initialized(["pytest"])
