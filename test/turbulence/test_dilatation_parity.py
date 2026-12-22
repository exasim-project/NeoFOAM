# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Parity of the NeoN closures' **dilatation terms** against pybFoam.

OpenFOAM's ``kEpsilon``/``kOmegaSST`` carry ``fvm::SuSp(divU, ...)`` terms that
vanish only for a conservative flux, and every other parity case here seeds a
divergence-free velocity on purpose (:mod:`test_wall_function_parity`) — so a
closure that drops them still matches to round-off there, while drifting ~1e-3 of
peak per ``correct`` step on a real SIMPLE iterate.

Hence :func:`_parity_case.wall_function_case` with
``U = (0, 2x + 1.5z + (y - 0.5)^2, 0)``: no wall-normal component (the wall
functions stay exercised unchanged), but ``div U = 2(y - 0.5)`` changes sign
across the box, so both halves of the ``SuSp`` split bind within one run.

Bounds are the wall-function module's: round-off for ``kEpsilon``, 1e-6 for
``kOmegaSST``, whose ``F1``/``F2`` blending associates differently on the two
backends. The case is meshed while it is built; each backend takes its step in a process
of its own (see :mod:`_correct`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run

from neofoam.tooling.casebuild import field
from turbulence._correct import assert_same_fields, correct_neon, correct_openfoam
from turbulence._parity_case import wall_function_case

#: ``(model, agreement bound as a fraction of the field's peak)``.
CASES = [("kEpsilon", 1e-12), ("kOmegaSST", 1e-6)]


def dilatation_velocity(mesh: pyf.fvMesh) -> np.ndarray[Any, Any]:
    """``U = (0, 2x + 1.5z + (y - 0.5)^2, 0)`` at the cell centres."""
    x, y, z = np.asarray(mesh.C().internalField()).T
    u_y = 2.0 * x + 1.5 * z + (y - 0.5) ** 2
    return np.stack([np.zeros_like(x), u_y, np.zeros_like(x)], axis=1)


@pytest.mark.parametrize(("model", "bound"), CASES)
def test_fields_match_pybfoam_on_a_nonconservative_flux(
    model: str, bound: float, tmp_path: Path
) -> None:
    diverging = wall_function_case(model) | field("U", internal=dilatation_velocity)
    case = diverging.build_at(tmp_path / "case")

    neon = run(case, correct_neon)
    openfoam = run(case, correct_openfoam)

    assert_same_fields(neon, openfoam, rel=0, peak=bound)
