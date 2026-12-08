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
backends. The case is meshed while it is built; one ``Foam::Time`` per model build, so
the roles run as subprocesses of :mod:`_parity_worker` — once per model, not once per
compared field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run_python

from neofoam.tooling.casebuild import field
from turbulence._parity_case import PARITY_WORKER, wall_function_case

#: ``model -> (the fields it owns, agreement bound as a fraction of the field's peak)``.
MODELS: dict[str, tuple[tuple[str, ...], float]] = {
    "kEpsilon": (("nut", "k", "epsilon"), 1e-12),
    "kOmegaSST": (("nut", "k", "omega"), 1e-6),
}

#: One parameter per compared field, so a mismatch names the model *and* the field.
COMPARISONS = [(model, field) for model, (fields, _) in MODELS.items() for field in fields]


def dilatation_velocity(mesh: pyf.fvMesh) -> np.ndarray[Any, Any]:
    """``U = (0, 2x + 1.5z + (y - 0.5)^2, 0)`` at the cell centres."""
    x, y, z = np.asarray(mesh.C().internalField()).T
    u_y = 2.0 * x + 1.5 * z + (y - 0.5) ** 2
    return np.stack([np.zeros_like(x), u_y, np.zeros_like(x)], axis=1)


@pytest.fixture(scope="module")
def stepped_cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Take the one ``correct`` step per model, once, on both backends."""
    cases = {}
    for model in MODELS:
        pipeline = wall_function_case(model) | field("U", internal=dilatation_velocity)
        case = pipeline.build_at(tmp_path_factory.mktemp(model) / "case").path
        # pybFoam
        run_python(PARITY_WORKER, case, "reference", str(case))
        # the NeoN closure
        run_python(PARITY_WORKER, case, "subject", str(case))
        cases[model] = case
    return cases


@pytest.mark.parametrize(("model", "field"), COMPARISONS)
def test_field_matches_pybfoam_on_nonconservative_flux(
    model: str, field: str, stepped_cases: dict[str, Path]
) -> None:
    """One ``correct`` step on a non-conservative flux matches pybFoam."""
    bound = MODELS[model][1]
    case = stepped_cases[model]

    reference = np.load(case / f"reference_{field}.npy")
    result = np.load(case / f"subject_{field}.npy")

    peak = float(np.max(np.abs(reference))) or 1.0
    np.testing.assert_allclose(
        result,
        reference,
        rtol=0.0,
        atol=bound * peak,
        err_msg=f"{model}: {field} differs after one correct step on a non-conservative flux",
    )
