# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's MULES alpha equation: ``NeoNMulesOps`` against ``OpenFOAMMulesOps``.

Both run the loop of ``algorithms.mules.equation`` over three time steps of two alpha solves
(``_alpha_eqn``), so what differs is the backend. The openfoam ops are a reference because
``incompressibleVoF`` runs on them, and ``test_mules_regimes`` and ``test_cranknicolson_alpha_ddt``
compare that with native interFoam. The kernels have their own tests (``test_mules_parity``); here
the walls are inletOutlet, the one condition that depends on phi, and phi reverses between the
two solves of a step.

``1e-10`` covers the MULESCorr predictor, which Ginkgo and smoothSolver solve to ``1e-12`` each
(seen: 8e-12, on the GPU too); the explicit rows agree to ``5e-16``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ._assertions import assert_close
from ._outputs import unpack
from .conftest import EXECUTORS, Workers

_STEP = {"field": "alphaInletOutlet", "delta_t": 0.02, "oc_coeff": 0.0, "second_flux": -0.5}
_CRANK_NICOLSON = {"oc_coeff": 0.9}

# One row per branch of the NeoN ops: sub-cycles, no compression, phiCN, and the MULESCorr
# predictor with the cached correction, then with phiCN.
SETTINGS = [
    pytest.param(
        {"nAlphaCorr": 2, "nAlphaSubCycles": 2, "cAlpha": 0.5},
        id="explicit_sub_cycled",
    ),
    pytest.param({"cAlpha": 0.0}, id="explicit_no_compression"),
    pytest.param(_CRANK_NICOLSON | {"second_flux": 0.5}, id="explicit_CrankNicolson"),
    pytest.param(_CRANK_NICOLSON, id="explicit_CrankNicolson_phi_reverses"),
    pytest.param(
        {"MULESCorr": True, "nAlphaCorr": 2, "alphaApplyPrevCorr": True, "nAlphaSubCycles": 2},
        id="MULESCorr_sub_cycled",
    ),
    pytest.param(_CRANK_NICOLSON | {"MULESCorr": True}, id="MULESCorr_CrankNicolson"),
]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("settings", SETTINGS)
def test_alpha_eqn_matches_openfoam(
    workers: Workers, settings: dict[str, Any], executor: str
) -> None:
    openfoam, neon = workers(executor)
    inputs = _STEP | settings

    expected = openfoam.evaluate("alpha_eqn", **inputs)
    result = neon.evaluate("alpha_eqn", **inputs)

    for output in ("alpha", "walls", "flux"):
        label = f"{executor} {output} {settings}"
        assert_close(unpack(result, output), unpack(expected, output), 1e-10, label)


def test_inlet_outlet_walls_follow_phi_not_phi_cn(workers: Workers) -> None:
    """After the solve; only the inflow faces of phi hold the inlet value 1."""
    openfoam, neon = workers("Serial")
    inputs = _STEP | _CRANK_NICOLSON

    expected = unpack(openfoam.evaluate("alpha_eqn", **inputs), "walls") == 1.0
    result = unpack(neon.evaluate("alpha_eqn", **inputs), "walls") == 1.0

    assert 0 < np.count_nonzero(expected) < len(expected)
    np.testing.assert_array_equal(result, expected)


def test_neon_ops_refuse_a_case_their_kernels_do_not_implement(workers: Workers) -> None:
    """On creation; ``mules/test_neon.py`` holds the table of settings."""
    _, neon = workers("Serial")

    with pytest.raises(RuntimeError, match="NotImplementedError: .*extremaCoeff is nonzero"):
        neon.evaluate("alpha_eqn", **_STEP, extremaCoeff=0.5)
