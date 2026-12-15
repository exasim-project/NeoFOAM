# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``NeoNMulesOps`` keeps ``phi.oldTime()`` and ``alpha1.oldTime()`` as OpenFOAM does.

``_old_time_worker.py`` drives a backend's ops through fixed sequences on the
meshed ``discUniformFlow`` case, writing ``phi = k*phi0`` and
``alpha1 = k*alpha0`` with literal factors ``k``. The openfoam backend runs
OpenFOAM's own ``GeometricField::storeOldTimes`` and ``subCycleField``, so it
pins the expected factors to OpenFOAM; the neon backend must give the same.

* ``crankNicolsonFlux`` (``ocCoeff 0.5``, so ``cnCoeff = 2/3``): ``phi =
  3*phi0`` in a new step gives ``phiCN = 3*phi0`` (the old time is ``phi`` as
  first seen in the step); ``phi = 6*phi0`` later in the same step gives ``2/3*6
  + 1/3*3 = 5``; ``phi = 9*phi0`` written before the next step gives ``9`` (the
  old time is stored at the step's first access, after the write).
* ``sub_steps``: two passes in one step both start from the step's old-time
  alpha (1, 1), not from the first pass's result. Sub-cycled, sub-step one
  starts from the real old time (0.25), sub-step two from sub-step one's
  result (0.2), and the real old time is back afterwards (0.25); a second
  sub-cycled pass in that step starts from it again (0.25, 0.05, 0.25).

The products are single roundings of the same doubles on both sides and the
blend is two, so ``rtol = 1e-14``. One ``Foam::Time`` and one Kokkos runtime
per process: each backend runs in its own worker.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _helpers import run_worker
from numpy.testing import assert_allclose

from neofoam.tooling.casebuild import from_template, run

CASE = Path(__file__).parents[1] / "vof" / "cases" / "discUniformFlow"
WORKER = Path(__file__).parent / "_old_time_worker.py"

CRANK_NICOLSON_FACTORS = [3.0, 5.0, 9.0]
OLD_ALPHA_FACTORS = [1.0, 1.0, 0.25, 0.2, 0.25, 0.25, 0.05, 0.25]

_Probes = Callable[[str], dict[str, np.ndarray]]


@pytest.fixture(scope="module")
def probes(tmp_path_factory: pytest.TempPathFactory) -> _Probes:
    """Each backend's worker run once per module, in one meshed copy of the case."""
    case = (
        from_template(CASE) | run(str(Path(sys.executable).with_name("neofoam")), "preprocess", ".")
    ).build_at(tmp_path_factory.mktemp("oldTime") / "case")

    @functools.cache
    def run_backend(backend: str) -> dict[str, np.ndarray]:
        return {key: np.array(value) for key, value in run_worker(WORKER, case, backend).items()}

    return run_backend


@pytest.mark.parametrize("backend", ["openfoam", "neon"])
def test_crank_nicolson_flux_blends_with_phi_at_the_start_of_the_step(
    probes: _Probes, backend: str
) -> None:
    """``phi.oldTime()`` is refreshed once per step, at its first access."""
    result = probes(backend)

    expected = np.multiply.outer(CRANK_NICOLSON_FACTORS, result["phi0"])
    assert_allclose(result["phi_cn"], expected, rtol=1e-14, atol=0, err_msg=backend)


@pytest.mark.parametrize("backend", ["openfoam", "neon"])
def test_sub_steps_advance_every_pass_from_the_old_time_alpha(
    probes: _Probes, backend: str
) -> None:
    """A second pass restarts from the old time; sub-cycling restores it afterwards."""
    result = probes(backend)

    expected = np.multiply.outer(OLD_ALPHA_FACTORS, result["alpha0"])
    assert_allclose(result["old_alpha"], expected, rtol=1e-14, atol=0, err_msg=backend)
