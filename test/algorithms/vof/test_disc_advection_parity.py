# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advection-only VoF (``neofoam.algorithms.vof``) on the disc in uniform flow (``_disc_case``).

Each variant changes the MULES controls, the time step, the ``ddt`` scheme, the flux or the
walls. The ``isoAdvector`` dict makes the flux time-dependent; the period of 0.3 and the
spiralling time of 0.15 turn the flow around within the run.

**Oracles.**

* openfoam backend vs incompressibleVoF's own alpha solve with the real mixture and the flow
  frozen (``_incompressible_vof_alpha_worker.py``). They only differ in how ``nHatf`` is
  computed, so they agree to round-off (``atol = 1e-12`` on a field in [0, 1]).
* neon vs openfoam backend (:data:`NEON_RUNS`). Explicit MULES is the same algorithm in other
  kernels, so they agree to round-off, accumulated over 40 steps and with reordered atomic sums
  on the CPU and GPU executors (``atol = 1e-10``). ``MULESCorr`` solves its predictor with Ginkgo
  on one side and smoothSolver on the other, so they agree to the solver tolerance
  (:data:`MULES_CORR_ATOL`). The adaptive variants also compare the ``maxAlphaCo`` time steps.
* CrankNicolson: the flux changes before the step, so ``phiCN`` equals ``phi`` to round-off. The
  variants check the scheme's switch-on and the refresh of ``phi.oldTime()``, not the off-centring.
* two alpha solves per step compare the off-centring: a rescale blends two fluxes in ``phiCN``, and
  ``-0.5`` on the open box shows that ``inletOutlet`` reads ``phi``, as ``alphaEqn.H`` does.
* time-dependent flux vs the same flow as a prescribed velocity: both must evaluate the cosine
  at ``t + dt/2`` and let ``setDeltaT`` see the previous step's flux. ``phi0*c`` and
  ``fvc::flux(c*U0)`` differ by round-off only (``atol = 1e-12``).
* volume and bounds: the volume of the closed box holds to round-off (``rtol = 1e-12``). The
  explicit path is bounded up to the limiter's unconverged remainder after ``nLimiterIter 3``:
  ``1e-8``, the bound of TwoPhaseFlow's discUniFlow test. ``MULESCorr``'s second corrector
  averages the corrected field with the pre-correction one, which the limiter never saw, so it
  undershoots by O(1e-5) here (-2.8e-5), as interFoam does: ``1e-4``, as in
  ``test_mules_regimes.py``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _helpers import run_python, run_worker
from _parity import require_executor
from numpy.testing import assert_allclose

from neofoam.algorithms.vof import AdvectionResult
from neofoam.tooling.casebuild import Pipeline, Step, patch

from ._disc_case import disc_case
from .conftest import EXECUTORS

_WORKER = Path(__file__).parent / "_advect_worker.py"
_REFERENCE_WORKER = Path(__file__).parent / "_incompressible_vof_alpha_worker.py"

# The alpha solver tolerance of both backends (absolute, relTol 0), over 40 steps (80 sub-steps
# when sub-cycling) of one predictor solve each, the differences adding up, times 100 for the
# MULES limiter, which amplifies a perturbation of alpha (measured: at most 7.7e-10).
MULES_CORR_ATOL = 80 * 1e-12 * 100


_CRANK_NICOLSON = "CrankNicolson 0.9"
# maxDeltaT: where the flow turns, setDeltaT sees the previous step's near-zero flux and
# would take one large step.
_ADAPTIVE_THROUGH_TURN = {"adjustTimeStep": True, "maxDeltaT": 0.01}
_PERIOD = 0.3


def _flux(**modulation: float) -> Step:
    """advectorVoF's time-dependent flux."""
    return patch("system/fvSolution", isoAdvector=modulation)


EXPLICIT = {
    "explicit_nAlphaCorr2": disc_case(),
    "explicit_nAlphaCorr1": disc_case({"nAlphaCorr": 1}),
    "explicit_subCycles2": disc_case({"nAlphaCorr": 1, "nAlphaSubCycles": 2}),
    "explicit_adaptive": disc_case({"nAlphaCorr": 1}, {"adjustTimeStep": True}),
    "explicit_period_adaptive": disc_case({"nAlphaCorr": 1}, _ADAPTIVE_THROUGH_TURN)
    | _flux(period=_PERIOD),
    "explicit_spiralling_reversed": disc_case() | _flux(spirallingFlow=0.15, reverseTime=0.1),
    "explicit_CrankNicolson_period": disc_case(ddt=_CRANK_NICOLSON) | _flux(period=_PERIOD),
    "inletOutlet_explicit": disc_case(open_box=True),
    "inletOutlet_explicit_CrankNicolson": disc_case(ddt=_CRANK_NICOLSON, open_box=True),
}
MULES_CORR = {
    "MULESCorr": disc_case({"MULESCorr": True}),
    "MULESCorr_nAlphaCorr1": disc_case({"MULESCorr": True, "nAlphaCorr": 1}),
    "MULESCorr_prevCorr": disc_case({"MULESCorr": True, "alphaApplyPrevCorr": True}),
    "MULESCorr_prevCorr_nAlphaCorr1": disc_case(
        {"MULESCorr": True, "alphaApplyPrevCorr": True, "nAlphaCorr": 1}
    ),
    "MULESCorr_prevCorr_subCycles2": disc_case(
        {"MULESCorr": True, "alphaApplyPrevCorr": True, "nAlphaSubCycles": 2}
    ),
    "MULESCorr_CrankNicolson_period": disc_case({"MULESCorr": True}, ddt=_CRANK_NICOLSON)
    | _flux(period=_PERIOD),
    "inletOutlet_MULESCorr": disc_case({"MULESCorr": True}, open_box=True),
}
VARIANTS = EXPLICIT | MULES_CORR
OPEN_BOX = {"inletOutlet_explicit", "inletOutlet_explicit_CrankNicolson", "inletOutlet_MULESCorr"}
# An adaptive time step or a time-dependent flux; incompressibleVoF's reference run has neither.
TIME_DEPENDENT = {
    "explicit_adaptive",
    "explicit_period_adaptive",
    "explicit_spiralling_reversed",
    "explicit_CrankNicolson_period",
    "MULESCorr_CrankNicolson_period",
}
# Together they run every kernel that has a device version: both MULES solves, the predictor, the
# alpha Courant reduction, the CrankNicolson flux and the inletOutlet patch.
_ON_EVERY_EXECUTOR = {
    "explicit_nAlphaCorr2",
    "MULESCorr_prevCorr_subCycles2",
    "explicit_period_adaptive",
    "explicit_CrankNicolson_period",
    "inletOutlet_MULESCorr",
}
NEON_RUNS = [
    (variant, executor)
    for variant in VARIANTS
    for executor in (EXECUTORS if variant in _ON_EVERY_EXECUTOR else ["Serial"])
]
# The variants run with two alpha solves per step, and the second solve's flux factor.
TWO_PASS_RESCALE = {
    "explicit_nAlphaCorr1": 1.0,
    "explicit_subCycles2": 1.0,
    "MULESCorr_prevCorr_subCycles2": 1.0,
    "explicit_CrankNicolson_period": 0.5,
    "inletOutlet_explicit_CrankNicolson": -0.5,
}

_Cases = Callable[[str], Path]
_Reference = Callable[[str], AdvectionResult]


def _advect(case: Path, backend: str, *args: str, executor: str = "Serial") -> AdvectionResult:
    emitted = run_worker(_WORKER, case, backend, executor, *args, timeout=900)
    return AdvectionResult(**{name: np.array(values) for name, values in emitted.items()})


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> _Cases:
    """The variant's case, built once per module; the runs write nothing the next one reads."""
    return functools.cache(
        lambda variant: VARIANTS[variant].build_at(tmp_path_factory.mktemp(variant) / "case").path
    )


@pytest.fixture(scope="module")
def openfoam_run(cases: _Cases) -> _Reference:
    """The openfoam backend's run of the variant, once per module."""
    return functools.cache(lambda variant: _advect(cases(variant), "openfoam"))


@pytest.mark.parametrize("variant", [name for name in VARIANTS if name not in TIME_DEPENDENT])
def test_openfoam_backend_reproduces_incompressible_vof_alpha(
    cases: _Cases, openfoam_run: _Reference, variant: str
) -> None:
    reference = run_worker(_REFERENCE_WORKER, cases(variant), timeout=900)

    result = openfoam_run(variant)

    assert_allclose(result.times, [0.0, 0.1, 0.2], rtol=0, atol=1e-12, err_msg=variant)
    assert_allclose(result.times, reference["times"], rtol=0, atol=1e-12, err_msg=variant)
    assert_allclose(result.alpha, reference["alpha"], rtol=0, atol=1e-12, err_msg=variant)


@pytest.mark.parametrize("variant, executor", NEON_RUNS)
def test_neon_backend_matches_openfoam_backend(
    cases: _Cases, openfoam_run: _Reference, variant: str, executor: str
) -> None:
    require_executor(executor)
    reference = openfoam_run(variant)

    result = _advect(cases(variant), "neon", executor=executor)

    _assert_same_run(result, reference, _neon_atol(variant), f"{variant} on {executor}")


@pytest.mark.parametrize("variant", list(TWO_PASS_RESCALE))
def test_neon_backend_matches_openfoam_backend_with_two_passes_per_step(
    cases: _Cases, variant: str
) -> None:
    """Every alpha solve of a step starts from the old time, and phiCN blends the step's fluxes."""
    two_passes = ("two_passes", str(TWO_PASS_RESCALE[variant]))
    reference = _advect(cases(variant), "openfoam", *two_passes)

    result = _advect(cases(variant), "neon", *two_passes)

    _assert_same_run(result, reference, _neon_atol(variant), f"{variant}, two passes per step")


@pytest.mark.parametrize(
    "variant, constant_flux",
    [
        ("explicit_period_adaptive", disc_case({"nAlphaCorr": 1}, _ADAPTIVE_THROUGH_TURN)),
        ("explicit_CrankNicolson_period", disc_case(ddt=_CRANK_NICOLSON)),
    ],
)
def test_openfoam_backend_time_dependent_flux_matches_prescribed_velocity(
    tmp_path: Path, openfoam_run: _Reference, variant: str, constant_flux: Pipeline
) -> None:
    """``isoAdvector { period }`` scales the flux as a velocity ``U0 cos(2 pi t/period)`` does."""
    case = constant_flux.build_at(tmp_path / "case").path
    reference = _advect(case, "openfoam", "velocity", str(_PERIOD))

    _assert_same_run(openfoam_run(variant), reference, 1e-12, variant)


@pytest.mark.parametrize("variant", [name for name in VARIANTS if name not in OPEN_BOX])
def test_openfoam_backend_conserves_alpha_volume(openfoam_run: _Reference, variant: str) -> None:
    result = openfoam_run(variant)

    volumes = result.alpha @ result.cell_volumes
    assert_allclose(volumes, volumes[0], rtol=1e-12, atol=0, err_msg=variant)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_openfoam_backend_keeps_alpha_bounded(openfoam_run: _Reference, variant: str) -> None:
    """alpha stays in [0, 1] up to the MULES limiter's remainder."""
    alpha = openfoam_run(variant).alpha

    slack = 1e-4 if variant in MULES_CORR else 1e-8
    assert alpha.min() >= -slack, f"{variant}: min alpha {alpha.min():.3e}"
    assert alpha.max() <= 1 + slack, f"{variant}: max alpha {alpha.max():.3e}"


def test_neon_backend_rejects_what_its_kernels_do_not_implement(tmp_path: Path) -> None:
    """A run stops before its first step; ``mules/test_neon.py`` holds the table of settings."""
    case = disc_case(ddt="localEuler").build_at(tmp_path / "case")

    completed = run_python(_WORKER, case, "neon", "Serial", check=False)

    assert completed.returncode != 0
    assert "NotImplementedError: ddtSchemes/ddt(alpha) is localEuler" in completed.stderr


def _neon_atol(variant: str) -> float:
    return MULES_CORR_ATOL if variant in MULES_CORR else 1e-10


def _assert_same_run(
    result: AdvectionResult, reference: AdvectionResult, atol: float, label: str
) -> None:
    assert_allclose(result.times, reference.times, rtol=1e-12, atol=0, err_msg=label)
    assert_allclose(result.alpha, reference.alpha, rtol=0, atol=atol, err_msg=label)
