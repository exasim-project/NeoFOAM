# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advection-only VoF (``neofoam.algorithms.vof``) on the disc in uniform flow (``_disc_case``).

Each regime changes the MULES controls, the time step, the ``ddt`` scheme, the flux or the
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
  (:data:`MULES_CORR_ATOL`). The adaptive regimes also compare the ``maxAlphaCo`` time steps.
* CrankNicolson: the flux changes before the time step starts, so OpenFOAM stores it as the old
  value and ``phiCN`` differs from ``phi`` by round-off only. The regimes check that the neon
  backend accepts the scheme, switches it on after the first step and refreshes
  ``phi.oldTime()`` every step (a stale one is off by the flux modulation), not the off-centring.
* two alpha solves per time step: both start from the step's old-time alpha, sub-cycled ones
  too. With a rescale ``phiCN`` blends the two fluxes, so the off-centring itself is compared.
  ``-0.5`` on the open box turns the flux around, so ``phi`` and ``phiCN`` point in opposite
  directions on outlet faces and the ``inletOutlet`` values show which of the two the boundary
  correction reads (``phi``, as ``alphaEqn.H`` does).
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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pytest
from _helpers import run_python, run_worker
from _parity import require_executor
from numpy.testing import assert_allclose

from neofoam.algorithms.vof import AdvectionResult
from neofoam.tooling.casebuild import patch

from ._disc_case import disc_case
from .conftest import EXECUTORS

_WORKER = Path(__file__).parent / "_advect_worker.py"
_REFERENCE_WORKER = Path(__file__).parent / "_incompressible_vof_alpha_worker.py"

# The alpha solver tolerance of both backends (absolute, relTol 0), over 40 steps (80 sub-steps
# when sub-cycling) of one predictor solve each, the differences adding up, times 100 for the
# MULES limiter, which amplifies a perturbation of alpha (measured: at most 7.7e-10).
MULES_CORR_ATOL = 80 * 1e-12 * 100


@dataclass(frozen=True)
class _Regime:
    """The changes to the disc case."""

    alpha: Mapping[str, object] = field(default_factory=dict)
    control: Mapping[str, object] = field(default_factory=dict)
    flux: Mapping[str, float] = field(default_factory=dict)
    ddt: str = "Euler"
    open_box: bool = False

    @property
    def mules_corr(self) -> bool:
        return "MULESCorr" in self.alpha

    @property
    def neon_atol(self) -> float:
        return MULES_CORR_ATOL if self.mules_corr else 1e-10

    def build_at(self, path: Path) -> Path:
        case = disc_case(self.alpha, self.control, self.ddt, self.open_box)
        if self.flux:
            case = case | patch("system/fvSolution", isoAdvector=dict(self.flux))
        return case.build_at(path).path


def _mules_corr(**alpha: object) -> Mapping[str, object]:
    return {"MULESCorr": True, **alpha}


_CRANK_NICOLSON = "CrankNicolson 0.9"
_ADAPTIVE = {"adjustTimeStep": True}

REGIMES = {
    "explicit_nAlphaCorr2": _Regime(),
    "explicit_nAlphaCorr1": _Regime({"nAlphaCorr": 1}),
    "explicit_subCycles2": _Regime({"nAlphaCorr": 1, "nAlphaSubCycles": 2}),
    "MULESCorr": _Regime(_mules_corr()),
    "MULESCorr_nAlphaCorr1": _Regime(_mules_corr(nAlphaCorr=1)),
    "MULESCorr_prevCorr": _Regime(_mules_corr(alphaApplyPrevCorr=True)),
    "MULESCorr_prevCorr_nAlphaCorr1": _Regime(_mules_corr(alphaApplyPrevCorr=True, nAlphaCorr=1)),
    "MULESCorr_prevCorr_subCycles2": _Regime(
        _mules_corr(alphaApplyPrevCorr=True, nAlphaSubCycles=2)
    ),
    "explicit_adaptive": _Regime({"nAlphaCorr": 1}, _ADAPTIVE),
    # maxDeltaT: where the flow turns, setDeltaT sees the previous step's near-zero flux and
    # would take one large step.
    "explicit_period_adaptive": _Regime(
        {"nAlphaCorr": 1}, {**_ADAPTIVE, "maxDeltaT": 0.01}, {"period": 0.3}
    ),
    "explicit_spiralling_reversed": _Regime(flux={"spirallingFlow": 0.15, "reverseTime": 0.1}),
    "explicit_CrankNicolson_period": _Regime(flux={"period": 0.3}, ddt=_CRANK_NICOLSON),
    "MULESCorr_CrankNicolson_period": _Regime(
        _mules_corr(), flux={"period": 0.3}, ddt=_CRANK_NICOLSON
    ),
    "inletOutlet_explicit": _Regime(open_box=True),
    "inletOutlet_MULESCorr": _Regime(_mules_corr(), open_box=True),
    "inletOutlet_explicit_CrankNicolson": _Regime(ddt=_CRANK_NICOLSON, open_box=True),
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
    (regime, executor)
    for regime in REGIMES
    for executor in (EXECUTORS if regime in _ON_EVERY_EXECUTOR else ["Serial"])
]
# The regimes run with two alpha solves per step, and the second solve's flux factor.
TWO_PASS_RESCALE = {
    "explicit_nAlphaCorr1": 1.0,
    "explicit_subCycles2": 1.0,
    "MULESCorr_prevCorr_subCycles2": 1.0,
    "explicit_CrankNicolson_period": 0.5,
    "inletOutlet_explicit_CrankNicolson": -0.5,
}
# incompressibleVoF holds the flux fixed and steps with a fixed deltaT.
FIXED_DT_REGIMES = [name for name, regime in REGIMES.items() if not (regime.control or regime.flux)]

_Cases = Callable[[str], Path]
_Reference = Callable[[str], AdvectionResult]


def _advect(case: Path, backend: str, *args: str, executor: str = "Serial") -> AdvectionResult:
    emitted = run_worker(_WORKER, case, backend, executor, *args, timeout=900)
    return AdvectionResult(**{name: np.array(values) for name, values in emitted.items()})


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> _Cases:
    """The regime's case, built once per module; the runs write nothing the next one reads."""
    return functools.cache(
        lambda regime: REGIMES[regime].build_at(tmp_path_factory.mktemp(regime) / "case")
    )


@pytest.fixture(scope="module")
def openfoam_run(cases: _Cases) -> _Reference:
    """The openfoam backend's run of the regime, once per module."""
    return functools.cache(lambda regime: _advect(cases(regime), "openfoam"))


@pytest.mark.parametrize("regime", FIXED_DT_REGIMES)
def test_openfoam_backend_reproduces_incompressible_vof_alpha(
    cases: _Cases, openfoam_run: _Reference, regime: str
) -> None:
    reference = run_worker(_REFERENCE_WORKER, cases(regime), timeout=900)

    result = openfoam_run(regime)

    assert_allclose(result.times, [0.0, 0.1, 0.2], rtol=0, atol=1e-12, err_msg=regime)
    assert_allclose(result.times, reference["times"], rtol=0, atol=1e-12, err_msg=regime)
    assert_allclose(result.alpha, reference["alpha"], rtol=0, atol=1e-12, err_msg=regime)


@pytest.mark.parametrize("regime, executor", NEON_RUNS)
def test_neon_backend_matches_openfoam_backend(
    cases: _Cases, openfoam_run: _Reference, regime: str, executor: str
) -> None:
    require_executor(executor)
    reference = openfoam_run(regime)

    result = _advect(cases(regime), "neon", executor=executor)

    _assert_same_run(result, reference, REGIMES[regime].neon_atol, f"{regime} on {executor}")


@pytest.mark.parametrize("regime", list(TWO_PASS_RESCALE))
def test_neon_backend_matches_openfoam_backend_with_two_passes_per_step(
    cases: _Cases, regime: str
) -> None:
    """Every alpha solve of a step starts from the old time, and phiCN blends the step's fluxes."""
    two_passes = ("two_passes", str(TWO_PASS_RESCALE[regime]))
    reference = _advect(cases(regime), "openfoam", *two_passes)

    result = _advect(cases(regime), "neon", *two_passes)

    _assert_same_run(result, reference, REGIMES[regime].neon_atol, f"{regime}, two passes per step")


def test_openfoam_backend_time_dependent_flux_matches_prescribed_velocity(
    tmp_path: Path, openfoam_run: _Reference
) -> None:
    """``isoAdvector { period }`` scales the flux as a velocity ``U0 cos(2 pi t/period)`` does."""
    name = "explicit_period_adaptive"
    constant_flux = replace(REGIMES[name], flux={}).build_at(tmp_path / "case")
    reference = _advect(constant_flux, "openfoam", "velocity", str(REGIMES[name].flux["period"]))

    _assert_same_run(openfoam_run(name), reference, 1e-12, name)


@pytest.mark.parametrize("regime", [name for name, r in REGIMES.items() if not r.open_box])
def test_openfoam_backend_conserves_alpha_volume(openfoam_run: _Reference, regime: str) -> None:
    result = openfoam_run(regime)

    volumes = result.alpha @ result.cell_volumes
    assert_allclose(volumes, volumes[0], rtol=1e-12, atol=0, err_msg=regime)


@pytest.mark.parametrize("regime", list(REGIMES))
def test_openfoam_backend_keeps_alpha_bounded(openfoam_run: _Reference, regime: str) -> None:
    """alpha stays in [0, 1] up to the MULES limiter's remainder."""
    alpha = openfoam_run(regime).alpha

    slack = 1e-4 if REGIMES[regime].mules_corr else 1e-8
    assert alpha.min() >= -slack, f"{regime}: min alpha {alpha.min():.3e}"
    assert alpha.max() <= 1 + slack, f"{regime}: max alpha {alpha.max():.3e}"


def test_neon_backend_rejects_what_its_kernels_do_not_implement(tmp_path: Path) -> None:
    """A run stops before its first step; ``mules/test_neon.py`` holds the table of settings."""
    case = disc_case(ddt="localEuler").build_at(tmp_path / "case")

    completed = run_python(_WORKER, case, "neon", "Serial", check=False)

    assert completed.returncode != 0
    assert "NotImplementedError: ddtSchemes/ddt(alpha) is localEuler" in completed.stderr


def _assert_same_run(
    result: AdvectionResult, reference: AdvectionResult, atol: float, label: str
) -> None:
    assert_allclose(result.times, reference.times, rtol=1e-12, atol=0, err_msg=label)
    assert_allclose(result.alpha, reference.alpha, rtol=0, atol=atol, err_msg=label)
