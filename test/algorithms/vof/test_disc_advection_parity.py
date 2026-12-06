# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Advection-only VoF (``neofoam.algorithms.vof``) on a disc in uniform flow.

**Case.** ``cases/discUniformFlow``: a 32x32 2D box, a disc of radius 0.15
advected by the uniform velocity ``(1, 0.5, 0)`` for 40 steps of 0.005 (cell
Courant number 0.16 in x), written at 0.1 and 0.2. The walls carry zero
velocity, so ``phi = fvc::flux(U)`` is zero on the boundary: the box is closed
and the alpha volume must stay constant. The disc stays clear of the walls.
The ``inletOutlet_*`` regimes open the box through the dictionary writer: the
walls carry the flow's velocity, so it enters through the left and bottom sides
and leaves through the right and top, alpha is ``inletOutlet`` on all of them,
and the disc starts at (0.75, 0.6) (``system/discDict``), so part of it leaves
the box by the end time; their volume is not conserved. ``neofoam preprocess``
meshes each staged case once per module and sets the disc through the case's
``system/setAlphaField.py``; every run gets its own copy.
Each regime changes one MULES control of that case through pybFoam's
dictionary writer; two also add advectorVoF's ``isoAdvector`` dict, which
makes the flux time-dependent (``phi = phi0*cos(...)``, ``period`` /
``spirallingFlow``, the flow reversed at ``reverseTime``) — the period of
0.3 and the spiralling time of 0.15 turn the flow around within the run.

**Oracles.**

* openfoam backend vs incompressibleVoF: the reference
  (``_incompressible_vof_alpha_worker.py``) runs the solver's own alpha solve
  with the real two-phase mixture and the flow frozen. The backend runs the
  same ``alpha_eqn`` with a stand-in for the mixture's interface terms, so the
  two only differ in how ``nHatf`` is computed; they agree to round-off
  (``atol = 1e-12`` on a field in [0, 1]).
* neon backend vs openfoam backend, per executor, every regime. Explicit
  MULES (``MULESCorr no``, Euler or CrankNicolson) is the same algorithm in
  other kernels, so the agreement is round-off, accumulated over 40 steps and
  with reordered atomic sums on the CPU/GPU executors (``atol = 1e-10``).
  ``MULESCorr yes`` solves its implicit upwind predictor with Ginkgo on the
  neon backend and with OpenFOAM's smoothSolver on the openfoam one, both to
  the alpha solver's ``tolerance`` (``ALPHA_SOLVER_TOLERANCE``, set in the
  regime's fvSolution, ``relTol 0``), so those regimes agree to that
  tolerance, not to round-off; see ``MULES_CORR_ATOL``. The adaptive regime
  also checks that both backends take the same ``maxAlphaCo`` time steps.
  The time-dependent regimes: the neon backend scales its flux on the
  executor, the openfoam one in pybFoam, from the same factor.
* CrankNicolson: in this time loop ``phi.oldTime()`` is ``phi`` as it is at
  the alpha solve (the flux changes before the time step starts, so OpenFOAM
  stores it as the old value), so ``phiCN`` differs from ``phi`` by round-off
  only; the regimes check that the neon backend accepts the scheme, switches
  it on after the first step and refreshes ``phi.oldTime()`` every step (a
  stale one is off by the flux modulation), not the off-centring itself.
* two alpha solves per time step (``_two_pass_worker.py``, interFoam with
  ``nOuterCorrectors 2``), neon backend vs openfoam backend on Serial: both
  passes start from the step's old-time alpha, sub-cycled ones too. With a
  rescale the second pass runs at ``rescale*phi``, so ``phiCN`` blends it with
  the step's ``phi`` and the off-centring itself is compared; ``-0.5`` on the
  inlet/outlet case turns the flux around, so ``phi`` and ``phiCN`` point in
  opposite directions on outlet faces and the ``inletOutlet`` boundary values
  show which of the two the boundary correction reads (``phi``, as
  ``alphaEqn.H``'s ``alpha1.correctBoundaryConditions()`` does).
* rejected configurations: the neon backend refuses ``localEuler`` and the
  MULES limiter controls its kernels do not implement, before the first step.
* time-dependent flux vs a prescribed velocity: the openfoam backend with
  ``isoAdvector { period 0.3; }`` against the same backend driven by
  ``U(x, t) = U0 cos(2 pi t/0.3)`` evaluated at mid-step
  (``_prescribed_velocity_worker.py``), with ``maxAlphaCo`` time steps. Both
  must evaluate the cosine at ``t + dt/2`` of the step being taken and let
  ``setDeltaT`` see the previous step's flux; ``phi0*c`` and
  ``fvc::flux(c*U0)`` differ by round-off only (``atol = 1e-12``).
* volume and bounds: MULES is conservative, so the volume of the closed box
  holds to round-off (``rtol = 1e-12``; ``atol = 0``, the volume is the disc's
  2.2e-3, far from zero). The explicit path is bounded up to the limiter's
  unconverged remainder after ``nLimiterIter 3``: ``1e-8``, the bound
  TwoPhaseFlow's discUniFlow test asserts. ``MULESCorr`` is not: its second
  corrector averages the corrected field with the pre-correction one, which
  the limiter never saw, so it undershoots by O(1e-5) here (-2.8e-5), as
  interFoam does; it gets the 1e-4 slack ``test_mules_regimes.py`` uses for
  the same path, still four orders below an unlimited scheme's O(0.1).

Every run goes through a subprocess (``advect_in_subprocess`` or a worker): one
``Foam::Time`` and one Kokkos runtime per process. The openfoam backend's run of
each regime, the reference of the neon tests, runs once per module
(``openfoam_reference``); a test whose subject it is runs it itself.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Union

import numpy as np
import pybFoam as pyf
import pytest
from numpy.testing import assert_allclose

from neofoam.algorithms.vof import AdvectionResult, advect_in_subprocess
from neofoam.io import DictFile

CASE = Path(__file__).parent / "cases" / "discUniformFlow"
REFERENCE_WORKER = Path(__file__).parent / "_incompressible_vof_alpha_worker.py"
VELOCITY_WORKER = Path(__file__).parent / "_prescribed_velocity_worker.py"
TWO_PASS_WORKER = Path(__file__).parent / "_two_pass_worker.py"
# Generous for one subprocess run (seconds): a hung run fails instead of blocking.
TIMEOUT = 900.0
# The case's uniform 0/U, which the prescribed-velocity worker modulates.
U0 = (1.0, 0.5, 0.0)
# The inletOutlet regimes' disc centre: part of the disc leaves the box by the end time.
INLET_OUTLET_DISC_CENTRE = "(0.75 0.6 0)"

Controls = Mapping[str, Union[bool, float]]

# The alpha solver tolerance of the MULESCorr regimes (absolute, relTol 0): the
# openfoam backend's smoothSolver and the neon backend's Ginkgo solver stop at the
# same normalised residual, so their predictor solutions differ by up to about
# this per solve.
ALPHA_SOLVER_TOLERANCE = 1e-12
_MULES_CORR: Controls = {"MULESCorr": True, "tolerance": ALPHA_SOLVER_TOLERANCE}
# 40 steps (80 sub-steps when sub-cycling) of one predictor solve each, the solve
# differences adding up, times 100 for the MULES limiter, which amplifies a
# perturbation of alpha (measured: at most 7.7e-10, about 20x 40 tolerances).
MULES_CORR_ATOL = 80 * ALPHA_SOLVER_TOLERANCE * 100

# (alpha solver controls, controlDict entries) per regime.
REGIMES: dict[str, tuple[Controls, Controls]] = {
    "explicit_nAlphaCorr2": ({}, {}),
    "explicit_nAlphaCorr1": ({"nAlphaCorr": 1}, {}),
    "explicit_subCycles2": ({"nAlphaCorr": 1, "nAlphaSubCycles": 2}, {}),
    "MULESCorr": (_MULES_CORR, {}),
    "MULESCorr_nAlphaCorr1": ({**_MULES_CORR, "nAlphaCorr": 1}, {}),
    "MULESCorr_prevCorr": ({**_MULES_CORR, "alphaApplyPrevCorr": True}, {}),
    "MULESCorr_prevCorr_nAlphaCorr1": (
        {**_MULES_CORR, "alphaApplyPrevCorr": True, "nAlphaCorr": 1},
        {},
    ),
    "MULESCorr_prevCorr_subCycles2": (
        {**_MULES_CORR, "alphaApplyPrevCorr": True, "nAlphaSubCycles": 2},
        {},
    ),
    "explicit_adaptive": ({"nAlphaCorr": 1}, {"adjustTimeStep": True}),
    # maxDeltaT: where the flow turns, setDeltaT sees the previous step's
    # near-zero flux and would take one large step
    "explicit_period_adaptive": ({"nAlphaCorr": 1}, {"adjustTimeStep": True, "maxDeltaT": 0.01}),
    "explicit_spiralling_reversed": ({}, {}),
    "explicit_CrankNicolson_period": ({}, {}),
    "MULESCorr_CrankNicolson_period": (_MULES_CORR, {}),
    "inletOutlet_explicit": ({}, {}),
    "inletOutlet_MULESCorr": (_MULES_CORR, {}),
    "inletOutlet_explicit_CrankNicolson": ({}, {}),
}
# Configurations the neon backend refuses: (alpha solver controls, ddtSchemes
# default, the error message).
REJECTED: dict[str, tuple[Controls, str, str]] = {
    "localEuler": ({}, "localEuler", "localEuler"),
    "extremaCoeff": ({"extremaCoeff": 0.5}, "Euler", "extremaCoeff"),
    "boundaryExtremaCoeff": ({"boundaryExtremaCoeff": 0.5}, "Euler", "boundaryExtremaCoeff"),
    "smoothLimiter": ({"smoothLimiter": 0.5}, "Euler", "smoothLimiter"),
}
INLET_OUTLET_REGIMES = [name for name in REGIMES if name.startswith("inletOutlet_")]
# The isoAdvector dict (advectorVoF's time-dependent flux) per regime that has one.
FLUX_MODULATION: dict[str, Controls] = {
    "explicit_period_adaptive": {"period": 0.3},
    "explicit_spiralling_reversed": {"spirallingFlow": 0.15, "reverseTime": 0.1},
    "explicit_CrankNicolson_period": {"period": 0.3},
    "MULESCorr_CrankNicolson_period": {"period": 0.3},
}
# The ddtSchemes entries per regime that changes them.
DDT_SCHEMES: dict[str, Mapping[str, str]] = {
    "explicit_CrankNicolson_period": {"default": "CrankNicolson 0.9"},
    "MULESCorr_CrankNicolson_period": {"default": "CrankNicolson 0.9"},
    "inletOutlet_explicit_CrankNicolson": {"default": "CrankNicolson 0.9"},
}
# Regimes run with two alpha solves per step, and the second solve's flux factor.
TWO_PASS_RESCALE: dict[str, Union[float, None]] = {
    "explicit_nAlphaCorr1": None,
    "explicit_subCycles2": None,
    "MULESCorr_prevCorr_subCycles2": None,
    "explicit_CrankNicolson_period": 0.5,
    "inletOutlet_explicit_CrankNicolson": -0.5,
}
BOUND_SLACK = {
    name: 1e-4 if controls.get("MULESCorr") else 1e-8 for name, (controls, _) in REGIMES.items()
}
# incompressibleVoF holds the flux fixed and steps with a fixed deltaT.
FIXED_DT_REGIMES = [
    name for name in REGIMES if name != "explicit_adaptive" and name not in FLUX_MODULATION
]
NEON_ATOL = {
    name: MULES_CORR_ATOL if controls.get("MULESCorr") else 1e-10
    for name, (controls, _) in REGIMES.items()
}
EXECUTORS = ["Serial", "CPU", "GPU"]


def _stage(regime: str, dest: Path) -> Path:
    """Copy the case, mesh it, and apply the regime through the dictionary writers."""
    shutil.copytree(CASE, dest)
    if regime in INLET_OUTLET_REGIMES:
        _open_box(dest)
    _preprocess(dest)
    alpha_controls, control_dict_entries = REGIMES[regime]
    fv_solution = pyf.dictionary.read(str(dest / "system" / "fvSolution"))
    alpha_dict = fv_solution.subDict("solvers").subDict("alpha.water")
    for key, value in alpha_controls.items():
        alpha_dict.set(key, value)
    if regime in FLUX_MODULATION:
        # subDictOrAdd hands out a copy: fill a dictionary and set it as a whole.
        modulation = pyf.dictionary()
        for key, value in FLUX_MODULATION[regime].items():
            modulation.set(key, value)
        fv_solution.set("isoAdvector", modulation)
    fv_solution.write(str(dest / "system" / "fvSolution"))
    control_dict = pyf.dictionary.read(str(dest / "system" / "controlDict"))
    for key, value in control_dict_entries.items():
        control_dict.set(key, value)
    control_dict.write(str(dest / "system" / "controlDict"))
    # A scheme spec is two tokens, which DictFile writes verbatim.
    fv_schemes = DictFile(dest / "system" / "fvSchemes")
    for key, value in DDT_SCHEMES.get(regime, {}).items():
        fv_schemes.set(("ddtSchemes", key), value)
    fv_schemes.write()
    return dest


def _open_box(case: Path) -> None:
    """Let the flow through the walls, alpha ``inletOutlet``, the disc near the outflow."""
    velocity = DictFile(case / "0" / "U")
    velocity.set(("boundaryField", "walls", "value"), "uniform (1 0.5 0)")
    velocity.write()
    alpha = DictFile(case / "0" / "alpha.water")
    # inletOutlet takes its type from the sign of phi per face: empty air where
    # the flux enters, zero gradient where it leaves.
    alpha.set(
        ("boundaryField", "walls"),
        {"type": "inletOutlet", "inletValue": "uniform 0", "value": "uniform 0"},
    )
    alpha.write()
    disc = DictFile(case / "system" / "discDict")
    disc.set("centre", INLET_OUTLET_DISC_CENTRE)
    disc.write()


def _stage_rejected(name: str, dest: Path) -> Path:
    """Copy and mesh the closed case with a configuration the neon backend refuses."""
    shutil.copytree(CASE, dest)
    _preprocess(dest)
    alpha_controls, ddt_scheme, _ = REJECTED[name]
    fv_solution = pyf.dictionary.read(str(dest / "system" / "fvSolution"))
    alpha_dict = fv_solution.subDict("solvers").subDict("alpha.water")
    for key, value in alpha_controls.items():
        alpha_dict.set(key, value)
    fv_solution.write(str(dest / "system" / "fvSolution"))
    fv_schemes = DictFile(dest / "system" / "fvSchemes")
    fv_schemes.set(("ddtSchemes", "default"), ddt_scheme)
    fv_schemes.write()
    return dest


def _preprocess(case: Path) -> None:
    neofoam = Path(sys.executable).with_name("neofoam")
    completed = subprocess.run(
        [str(neofoam), "preprocess", str(case)], capture_output=True, text=True, timeout=TIMEOUT
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]


def _run_worker(arguments: list[str], out: Path) -> AdvectionResult:
    """Run a worker script that saves ``times`` and ``alpha`` to ``out``."""
    completed = subprocess.run(
        [sys.executable, *arguments, str(out)], capture_output=True, text=True, timeout=TIMEOUT
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]
    with np.load(out) as saved:
        return AdvectionResult(saved["times"], saved["alpha"], np.empty(0))


@functools.cache
def _gpu_available() -> bool:
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import neon._neon as nn; nn.initialize(['probe']); nn.GPUExecutor(); nn.finalize()",
        ],
        env={**os.environ, "FOAM_SIGFPE": "false"},
        capture_output=True,
        timeout=120.0,
    )
    return probe.returncode == 0


def _run_incompressible_vof(case: Path) -> AdvectionResult:
    """incompressibleVoF's alpha solve, the flow frozen (``_incompressible_vof_alpha_worker``)."""
    return _run_worker([str(REFERENCE_WORKER), str(case)], case / "reference.npz")


def _run_two_passes(case: Path, backend: str, rescale: Union[float, None]) -> AdvectionResult:
    """The backend on Serial with two alpha solves per step (``_two_pass_worker.py``)."""
    arguments = [str(TWO_PASS_WORKER), str(case), backend, "Serial", str(rescale).lower()]
    return _run_worker(arguments, case / "twoPasses.npz")


def _without_flux_modulation(case: Path) -> Path:
    """``case`` with its ``isoAdvector`` dict removed: the flux is held constant."""
    fv_solution = pyf.dictionary.read(str(case / "system" / "fvSolution"))
    fv_solution.remove("isoAdvector")
    fv_solution.write(str(case / "system" / "fvSolution"))
    return case


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    """A fresh copy of the regime's case, staged (meshed, configured) once per module."""
    staged: dict[str, Path] = {}

    def copy(regime: str) -> Path:
        if regime not in staged:
            staged[regime] = _stage(regime, tmp_path_factory.mktemp(regime) / "case")
        destination = tmp_path_factory.mktemp(regime) / "case"
        shutil.copytree(staged[regime], destination)
        return destination

    return copy


@pytest.fixture(scope="module")
def openfoam_reference(stage: Callable[[str], Path]) -> Callable[[str], AdvectionResult]:
    """The openfoam backend's run of the regime, once per module: the neon tests' reference."""
    results: dict[str, AdvectionResult] = {}

    def run(regime: str) -> AdvectionResult:
        if regime not in results:
            results[regime] = advect_in_subprocess(stage(regime), "openfoam", timeout=TIMEOUT)
        return results[regime]

    return run


@pytest.mark.parametrize("regime", FIXED_DT_REGIMES)
def test_openfoam_backend_reproduces_incompressible_vof_alpha(
    stage: Callable[[str], Path], regime: str
) -> None:
    """The openfoam backend advances alpha exactly as incompressibleVoF's alpha solve does."""
    reference = _run_incompressible_vof(stage(regime))

    result = advect_in_subprocess(stage(regime), "openfoam", timeout=TIMEOUT)

    assert_allclose(result.times, [0.0, 0.1, 0.2], rtol=0, atol=1e-12, err_msg=regime)
    assert_allclose(result.times, reference.times, rtol=0, atol=1e-12, err_msg=regime)
    assert_allclose(result.alpha, reference.alpha, rtol=0, atol=1e-12, err_msg=regime)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("regime", list(REGIMES))
def test_neon_backend_matches_openfoam_backend(
    stage: Callable[[str], Path],
    openfoam_reference: Callable[[str], AdvectionResult],
    regime: str,
    executor: str,
) -> None:
    """The neon backend reproduces the openfoam backend on every executor."""
    if executor == "GPU" and not _gpu_available():
        pytest.skip("no GPU executor available on this host")
    reference = openfoam_reference(regime)

    result = advect_in_subprocess(stage(regime), "neon", executor, timeout=TIMEOUT)

    label = f"{regime} on {executor}"
    assert_allclose(result.times, reference.times, rtol=1e-12, atol=0, err_msg=label)
    assert_allclose(result.alpha, reference.alpha, rtol=0, atol=NEON_ATOL[regime], err_msg=label)


@pytest.mark.parametrize("regime", [name for name in REGIMES if name not in INLET_OUTLET_REGIMES])
def test_openfoam_backend_conserves_alpha_volume(stage: Callable[[str], Path], regime: str) -> None:
    """The alpha volume of the closed box is the same at every write time."""
    result = advect_in_subprocess(stage(regime), "openfoam", timeout=TIMEOUT)

    volumes = result.alpha @ result.cell_volumes
    assert_allclose(volumes, volumes[0], rtol=1e-12, atol=0, err_msg=regime)


@pytest.mark.parametrize("regime", list(REGIMES))
def test_openfoam_backend_keeps_alpha_bounded(stage: Callable[[str], Path], regime: str) -> None:
    """alpha stays in [0, 1] up to the MULES limiter's remainder."""
    result = advect_in_subprocess(stage(regime), "openfoam", timeout=TIMEOUT)

    slack = BOUND_SLACK[regime]
    assert result.alpha.min() >= -slack, f"{regime}: min alpha {result.alpha.min():.3e}"
    assert result.alpha.max() <= 1 + slack, f"{regime}: max alpha {result.alpha.max():.3e}"


def test_openfoam_backend_time_dependent_flux_matches_prescribed_velocity(
    stage: Callable[[str], Path],
) -> None:
    """``isoAdvector { period }`` scales the flux as a velocity ``U0 cos(2 pi t/period)`` does."""
    regime = "explicit_period_adaptive"
    velocity_case = _without_flux_modulation(stage(regime))
    period = str(FLUX_MODULATION[regime]["period"])
    reference = _run_worker(
        [str(VELOCITY_WORKER), str(velocity_case), period, *map(str, U0)],
        velocity_case / "velocity.npz",
    )

    result = advect_in_subprocess(stage(regime), "openfoam", timeout=TIMEOUT)

    assert_allclose(result.times, reference.times, rtol=1e-12, atol=0, err_msg=regime)
    assert_allclose(result.alpha, reference.alpha, rtol=0, atol=1e-12, err_msg=regime)


@pytest.mark.parametrize("regime", list(TWO_PASS_RESCALE))
def test_neon_backend_matches_openfoam_backend_with_two_passes_per_step(
    stage: Callable[[str], Path], regime: str
) -> None:
    """Every alpha solve of a step starts from the old time, and phiCN blends the step's fluxes."""
    rescale = TWO_PASS_RESCALE[regime]
    reference = _run_two_passes(stage(regime), "openfoam", rescale)

    result = _run_two_passes(stage(regime), "neon", rescale)

    label = f"{regime}, two passes per step"
    assert_allclose(result.times, reference.times, rtol=1e-12, atol=0, err_msg=label)
    assert_allclose(result.alpha, reference.alpha, rtol=0, atol=NEON_ATOL[regime], err_msg=label)


@pytest.mark.parametrize("name", list(REJECTED))
def test_neon_backend_rejects_what_its_kernels_do_not_implement(tmp_path: Path, name: str) -> None:
    """The run stops with NotImplementedError naming the setting."""
    case = _stage_rejected(name, tmp_path / "case")

    with pytest.raises(RuntimeError, match=f"NotImplementedError: .*{REJECTED[name][2]}"):
        advect_in_subprocess(case, "neon", timeout=TIMEOUT)
