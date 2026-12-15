# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN's surface tension against native interFoam on a stationary 2-D droplet.

The case (``STATIONARY_DROPLET``) is a 2 mm water cylinder in air at the centre of an
8 mm box, 40 x 40 cells (R/dx = 10), without gravity, ``sigma 0.07``. The walls are noSlip /
fixedFluxPressure; the top is the open ``atmosphere`` with patch types NeoN and OpenFOAM
evaluate identically (``p_rgh`` fixedValue 0, ``U`` zeroGradient), which also gives p_rgh its
reference level (closed domains are not ported). ``setAlphaField`` cuts the initial volume
fractions exactly, so the interface starts sharp and the droplet should stay at rest: the
pressure jump balances the surface tension and the remaining velocity is the spurious current
of the CSF model. ``deltaT 2e-5`` is a fifth of the capillary time-step limit
``sqrt(rho_avg dx^3/(2 pi sigma))``; 200 steps reach ``t = 4e-3``.

Measures, both solvers, at the end time: the Laplace pressure ``mean p_rgh(r < R/2) -
mean p_rgh(r > 3R/2)`` against ``sigma/R`` with ``R`` the radius of the initial water
volume, and the peak spurious velocity; one run per executor serves the four checks.
The CSF curvature ``-div(nHatf)`` of a two-cell interface is too small
at R/dx = 10: interFoam's jump is 14.7% under ``sigma/R`` (9.6% at R/dx = 20), so the physical
check is loose (20%) and the strict one is the agreement with interFoam. Measured, the same on
Serial, CPU and GPU: jump 29.9007 vs interFoam's 29.9009 Pa (sigma/R 35.04), peak |U| 0.19889
vs 0.19927 m/s, relL2 alpha.water 2.9e-6, p_rgh 1.1e-5, U 2.0e-3. The ceilings are about 10x
the measured jump and peak differences and 2.5-3x the relL2 (as in ``test_damBreak_comparison``).
The fields cannot agree to round-off: the linear solvers stop at different iterates (Ginkgo vs
OpenFOAM), and the spurious currents are the velocity's whole content.
"""

from dataclasses import dataclass

import numpy as np
import pytest
from _helpers import run_solver

from neofoam.tooling.casebuild import CaseDir, patch, run

from .vof_neon_cases import STATIONARY_DROPLET

_END_TIME = "0.004"
_SIGMA = 0.07
_THICKNESS = 2e-4  # the one-cell z extent of the blockMeshDict
_CENTRE = np.array([0.004, 0.004])

# The droplet's Laplace pressure may fall short of sigma/R by interFoam's -14.7% and some.
_LAPLACE_RTOL = 0.2
# NeoN vs interFoam (measured: 7e-6, 1.9e-3; relL2 x2.5-3).
_JUMP_RTOL = 1e-4
_SPURIOUS_RTOL = 1.5e-2
_CEILINGS = {"alpha.water": 8.5e-6, "p_rgh": 2.9e-5, "U": 5.2e-3}


@dataclass(frozen=True)
class _Measures:
    """The end-time measures of one solver run."""

    jump: float
    spurious: float


@dataclass(frozen=True)
class _Comparison:
    """Both runs on one executor: their measures, sigma/R and the fields' relL2."""

    executor: str
    neon: _Measures
    native: _Measures
    laplace: float
    rel_l2: dict[str, float]


def _radius(alpha: np.ndarray) -> float:
    """The radius of the water cylinder that ``alpha`` holds."""
    cell_volume = 8e-3 * 8e-3 * _THICKNESS / alpha.size
    return float(np.sqrt(alpha.sum() * cell_volume / (np.pi * _THICKNESS)))


def _droplet_measures(case: CaseDir, centres: np.ndarray, radius: float) -> _Measures:
    """The Laplace pressure and the peak |U| at the end time."""
    p_rgh, velocity = (case.read_field(name, time=_END_TIME) for name in ("p_rgh", "U"))
    distance = np.linalg.norm(centres[:, :2] - _CENTRE, axis=1)
    jump = p_rgh[distance < 0.5 * radius].mean() - p_rgh[distance > 1.5 * radius].mean()
    return _Measures(float(jump), float(np.linalg.norm(velocity, axis=1).max()))


def _rel_l2(case: CaseDir, native: CaseDir) -> dict[str, float]:
    rel_l2: dict[str, float] = {}
    for name in _CEILINGS:
        ours, theirs = (
            case.read_field(name, time=_END_TIME),
            native.read_field(name, time=_END_TIME),
        )
        rel_l2[name] = float(np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
    return rel_l2


@pytest.fixture(scope="module", params=["Serial", "CPU", "GPU"])
def droplet(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> _Comparison:
    """The droplet run with incompressibleVoFNeoN on the executor and with interFoam."""
    executor: str = request.param
    # interFoam ignores the executor.
    case = (
        STATIONARY_DROPLET
        | run("postProcess", "-func", "writeCellCentres")
        | patch("system/controlDict", executor=executor)
    ).build_at(tmp_path_factory.mktemp(f"droplet_{executor}") / "base")
    centres, alpha = (case.read_field(name, time="0") for name in ("C", "alpha.water"))
    radius = _radius(alpha)

    neon = run_solver("incompressibleVoFNeoN", case, timeout=1200).case
    native = run_solver("interFoam", case, timeout=1200).case

    comparison = _Comparison(
        executor=executor,
        neon=_droplet_measures(neon, centres, radius),
        native=_droplet_measures(native, centres, radius),
        laplace=_SIGMA / radius,
        rel_l2=_rel_l2(neon, native),
    )
    print(comparison)
    return comparison


def test_stationary_droplet_jump_approximates_the_laplace_pressure(droplet: _Comparison) -> None:
    np.testing.assert_allclose(
        droplet.neon.jump,
        droplet.laplace,
        rtol=_LAPLACE_RTOL,
        err_msg=f"droplet/{droplet.executor}",
    )


def test_stationary_droplet_jump_matches_interFoam(droplet: _Comparison) -> None:
    np.testing.assert_allclose(
        droplet.neon.jump,
        droplet.native.jump,
        rtol=_JUMP_RTOL,
        err_msg=f"droplet/{droplet.executor}",
    )


def test_stationary_droplet_spurious_current_matches_interFoam(droplet: _Comparison) -> None:
    np.testing.assert_allclose(
        droplet.neon.spurious,
        droplet.native.spurious,
        rtol=_SPURIOUS_RTOL,
        err_msg=f"droplet/{droplet.executor}",
    )


def test_stationary_droplet_fields_stay_within_the_ceilings(droplet: _Comparison) -> None:
    # Written as "not <=" so that a NaN relL2 is reported, not passed.
    exceeded = {
        name: value for name, value in droplet.rel_l2.items() if not value <= _CEILINGS[name]
    }

    assert not exceeded, f"droplet/{droplet.executor}: relL2 above ceiling {exceeded}"
