# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN's surface tension against native interFoam on a stationary 2-D droplet.

The case (``cases/stationaryDroplet``) is a 2 mm water cylinder in air at the centre of an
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

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from neofoam.io import DictFile

from ..incompressibleFluid.comparison_helpers import read_internal_fields

_CASE = Path(__file__).parent / "cases" / "stationaryDroplet"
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


def _run(command: list[str], case: Path, log_name: str) -> None:
    log_path = case / f"log.{log_name}"
    with log_path.open("w") as log:
        completed = subprocess.run(
            command,
            cwd=case,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=1200,
        )
    assert completed.returncode == 0, (
        f"{log_name} failed in {case}:\n{log_path.read_text()[-4000:]}"
    )


def _staged(work_dir: Path) -> Path:
    """The meshed case with the cut initial alpha.water and the cell centres in 0/C."""
    case = work_dir / "base"
    shutil.copytree(_CASE, case)
    shutil.copytree(case / "0.orig", case / "0")
    for command in (["blockMesh"], ["setAlphaField"], ["postProcess", "-func", "writeCellCentres"]):
        _run(command, case, command[0])
    return case


def _radius(alpha: np.ndarray) -> float:
    """The radius of the water cylinder that ``alpha`` holds."""
    cell_volume = 8e-3 * 8e-3 * _THICKNESS / alpha.size
    return float(np.sqrt(alpha.sum() * cell_volume / (np.pi * _THICKNESS)))


def _droplet_measures(case: Path, centres: np.ndarray, radius: float) -> _Measures:
    """The Laplace pressure and the peak |U| at the end time."""
    fields = read_internal_fields(case, case / _END_TIME, ["p_rgh", "U"])
    p_rgh, velocity = fields["p_rgh"], fields["U"]
    distance = np.linalg.norm(centres[:, :2] - _CENTRE, axis=1)
    jump = p_rgh[distance < 0.5 * radius].mean() - p_rgh[distance > 1.5 * radius].mean()
    return _Measures(float(jump), float(np.linalg.norm(velocity, axis=1).max()))


def _rel_l2(case: Path, native: Path) -> dict[str, float]:
    names = list(_CEILINGS)
    ours = read_internal_fields(case, case / _END_TIME, names)
    theirs = read_internal_fields(native, native / _END_TIME, names)
    return {
        name: float(np.linalg.norm(ours[name] - theirs[name]) / np.linalg.norm(theirs[name]))
        for name in names
    }


@pytest.fixture(scope="module", params=["Serial", "CPU", "GPU"])
def droplet(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> _Comparison:
    """The droplet run with incompressibleVoFNeoN on the executor and with interFoam."""
    executor: str = request.param
    base = _staged(tmp_path_factory.mktemp(f"droplet_{executor}"))
    neon, native = base.parent / "neon", base.parent / "interFoam"
    shutil.copytree(base, neon)
    shutil.copytree(base, native)
    control = DictFile(neon / "system" / "controlDict")
    control.set("executor", executor)
    control.write()
    initial = read_internal_fields(base, base / "0", ["C", "alpha.water"])
    radius = _radius(initial["alpha.water"])

    _run([sys.executable, "-m", "neofoam.cli.app", "solver", "incompressiblevofneon"], neon, "neon")
    _run(["interFoam"], native, "interFoam")

    comparison = _Comparison(
        executor=executor,
        neon=_droplet_measures(neon, initial["C"], radius),
        native=_droplet_measures(native, initial["C"], radius),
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
