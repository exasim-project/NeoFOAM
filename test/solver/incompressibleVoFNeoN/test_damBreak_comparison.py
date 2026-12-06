# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN against native interFoam on ``tutorials/damBreak``, per executor.

Both cases are the tutorial (blockMesh + setFields) with ``sigma 0`` (gravity alone; the
``sigma`` variant keeps the tutorial's 0.07) and a fixed ``deltaT 1e-3`` (the adaptive step is
``test_damBreak_adaptive_time_step``'s), so both take the same 50 steps to ``t = 0.05``,
compared every 0.01. The NeoN solver runs in a subprocess per executor: Kokkos and
``Foam::Time`` initialise once per process.

Both solvers use a diagonal instead of the tutorial's DIC ``p_rgh`` preconditioner. NeoN
maps DIC to Ginkgo's ``Ic``. Its ParIc factorisation takes the square root of the
diagonal, which is negative in the ``laplacian(rAUf, p_rgh)`` matrix, so it produces NaN.
That shows up as a floating-point trap on the host, an illegal memory access on CUDA, and
~640 CG iterations per solve when FPE trapping is off (OpenFOAM's DIC-PCG needs ~20).
Both also solve the MULESCorr predictor with diagonal PBiCGStab instead of the tutorial's
``smoothSolver``, which NeoN maps to Ginkgo's Ir and OpenFOAM runs as symGaussSeidel.

The fields cannot agree to round-off, for two documented reasons:

* **Linear-solver tolerance.** ``p_rgh`` is solved to ``relTol 0.05`` (``p_rghFinal``
  ``relTol 0``, ``tolerance 1e-7``) and the MULESCorr predictor to ``1e-8`` by Ginkgo in
  NeoN and by OpenFOAM's own solvers, which stop at different iterates. Tightening all
  tolerances to 1e-14 in both solvers cuts the alpha.water and p_rgh differences at
  ``t = 0.05`` by 20x and 50x (to 6e-7 and 4e-6), so these are solver-tolerance gaps.
* **Boundary conditions.** The ``atmosphere`` patch is NeoN's: ``totalPressure`` on
  ``p_rgh`` is a fixedValue at ``p0`` (OpenFOAM subtracts ``0.5*rho*|U|^2`` on inflow
  faces) and ``pressureInletOutletVelocity`` on ``U`` is zeroGradient (OpenFOAM fixes the
  tangential inflow component to zero). With tight tolerances ``U`` still differs by 7e-4,
  which is this gap: the air the falling column draws in through the patch.

The ceilings are the largest relL2 measured over the five write times, times 3 (margin
for Ginkgo-version and executor round-off; Jacobi-CG gives the same fields to 3 digits on
Serial, CPU and GPU).

**Common boundary conditions** (``commonBCs``). The same run with the atmosphere set to
patch types both codes evaluate identically, applied to both cases: ``p_rgh`` fixedValue 0
(what NeoN's context-free ``totalPressure`` already is, and the tutorial's value wherever
no air enters) and ``U`` zeroGradient (what NeoN maps ``pressureInletOutletVelocity`` to,
and that patch's outflow branch); ``alpha.water`` keeps inletOutlet, which NeoN evaluates
with ``phi`` (``test/algorithms/vof/test_inlet_outlet_parity.py``), and the walls keep noSlip,
fixedFluxPressure and zeroGradient. So only interFoam's side changes. With all solver
tolerances at 1e-14 the U difference at ``t = 0.05`` falls to 1.1e-4 (tutorial BCs: 7e-4),
alpha.water to 2e-8 and p_rgh to 5e-7. What is left of U is not tolerance: the first step
agrees to 6e-13, and from the second step on the difference sits in the cells under the
atmosphere patch (nu = 0 leaves it unchanged; an upwind div(rhoPhi,U) shrinks it 5x).
At the default tolerances below, alpha.water differs as much as with the tutorial BCs, while
the largest p_rgh and U differences are 3.6x and 2.8x smaller, so their ceilings (again 3x
the largest relL2 measured) are tighter than the tutorial ones.

**Surface tension** (``commonBCs_sigma``). commonBCs with the tutorial's ``sigma 0.07``: the
Brackbill CSF force joins the face force in both codes. Ceilings again 3x the largest relL2
measured.

**CrankNicolson** (``commonBCs_CrankNicolson``). commonBCs with ``ddt(alpha) CrankNicolson
0.9``. alphaEqn.H takes ``ocCoeff`` from the second step on and advects with ``phiCN =
cnCoeff*phi + (1 - cnCoeff)*phi.oldTime()``; on a static mesh ``phi.oldTime()`` is ``phi``
when the alpha equation first reads it in a step, so interFoam's own fields equal its
Euler fields to round-off (U and p_rgh byte for byte at ``t = 0.05``), and so do NeoN's.
The variant runs the blended-flux path of both codes against each other under the
commonBCs ceilings; it cannot tell a missing off-centring from a present one.

**p_rgh relaxation** (``commonBCs_p_rghFinal_relaxed``). commonBCs with ``relaxationFactors
{ fields { p_rgh 0.5; p_rghFinal 0.7; } }``. With one outer corrector every pass is final, so
interFoam's ``p_rgh.relax()`` takes ``p_rghFinal`` alone, after each PISO corrector; ``p_rgh``
makes ``pimple.loop()`` store the previous iterate. A solver that skipped the relaxation, took
``p_rgh`` instead or took ``p_rghFinal`` on the last PISO corrector only would miss interFoam
by far more than the ceilings.
"""

import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import pytest

from neofoam.io import DictFile

from ..incompressibleVoF.comparison_helpers import (
    SubjectSolver,
    run_dambreak_comparison,
    set_common_atmosphere,
)

_END_TIME = 0.05
_WRITE_INTERVAL = 0.01
_DELTA_T = 1e-3

# Measured max relL2 over t = 0.01..0.05, the same on every executor:
#   alpha.water 1.95e-6, p_rgh 4.21e-6, U 7.19e-4 (x3 = ceiling).
_CEILINGS = {"alpha.water": 5.9e-6, "p_rgh": 1.3e-5, "U": 2.2e-3}

# commonBCs, measured the same way: alpha.water 1.95e-6, p_rgh 1.18e-6, U 2.58e-4 (x3).
_COMMON_BC_CEILINGS = {"alpha.water": 5.9e-6, "p_rgh": 3.6e-6, "U": 7.8e-4}

# commonBCs with sigma 0.07, measured the same way: alpha.water 2.22e-6, p_rgh 1.13e-6,
# U 2.91e-4 (x3).
_SIGMA_CEILINGS = {"alpha.water": 6.7e-6, "p_rgh": 3.4e-6, "U": 8.8e-4}

# p_rgh makes pimple.loop() store p_rgh's previous iterate; p_rghFinal relaxes.
_P_RGH_FINAL_RELAXED = {"p_rgh": 0.5, "p_rghFinal": 0.7}

# commonBCs with p_rghFinal 0.7, measured the same way: alpha.water 3.67e-7, p_rgh 1.17e-6,
# U 1.25e-4 (x3). Without nfb.relax the same run differs by 2.9e-2, 5.0e-2 and 0.97; with
# p_rgh's 0.5 by 5.9e-2, 9.2e-2 and 1.7; with p_rghFinal on the last PISO corrector only
# (0.5 before) by 2.2e-3, 3.6e-3 and 6.8e-2.
_RELAXED_CEILINGS = {"alpha.water": 1.1e-6, "p_rgh": 3.5e-6, "U": 3.8e-4}


class _Variant(NamedTuple):
    """One comparison: atmosphere BCs, sigma, ddt(alpha), ceilings, p_rgh field factors."""

    common_bcs: bool
    sigma: float
    ddt_alpha: Optional[str]
    ceilings: dict[str, float]
    p_rgh_relaxation: Optional[dict[str, float]] = None


VARIANTS = {
    "tutorialBCs": _Variant(False, 0, None, _CEILINGS),
    "commonBCs": _Variant(True, 0, None, _COMMON_BC_CEILINGS),
    "commonBCs_sigma": _Variant(True, 0.07, None, _SIGMA_CEILINGS),
    # See the docstring: CrankNicolson gives commonBCs' fields, so commonBCs' ceilings.
    "commonBCs_CrankNicolson": _Variant(True, 0, "CrankNicolson 0.9", _COMMON_BC_CEILINGS),
    "commonBCs_p_rghFinal_relaxed": _Variant(
        True, 0, None, _RELAXED_CEILINGS, _P_RGH_FINAL_RELAXED
    ),
}


def _prepare(executor: str, variant: _Variant) -> Callable[[Path], None]:
    """sigma, fixed deltaT, the NeoN executor (interFoam ignores it), common matrix solvers."""

    def prepare(case: Path) -> None:
        if variant.common_bcs:
            set_common_atmosphere(case)
        if variant.ddt_alpha is not None:
            schemes = DictFile(case / "system" / "fvSchemes")
            schemes.set(("ddtSchemes", "ddt(alpha)"), variant.ddt_alpha)
            schemes.write()
        transport = DictFile(case / "constant" / "transportProperties")
        transport.set("sigma", variant.sigma)
        transport.write()
        control = DictFile(case / "system" / "controlDict")
        control.set("adjustTimeStep", "no")
        control.set("deltaT", _DELTA_T)
        control.set("executor", executor)
        control.write()
        solution = DictFile(case / "system" / "fvSolution")
        for name in ("p_rgh", "p_rghFinal"):
            solution.set(("solvers", name, "preconditioner"), "diagonal")
        solution.set(("solvers", '"alpha.water.*"', "solver"), "PBiCGStab")
        solution.set(("solvers", '"alpha.water.*"', "preconditioner"), "diagonal")
        for name, factor in (variant.p_rgh_relaxation or {}).items():
            solution.set(("relaxationFactors", "fields", name), factor)
        solution.write()

    return prepare


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_damBreak_matches_interFoam_within_the_solver_tolerance(
    executor: str, name: str, tmp_path: Path
) -> None:
    variant = VARIANTS[name]
    run_dambreak_comparison(
        tutorial_name="damBreak",
        native_solver="interFoam",
        work_dir=tmp_path / f"damBreak_neon_{executor}_{name}",
        times=(_END_TIME, _WRITE_INTERVAL),
        subject=SubjectSolver(
            name="incompressibleVoFNeoN",
            command=[sys.executable, "-m", "neofoam.cli.app", "solver", "incompressiblevofneon"],
            prepare_case=_prepare(executor, variant),
            rel_l2_ceilings=variant.ceilings,
        ),
    )
