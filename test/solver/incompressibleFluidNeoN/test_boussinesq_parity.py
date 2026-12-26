# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleFluidNeoN with Boussinesq buoyancy against buoyantBoussinesqPimpleFoam.

Each case runs three times on identical copies: OpenFOAM's ``buoyantBoussinesqPimpleFoam``
(the reference, run here rather than checked in, so it always comes from the installed
OpenFOAM and the case files on disk), ``incompressibleFluidNeoN`` and the pybFoam
``incompressibleFluid`` with its Boussinesq model. Every solver runs in its own subprocess
(one ``Foam::Time``/Kokkos runtime per process); the fields of the case's end time are read
back in the pytest process, so a run that wrote nothing fails the read instead of comparing
``0/``.

The cases are OpenFOAM's hotRoom, laminar with the momentum predictor and in these variants:
k-epsilon with ``alphatJayatillekeWallFunction`` walls and no predictor (also with one
``alphat`` entry for the patch group ``wall``, and started at t = 2 without a ``0/``
directory); laminar with two outer correctors (also with T and p_rgh under-relaxed on the
first); laminar with residualControl on T alone; laminar with an open ceiling
(``prghPressure`` p_rgh, zeroGradient U and T); laminar on the room sheared by half its
height (``hotRoomSkewed``: ``corrected`` laplacian and one non-orthogonal corrector).
And BenardCells (2-D, ``corrected`` laplacian/snGrad). The sheared room needs the
non-orthogonal part of ``p_rghEqn.flux()`` in ``phi``: without it the NeoN run diverges (U 300
times its peak off by the last step). The hotRoom inputs are
``tutorials/hotRoom`` with the edits listed in ``hotroom_cases.py``. They use only schemes
both backends discretise identically: BenardCells' ``limitedLinear`` is not in NeoN, so its
``div(phi,U)`` is ``linearUpwind grad(U)`` and ``div(phi,T)`` ``upwind``. All solvers run with
``tolerance 1e-12, relTol 0``, so each step converges to round-off and the runs differ by
round-off growth alone, measured in units of the field's peak (of ``T - TRef`` for T) at the
last step: hotRoom k-epsilon 2e-11 (U), 3e-11 (T), 6e-12 (p_rgh), 9e-11 (alphat);
BenardCells 1e-10; the laminar hotRooms, whose 600 K heater face makes the momentum
predictor amplify round-off, 3e-9 (U, T, one outer corrector; 7e-9 sheared) and 5e-9 (two);
``p_rgh`` and ``p`` stay below 2e-11 throughout. The bound is ``1e-8`` of the peak, ``3e-8``
for the sheared room, whose 7e-9 leaves too little room for another compiler. The open
ceiling lets the heated air out, so its flow stays ~1000 times weaker (peak |U| 6e-4 m/s) and
the same absolute round-off is 5e-8 of its peak (U; T 2e-8): bound ``1e-7``. Serial runs of
the same binaries are deterministic, so the margins need to cover no run-to-run noise.

The pybFoam model matches in ``U``, ``T`` and ``alphat`` with the k-epsilon closure as
closely, but does not shift ``p`` to ``pRefValue`` in the reference cell as pEqn.H does: its
``p``/``p_rgh`` differ from the native ones by a constant, so they are compared relative to
their reference-cell value, and the other pressure level changes the round-off of the
laminar case to 3e-8 of the peak against OpenFOAM, hence ``1e-7`` for that comparison.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from _compare import assert_close
from _helpers import Run, run
from _helpers import solver as external_solver
from _solver_cases import solve_fluid_case, solve_neon_case

from neofoam.tooling.casebuild import Pipeline, block_mesh, from_template, set_fields

from .hotroom_cases import VARIANTS, hotroom

_CASES = Path(__file__).parent / "cases"
T_REF = 300.0
#: The pRefCell of every case: where the reference value of p is set.
REF_CELL = 0
#: Fractions of the field's peak (see the module docstring for the measured round-off).
TOL = 1e-8
#: Cases whose bound differs from TOL.
CASE_TOL = {"hotRoomOpenCeiling": 1e-7, "hotRoomSkewed": 3e-8}
PYBFOAM_TOL = 1e-7
END_TIME = 6.0
#: Cases whose end time differs from END_TIME.
CASE_END_TIME = {"benardCells": 4.0, "hotRoomRestart": 8.0}
SOLVERS = {
    "openfoam": external_solver("buoyantBoussinesqPimpleFoam"),
    "neon": solve_neon_case,
    "pybfoam": solve_fluid_case,
}

#: (case, field) pairs compared with buoyantBoussinesqPimpleFoam.
NATIVE = [
    *(
        (case, field)
        for case in (
            "hotRoomLaminar",
            "hotRoomOuterCorrectors",
            "hotRoomRelaxed",
            "hotRoomResidualControl",
            "hotRoomSkewed",
            "benardCells",
        )
        for field in ("U", "T", "p_rgh", "p")
    ),
    *(
        (case, field)
        for case in ("hotRoomKEpsilon", "hotRoomWallGroup", "hotRoomRestart")
        for field in ("U", "T", "p_rgh", "p", "alphat")
    ),
    *(("hotRoomOpenCeiling", field) for field in ("U", "T", "p_rgh", "p")),
]

#: (case, field) pairs compared with the pybFoam incompressibleFluid.
PYBFOAM_FIELDS = [
    *(("hotRoomLaminar", field) for field in ("U", "T", "p_rgh", "p")),
    *(("hotRoomKEpsilon", field) for field in ("U", "T", "p_rgh", "p", "alphat")),
]


def _case(name: str) -> Pipeline:
    """The meshed input of case ``name``: a hotRoom variant or a committed case."""
    if name in VARIANTS:
        return hotroom(name) | block_mesh() | set_fields()
    return from_template(_CASES / name) | block_mesh()


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str, str], Run]:
    """``runs(case, solver)``: the solver's run on a copy of its own, each run once on demand."""

    @functools.cache
    def solved(case: str, solver: str) -> Run:
        built = _case(case).build_at(tmp_path_factory.mktemp(case) / solver)
        return run(built, SOLVERS[solver], timeout=1200)

    return solved


def _at_end(runs: Callable[[str, str], Run], case: str, solver: str, field: str) -> np.ndarray:
    """The cell values of ``field`` at the end time of ``case``, ``T``'s about ``T_REF``."""
    values = runs(case, solver).at(CASE_END_TIME.get(case, END_TIME))[field]
    return values - T_REF if field == "T" else values


@pytest.mark.parametrize(("case", "field"), NATIVE)
def test_neon_boussinesq_matches_openfoam(
    runs: Callable[[str, str], Run], case: str, field: str
) -> None:
    reference = _at_end(runs, case, "openfoam", field)

    result = _at_end(runs, case, "neon", field)

    tol = CASE_TOL.get(case, TOL)
    assert_close(
        result, reference, tol, f"{case}: {field} at {CASE_END_TIME.get(case, END_TIME)} s"
    )


@pytest.mark.parametrize(("case", "field"), PYBFOAM_FIELDS)
def test_neon_boussinesq_matches_incompressible_fluid(
    runs: Callable[[str, str], Run], case: str, field: str
) -> None:
    reference = _at_end(runs, case, "pybfoam", field)

    result = _at_end(runs, case, "neon", field)

    if field in ("p", "p_rgh"):
        reference = reference - reference[REF_CELL]
        result = result - result[REF_CELL]
    assert_close(
        result,
        reference,
        PYBFOAM_TOL,
        f"{case}: {field}, incompressibleFluid vs incompressibleFluidNeoN",
    )
