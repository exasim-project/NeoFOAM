# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleFluidNeoN against OpenFOAM's pimpleFoam on a non-orthogonal mesh.

``CAVITY_SKEWED`` is the lid-driven cavity sheared by half its height (faces 27 degrees
off the cell-centre line) with ``corrected`` laplacian/snGrad and
``nNonOrthogonalCorrectors 2``. The pressure equation then defers the non-orthogonal part of
its flux to the source, and pimpleFoam's ``phi = phiHbyA - pEqn.flux()`` adds it back
(``faceFluxCorrection``); a flux without it is not divergence free, and the velocity of the
next step is built on it. Dropping it leaves ``U`` off by 5e-2 of its peak and ``p`` by 0.3
after the 10 steps compared here. Both sides are read at the end time, ``0.05``: a run
that wrote nothing has no such directory and fails the read instead of comparing ``0/``.

Both solvers run in their own process on identical copies (one ``Foam::Time``/Kokkos
runtime per process) with every linear solve at ``tolerance 1e-13, relTol 1e-13``, so they
differ by round-off growth alone: 2e-13 (U) and 1.4e-12 (p) of the field's peak. The bound
is 1e-8 of the peak, as in the other parity tests of the solver. ``p`` is compared relative
to its value in the reference cell, the level the closed cavity leaves free.
"""

from __future__ import annotations

import pytest
from _cases.cpp import CASES
from _compare import assert_close
from _helpers import Run, run
from _helpers import solver as external_solver
from _solver_cases import solve_neon_case

from neofoam.tooling.casebuild import Pipeline, block_mesh, patch

#: The case's pRefCell.
REF_CELL = 0
#: Round-off growth over the 10 steps is 1.4e-12 of the peak at most (see above).
TOL = 1e-8
END_TIME = 0.05

#: ``CASES["setup_pimple"]`` sheared in x by half its height: the lid is shifted 0.05 m, so the
#: faces between cell rows are 27 degrees off the cell-centre line. pimpleFoam runs 10 steps
#: of its 0.005 s, without relaxation or residualControl.
CAVITY_SKEWED: Pipeline = (
    CASES["setup_pimple"]
    | patch(
        "system/blockMeshDict",
        vertices="((0 0 0) (0.1 0 0) (0.15 0.1 0) (0.05 0.1 0)"
        " (0 0 0.1) (0.1 0 0.1) (0.15 0.1 0.1) (0.05 0.1 0.1))",
    )
    | patch("system/controlDict", application="pimpleFoam", endTime=0.05, writeInterval=10)
    | patch(
        "system/fvSchemes",
        **{
            "laplacianSchemes.default": "Gauss linear corrected",
            "snGradSchemes.default": "corrected",
        },
        remove=[
            "laplacianSchemes.laplacian(nu,U)",
            "laplacianSchemes.laplacian(rAUfNF,p)",
            "laplacianSchemes.laplacian(rAUf,p)",
        ],
    )
    | patch(
        "system/fvSolution",
        **{"PIMPLE.nOuterCorrectors": 1, "PIMPLE.nNonOrthogonalCorrectors": 2},
        remove=["relaxationFactors", "PIMPLE.residualControl"],
    )
    | block_mesh()
)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Run]:
    """pimpleFoam's and the NeoN solver's run, each on a copy of its own."""
    solvers = {"openfoam": external_solver("pimpleFoam"), "neon": solve_neon_case}
    base = tmp_path_factory.mktemp("cavitySkewed")
    return {
        name: run(CAVITY_SKEWED.build_at(base / name), solver) for name, solver in solvers.items()
    }


@pytest.mark.parametrize("field", ["U", "p"])
def test_neon_non_orthogonal_cavity_matches_pimpleFoam(runs: dict[str, Run], field: str) -> None:
    reference = runs["openfoam"].at(END_TIME)[field]

    result = runs["neon"].at(END_TIME)[field]

    if field == "p":
        reference = reference - reference[REF_CELL]
        result = result - result[REF_CELL]
    assert_close(
        result, reference, TOL, f"cavitySkewed: {field}, pimpleFoam vs incompressibleFluidNeoN"
    )
