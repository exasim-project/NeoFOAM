# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field-by-field comparison: incompressibleFluid[NeoN] (PIMPLE) vs native pimpleFoam.

Each framework solver and pimpleFoam run on the bundled ``tutorials/pitzDaily`` case
for a short time interval. The volScalar/volVectorField outputs are loaded from disk
and compared numerically; the solvers should match to round-off. Every linear solve of
every run, pimpleFoam's included, is converged (``relTol 0``, ``tolerance 1e-12``), so
solvers with different linear solvers end at the same iterate.

incompressibleFluidNeoN solves ``p`` with :data:`NEON_PRESSURE_AMG` (the GAMG mapping
stalls) and cannot reach that bound on this case. With every solve converged to 1e-13 it
differs by ~1e-2 in ``k``/``epsilon`` after one step, coming from the ``corrected``
laplacian of the turbulence equations (U and p match to 1e-12, and ``uncorrected``
matches in every field). Past that, round-off parity needs the same converged iterate
on both sides, which the tutorial's ``relTol 0.01``/``0.1`` does not give: NeoN's
multigrid CG and Jacobi Richardson stop at other iterates than GAMG and smoothSolver.
"""

import subprocess
from pathlib import Path

import pytest

from neofoam.tooling.casebuild import block_mesh, from_template, patch

from .comparison_helpers import (
    NEON_PRESSURE_AMG,
    compare_solver_fields,
    converge_linear_solves,
    run_solver,
)

FIELDS_TO_COMPARE = [
    ("U", "volVectorField"),
    ("p", "volScalarField"),
    ("k", "volScalarField"),
    ("epsilon", "volScalarField"),
]


@pytest.mark.parametrize(
    "solver",
    [
        "incompressibleFluid",
        pytest.param(
            "incompressibleFluidNeoN",
            marks=pytest.mark.xfail(
                strict=True,
                reason="NeoN's corrected laplacian in k/epsilon differs from pimpleFoam by "
                "~1e-2 after one step; loose relTol also stops at other iterates (docstring)",
            ),
        ),
    ],
)
def test_pitzDaily_solver_comparison(tmp_path: Path, solver: str) -> None:
    """Compare a framework solver against native pimpleFoam on pitzDaily."""
    repo_root = Path(__file__).parent.parent.parent.parent
    source_case = repo_root / "tutorials" / "pitzDaily"

    end_time = 0.01
    write_interval = 0.01

    # Build cases using casebuild pipeline
    test_case_custom = (
        from_template(source_case)
        | block_mesh()
        | patch(
            "system/controlDict",
            {
                "endTime": end_time,
                "writeControl": "adjustable",
                "writeInterval": write_interval,
            },
        )
    ).build_at(tmp_path / "pitzDaily_custom_solver")

    test_case_native = (
        from_template(source_case)
        | block_mesh()
        | patch(
            "system/controlDict",
            {
                "endTime": end_time,
                "writeControl": "adjustable",
                "writeInterval": write_interval,
            },
        )
    ).build_at(tmp_path / "pitzDaily_native_solver")

    for case in (test_case_custom, test_case_native):
        converge_linear_solves(case.path)
    run_solver(solver, test_case_custom.path, ginkgo_config=NEON_PRESSURE_AMG)

    # Run native solver
    result = subprocess.run(
        ["pimpleFoam", "-case", str(test_case_native.path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"pimpleFoam failed: {result.stderr}"

    # Compare fields
    all_match, failed_fields, failed_details = compare_solver_fields(
        test_case_custom.path,
        test_case_native.path,
        FIELDS_TO_COMPARE,
        rtol=1e-10,
        atol=1e-15,
    )

    if not all_match:
        parts = []
        for fname in failed_fields:
            max_abs, max_rel = failed_details.get(fname, (float("nan"), float("nan")))
            parts.append(f"{fname}(abs={max_abs:.3e}, rel={max_rel:.3e})")
        pytest.fail("Field values differ between solvers: " + ", ".join(parts))
