# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The regex-keyed case, composed as a one-file delta over ``CASES["setup_pimple"]``.

Only ``system/fvSolution`` differs from the laminar lid-driven cavity the other
runs here use, so one ``patch`` turns its literal entries into regex-keyed ones.
Every per-field lookup then goes through an OpenFOAM regex keyword except the
``p`` solver, which stays literal so a run shows the two are told apart: p is
solved with PCG+diagonal (Jacobi+Cg) and U with the regex entry's PBiCGStab+DILU
(Ilu+Bicgstab).
"""

from __future__ import annotations

from _cases.cpp import CASES

from neofoam.tooling.casebuild import Pipeline, patch


def _solver(solver: str, preconditioner: str, max_iter: int) -> dict[str, object]:
    """One ``solvers`` entry at the cavity's tight tolerance."""
    return {
        "solver": solver,
        "preconditioner": preconditioner,
        "tolerance": 1e-13,
        "relTol": 1e-13,
        "maxIter": max_iter,
        "l1ScaledResidual": "true",
    }


def regex_solver_keys_case() -> Pipeline:
    """``lid_driven_cavity_20x20`` with its ``system/fvSolution`` keyed by regex."""
    return CASES["setup_pimple"] | patch(
        "system/fvSolution",
        {
            "solvers.p": _solver("PCG", "diagonal", 5000),
            'solvers."(U|k|epsilon)"': _solver("PBiCGStab", "DILU", 1000),
            'solvers.".*Final"': _solver("PCG", "diagonal", 5000),
            # whole block, in the order the regex entries come first
            "relaxationFactors": {
                "equations": {'"(U|k|epsilon)"': 0.7, "UFinal": 1},
                "fields": {'"p"': 0.3, "pFinal": 1},
            },
            'PIMPLE.residualControl."(p|U)"': {"tolerance": 1e-6, "relTol": 0},
        },
        remove=[
            "solvers.pFinal",
            "solvers.U",
            "solvers.UFinal",
            "PIMPLE.residualControl.p",
            "PIMPLE.residualControl.U",
        ],
    )
