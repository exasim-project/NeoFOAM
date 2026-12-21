# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``system/fvSolution`` keyed by OpenFOAM regular expressions, on the NeoN path.

OpenFOAM lets the ``solvers`` / ``relaxationFactors`` / ``residualControl`` entries
be keyed by a regex — ``"(U|k|epsilon)"``, ``".*Final"`` — and resolves a field
name against those patterns at lookup time. The NeoN backend copies the dictionary
into NeoN's hash map, so the patterns have to be resolved by NeoFOAM; stored
verbatim (as they were) every per-field lookup missed and the run died with a bare
``IndexError: unordered_map::at`` naming neither the field nor the dictionary.

The case (``_regex_case.regex_solver_keys_case``) keys everything but the ``p``
solver by regex and gives the two solvers different Ginkgo mappings, so the
per-solve residual report — which prints what each ``fvSolution`` entry mapped to
— shows *which* entry a field resolved to, not merely that one was found.

Runs go through a subprocess: NeoN/Kokkos keep per-process global
state that does not survive a second in-process run, and the resolution happens
inside the C++ runtime, so a run is where the selection is observable.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _helpers import run as run_case
from _solver_cases import solve_neon_case

from neofoam.tooling.casebuild import block_mesh, patch
from solver.incompressibleFluidNeoN._regex_case import regex_solver_keys_case

# Two time steps (deltaT 0.005) — enough to reach the first and the final outer
# corrector, i.e. both the base and the *Final solver lookups.
END_TIME = 0.01


@pytest.mark.slow
def test_regex_solver_key_selects_its_settings(tmp_path: Path) -> None:
    """U resolves to the regex entry's solver, p to its own literal entry."""
    case = (
        regex_solver_keys_case() | patch("system/controlDict", endTime=END_TIME) | block_mesh()
    ).build_at(tmp_path / "regexSolverKeys")

    neon = run_case(case, solve_neon_case)

    # "(U|k|epsilon)" is PBiCGStab + DILU; the literal p entry is PCG + diagonal.
    assert "Ilu+Bicgstab:  Solving for Ux" in neon.log()
    assert "Jacobi+Cg:  Solving for p" in neon.log()
