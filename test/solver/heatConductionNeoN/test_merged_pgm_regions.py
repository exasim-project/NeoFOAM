# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupled blocks with NeoN's MergedPgm (AMG) as every region's linear solver (``multiRun``).

``mergedPgmSerial`` writes ``AMG`` into ``system/amg.json`` (a Ginkgo CG with a
MergedPgm multigrid, scale correction on, as the GPU cases use) over the coupledBlocks
tutorial as the ``configFile`` of both regions' ``T``, on the Serial executor. multiRun solves each
region on a thread of its own, so MergedPgm's host kernels run off the thread that
initialised Kokkos, which may not start a Kokkos::Threads kernel. ``min_coarse_rows``
2 lets the 12 and 30 cell blocks coarsen. The steady profile and its ``T_TOL`` (2.5e-9 of
the peak) are ``test_coupled_blocks``'. The run is a process of its own (``_helpers.run``).
"""

from pathlib import Path
from typing import Any

import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import COUPLED_BLOCKS

from neofoam.tooling.casebuild import patch, write
from solver.heatConductionNeoN._runs import build_meshed, solve_coupled
from solver.heatConductionNeoN.test_coupled_blocks import STEADY_T, T_TOL


def _relaxed_jacobi(max_iters: int) -> dict[str, Any]:
    """A Ginkgo ``Ir`` of *max_iters* iterations, relaxed 0.9, Jacobi-preconditioned."""
    return {
        "type": "solver::Ir",
        "relaxation_factor": 0.9,
        "solver": {"type": "preconditioner::Jacobi", "max_block_size": 1},
        "criteria": [{"type": "Iteration", "max_iters": max_iters}],
    }


# a Ginkgo CG preconditioned by one V cycle of NeoN's MergedPgm multigrid
AMG = {
    "type": "solver::Cg",
    "preconditioner": {
        "type": "solver::Multigrid",
        "max_levels": 10,
        "min_coarse_rows": 2,
        "mg_level": [
            {
                "type": "neon::MergedPgm",
                "merge_levels": 1,
                "deterministic": True,
                "skip_sorting": True,
                "scale_correction": True,
            }
        ],
        "pre_smoother": [_relaxed_jacobi(2)],
        "post_uses_pre": True,
        "coarsest_solver": _relaxed_jacobi(8),
        "cycle": "v",
        "default_initial_guess": "zero",
        "criteria": [{"type": "Iteration", "max_iters": 1}],
    },
    "criteria": [{"type": "Iteration", "max_iters": 1000}, "neon::l1ScaledResidual"],
}
# T solved by system/amg.json, NeoN's MergedPgm
AMG_T = {
    "solver": "Ginkgo",
    "configFile": "system/amg.json",
    "l1ScaledResidual": True,
    "tolerance": 1e-12,
    "relTol": 0,
}
OVERLAYS = {
    "mergedPgmSerial": COUPLED_BLOCKS
    | write("system/amg.json", AMG)
    | patch("system/controlDict.yaml", executor="Serial")
    | patch("system/left/fvSolution", {"solvers.T": AMG_T})
    | patch("system/right/fvSolution", {"solvers.T": AMG_T}),
}


@pytest.mark.parametrize("overlay", list(OVERLAYS))
def test_merged_pgm_regions_reach_the_steady_profile(tmp_path: Path, overlay: str) -> None:
    case = build_meshed(OVERLAYS[overlay], tmp_path / "case", "left", "right")

    computed = run(case, solve_coupled)

    for region in ("left", "right"):
        assert_close(computed.regions[region].T, STEADY_T[region], T_TOL, f"{overlay}/{region} T")
