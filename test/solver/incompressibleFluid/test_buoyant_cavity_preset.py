# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A laminar + Boussinesq case advances one step end to end.

Regression for the ``laminar`` + ``boussinesq`` run blocker: the energy equation
(``boussinesq.solve_energy``) reads the turbulence model's ``nut()``. On
``incompressibleFluid`` every model is built through the pybFoam fallback handle,
whose ``has_nut()`` is always ``True`` (the OpenFOAM laminar model exposes an eddy
viscosity that is identically zero), so ``solve_energy`` computes
``alphat = nut/Prt = 0`` and ``alpha_eff = nu/Pr`` — the correct molecular thermal
diffusivity. This test builds the smallest complete laminar-Boussinesq case
(:func:`buoyant_cavity`) on the ``CAVITY_3X3`` cavity mesh and runs a single step; the
original blocker crashed on step 1 during the time loop. incompressibleFluidNeoN runs
the same case files through its own Boussinesq model.

Meshing via blockMesh (native OpenFOAM utility).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _helpers import FPE_TRAP_OFF, run_solver
from _templates.meshes import CAVITY_3X3

from neofoam.tooling.casebuild import block_mesh, configs, empty, patch

from .case_presets import buoyant_cavity
from .comparison_helpers import NEON_PRESSURE_AMG, SOLVERS, use_linear_solver


@pytest.mark.parametrize("solver", SOLVERS)
def test_laminar_boussinesq_advances_one_step(tmp_path: Path, solver: str) -> None:
    case = (
        empty()
        | configs(*buoyant_cavity(end_time=0.001, delta_t=0.001))
        | patch("system/controlDict", writePrecision=16)
        | block_mesh(CAVITY_3X3)
    ).build_at(tmp_path / "buoyant_cavity")

    # The buoyancy configs land on disk alongside pimple's (the case is complete).
    expected = {
        "constant/g",
        "0/T",
        "0/p_rgh",
        "0/alphat",
    }
    on_disk = {str(p.relative_to(case.path)) for p in case.path.rglob("*") if p.is_file()}
    assert expected <= on_disk, f"missing: {expected - on_disk}"

    # The contract: native laminar + boussinesq advances one step. Before the fix
    # this raised AttributeError in solve_energy during the time loop.
    # Boussinesq builds intermediate fields whose first-iteration deltas legitimately
    # underflow, so the run has the floating-point trap off (as ``test_hotRoom_comparison``).
    use_linear_solver(solver, case.path, NEON_PRESSURE_AMG)
    run = run_solver(solver, case, env=FPE_TRAP_OFF)
    output = run.stdout

    # The energy equation actually solved (the code path that used to crash).
    assert "Solving for T" in output, f"energy equation did not run.\nLog:\n{output}"

    # run.time falls back to the initial 0 when the solver wrote no time directory.
    assert run.time == pytest.approx(0.001), (
        f"solver wrote no time directory — it did not advance.\nLog:\n{output}"
    )
