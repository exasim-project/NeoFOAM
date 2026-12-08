# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Log-level comparison: incompressibleFluid[NeoN] + boussinesq vs native solver.

Runs each NeoFOAM solver and OpenFOAM's
``buoyantBoussinesqPimpleFoam`` on the bundled ``tutorials/hotRoom`` and
checks that the same equations are solved in the same order — same
"Solving for <field>" lines, same total count. A field-by-field
numerical comparison is too tight a tolerance for buoyancy-driven flow
(non-linear coupling amplifies small ordering/relaxation differences),
so the log-equivalence check is the source-branch's chosen acceptance
criterion.
"""

import re
from pathlib import Path

import pytest
from _helpers import FPE_TRAP_OFF, run_solver, run_utility
from _templates.control import run_for

from neofoam.tooling.casebuild import CaseDir, block_mesh, from_template

from .comparison_helpers import NEON_PRESSURE_AMG, SOLVERS, use_linear_solver

#: The bundled hotRoom, meshed, run to 1000 s and written every 200 s.
HOT_ROOM = (
    from_template(Path(__file__).parents[3] / "tutorials" / "hotRoom")
    | block_mesh()
    | run_for(1000.0, every=200.0)
)


def _extract_solving_lines(log: str) -> list[str]:
    return [line.strip() for line in log.splitlines() if "Solving for" in line]


def _extract_residual_fields(log: str) -> list[str]:
    pattern = re.compile(r"Solving for (\w+),")
    return pattern.findall(log)


def _hot_room(dest: Path) -> CaseDir:
    case = HOT_ROOM.build_at(dest)
    run_utility("setFields", case)  # setFields has no casebuild step yet
    return case


@pytest.fixture(scope="module")
def native_output(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The log of buoyantBoussinesqPimpleFoam on the hotRoom, run once for every solver."""
    case = _hot_room(tmp_path_factory.mktemp("native") / "hotRoom")
    return run_solver("buoyantBoussinesqPimpleFoam", case).stdout


@pytest.mark.parametrize("solver", SOLVERS)
def test_hotRoom_solver_comparison(tmp_path: Path, solver: str, native_output: str) -> None:
    """Compare a framework solver + boussinesq vs buoyantBoussinesqPimpleFoam."""
    case = _hot_room(tmp_path / "hotRoom")
    use_linear_solver(solver, case.path, NEON_PRESSURE_AMG)

    # The solver builds intermediate fields whose deltas legitimately underflow on the
    # first iteration, so its run has the floating-point trap off.
    custom_output = run_solver(solver, case, env=FPE_TRAP_OFF).stdout

    custom_fields = _extract_residual_fields(custom_output)
    native_fields = _extract_residual_fields(native_output)

    assert len(custom_fields) > 0, (
        f"Custom solver did not solve any equations.\nLog:\n{custom_output}"
    )

    assert custom_fields == native_fields, (
        f"Solved fields differ.\n"
        f"Custom: {custom_fields}\n"
        f"Native: {native_fields}\n\n"
        f"Custom log:\n{custom_output}\n\n"
        f"Native log:\n{native_output}"
    )

    custom_solving = _extract_solving_lines(custom_output)
    native_solving = _extract_solving_lines(native_output)

    assert len(custom_solving) == len(native_solving), (
        f"Number of solving lines differs.\n"
        f"Custom ({len(custom_solving)}):\n"
        + "\n".join(custom_solving)
        + f"\n\nNative ({len(native_solving)}):\n"
        + "\n".join(native_solving)
    )
