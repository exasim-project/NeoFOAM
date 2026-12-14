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

import os
import re
import subprocess
from pathlib import Path

import pytest

from neofoam.tooling.casebuild import block_mesh, from_template, patch

from .comparison_helpers import NEON_PRESSURE_AMG, SOLVERS, run_solver

# Disable OpenFOAM floating-point exception trapping for in-process runs;
# the solver constructs intermediate fields whose deltas legitimately
# underflow on the first iteration.
os.environ["FOAM_SIGFPE"] = ""


def _extract_solving_lines(log: str) -> list[str]:
    return [line.strip() for line in log.splitlines() if "Solving for" in line]


def _extract_residual_fields(log: str) -> list[str]:
    pattern = re.compile(r"Solving for (\w+),")
    return pattern.findall(log)


_HOTROOM = Path(__file__).parent.parent.parent.parent / "tutorials" / "hotRoom"


def _hotroom(dest: Path) -> Path:
    """Build the meshed hotRoom at ``dest`` with the comparison's end time; return it."""
    case = (
        from_template(_HOTROOM)
        | block_mesh()
        | patch(
            "system/controlDict",
            {
                "endTime": 1000.0,
                "writeControl": "adjustable",
                "writeInterval": 200.0,
                "writePrecision": 16,
            },
        )
    ).build_at(dest)

    # setFields has no casebuild step yet.
    result = subprocess.run(
        ["setFields", "-case", str(case.path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"setFields failed: {result.stderr}"
    return case.path


@pytest.fixture(scope="module")
def native_output(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The log of buoyantBoussinesqPimpleFoam on the hotRoom, run once for every solver."""
    native_case = _hotroom(tmp_path_factory.mktemp("hotRoom_native_solver"))
    native_log = native_case / "solver.log"
    with open(native_log, "w") as f:
        result = subprocess.run(
            ["buoyantBoussinesqPimpleFoam", "-case", str(native_case)],
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        )
    assert result.returncode == 0, (
        f"buoyantBoussinesqPimpleFoam failed with returncode {result.returncode}"
    )
    return native_log.read_text()


@pytest.mark.parametrize("solver", SOLVERS)
def test_hotRoom_solver_comparison(tmp_path: Path, solver: str, native_output: str) -> None:
    """Compare a framework solver + boussinesq vs buoyantBoussinesqPimpleFoam."""
    custom_case = _hotroom(tmp_path / "hotRoom_custom_solver")

    custom_log = custom_case / "solver.log"
    run_solver(solver, custom_case, log_file=custom_log, ginkgo_config=NEON_PRESSURE_AMG)

    custom_output = custom_log.read_text() if custom_log.exists() else ""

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
