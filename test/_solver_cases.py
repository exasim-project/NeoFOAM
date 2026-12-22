# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Plain Python solver callables for integration tests that read a Run."""

from collections.abc import Callable
from pathlib import Path

from _helpers import Run, _time_directories

from neofoam.solver.incompressibleFluid import run as fluid
from neofoam.solver.incompressibleFluidNeoN import run as fluid_neon
from neofoam.solver.incompressibleVoF import run as vof
from neofoam.tooling.casebuild import CaseDir


def _solve(entry_point: Callable[..., object], name: str) -> Run:
    case = CaseDir(Path.cwd())
    initial = set(_time_directories(case.path))
    log = case.path / f"log.{name}"
    entry_point([name], log_file=log)
    written = set(_time_directories(case.path)) - initial
    return Run(case, log.read_text(errors="replace"), "", 0, max(written or initial))


def solve_fluid_case() -> Run:
    return _solve(fluid, "incompressibleFluid")


def solve_neon_case() -> Run:
    return _solve(fluid_neon, "incompressibleFluidNeoN")


def solve_vof_case() -> Run:
    return _solve(vof, "incompressibleVoF")


FLUID_SOLVERS = {
    "incompressibleFluid": solve_fluid_case,
    "incompressibleFluidNeoN": solve_neon_case,
}
