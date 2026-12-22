# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The lid-driven cavity the post-processing end-to-end tests share.

Test-only helper (not shipped). This package's ``test_post_process.py`` and
``test/postprocess/sources``' ``test_sources_e2e.py`` / ``test_residuals_e2e.py`` all run
:func:`cavity` with a checked-in declaration directory copied over it. One copy is what
keeps them from drifting apart, as they already had over ``writePrecision``.
``test/postprocess`` reaches it as ``solver.incompressibleFluid.solved_case`` — pytest puts
``test/`` on ``sys.path`` for both packages.

**``writePrecision 16``.** Every e2e expectation is recomputed from the *written*
time directory, so its ASCII round-trip is the whole error budget; sixteen digits
leave ~1e-16 relative for the tests to put a tolerance around.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from _helpers import run
from _solver_cases import solve_fluid_case
from _templates.meshes import CAVITY_3X3

from neofoam.solver.incompressibleFluid import run as solve_fluid
from neofoam.tooling.casebuild import CaseDir, Pipeline, block_mesh, configs, copy, empty, patch

from .case_presets import lid_driven_cavity


def cavity(*, end_time: float = 0.003, delta_t: float = 0.001) -> Pipeline:
    """The meshed ``CAVITY_3X3`` cavity, by default run for three steps of 0.001 s."""
    return (
        empty()
        | configs(*lid_driven_cavity(end_time=end_time, delta_t=delta_t))
        | patch("system/controlDict", writePrecision=16)
        | block_mesh(CAVITY_3X3)
    )


def built_cavity(
    dest: Path,
    *,
    declarations_dir: Optional[Path] = None,
    end_time: float = 0.003,
    delta_t: float = 0.001,
) -> CaseDir:
    """Build :func:`cavity` at *dest* with *declarations_dir* copied over it, unsolved."""
    pipeline = cavity(end_time=end_time, delta_t=delta_t)
    if declarations_dir is not None:
        pipeline = pipeline | copy(declarations_dir, ".")
    return pipeline.build_at(dest)


def solve_serially(case: CaseDir) -> CaseDir:
    """Run ``incompressibleFluid`` to the end on a copy of *case*; return the solved copy."""
    return run(case, solve_fluid_case).case


def solve_fluid_parallel() -> None:
    solve_fluid(["incompressibleFluid", "-parallel"])
