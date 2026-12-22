# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoN runtime init step builds the executor the configuration asks for.

``create_fields`` used to call ``create_adapter_run_time`` with no executor at
all, so every run silently took the binding's ``Serial`` default and there was no
way to ask for another one. The executor now comes from the ``executor`` entry of
``system/controlDict`` (:func:`neofoam.solver.neon_runtime.requested_executor`),
the same entry the C++ solvers read.

An unknown name must reach NeoFOAM's C++ executor factory and fail with the
configured name in the diagnostic. Run only initialization in a subprocess
because the native fatal error aborts the process.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _helpers import run

from neofoam.solver.incompressibleFluidNeoN.create_fields import create_init
from neofoam.solver.neon_runtime import ensure_neon_initialized
from neofoam.tooling.casebuild import block_mesh, patch
from solver.incompressibleFluidNeoN._regex_case import regex_solver_keys_case


def initialize_neon() -> None:
    argv = ["incompressibleFluidNeoN"]
    ensure_neon_initialized(argv)
    runner = create_init(case_dir=Path.cwd())
    runner.argv = argv
    runner.run()


def test_neon_runtime_uses_the_requested_executor(tmp_path: Path) -> None:
    """The configured name reaches createExecutor, and an unknown one fails init."""
    case = (
        regex_solver_keys_case()
        | patch("system/controlDict", executor="NoSuchExecutor")
        | block_mesh()
    ).build_at(tmp_path / "executorSelection")

    with pytest.raises(pytest.fail.Exception, match='unknown Executor: "NoSuchExecutor"'):
        run(case, initialize_neon)
