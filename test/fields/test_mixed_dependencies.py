# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Contract for field-owned BC discovery and late injection on both backends.

Each child owns its Foam::Time. The mesh is shared read-only across scenarios.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from neofoam.tooling.casebuild import block_mesh, copy, from_template


@pytest.fixture(scope="module")
def flux_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cases = Path(__file__).parent / "cases"
    system = copy(cases / "bcComparison/system", "system")
    pipeline = from_template(cases / "fluxDependent") | system | block_mesh()
    return pipeline.build_at(tmp_path_factory.mktemp("flux") / "case").path


@pytest.mark.parametrize("backend", ["pybFoam", "NeoN"])
@pytest.mark.parametrize("scenario", ["discovery", "in_place", "replacement", "missing_flux"])
def test_mixed_dependencies(flux_case: Path, backend: str, scenario: str) -> None:
    worker = Path(__file__).with_name("_mixed_dependencies_worker.py")
    result = subprocess.run(
        [sys.executable, worker, backend, scenario],
        cwd=flux_case,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
