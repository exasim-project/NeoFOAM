# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The C++ ``neoPimpleFoam`` example runs with either pressure laplacian scheme.

``flux(pEqn)`` throws when a corrected laplacian stored no face flux correction, so
the C++ pressure corrector must opt in before assembly. Both schemes run on the
lid-driven cavity (``test/setup_pimple``) for four steps: the throw (or a missing
linear system) shows up at the first flux reconstruction, so a short run suffices.
The solver runs as a subprocess because NeoN/Kokkos + OpenFOAM keep per-process state.
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
from pathlib import Path

import pytest

from neofoam.tooling.casebuild import block_mesh, from_template, patch

_CASE = Path(__file__).parent.parent / "setup_pimple"


def _cpp_neopimplefoam() -> Path:
    """Find the installed C++ neoPimpleFoam; editable installs keep it in site-packages."""
    binary = Path(
        str(importlib.metadata.distribution("neofoam").locate_file("neofoam/bin/neoPimpleFoam"))
    )
    assert binary.is_file(), f"C++ neoPimpleFoam binary not found at {binary}"
    return binary


@pytest.mark.parametrize("scheme", ["Gauss linear uncorrected", "Gauss linear corrected"])
def test_neoPimpleFoam_runs_with_pressure_laplacian(tmp_path: Path, scheme: str) -> None:
    case = (
        from_template(_CASE)
        | patch("system/controlDict", endTime=0.02)
        | patch("system/fvSchemes", **{"laplacianSchemes.laplacian(rAUf,p)": scheme})
        | block_mesh()
    ).build_at(tmp_path / "cavity")

    result = subprocess.run(
        [str(_cpp_neopimplefoam())],
        cwd=str(case.path),
        env={**os.environ, "FOAM_SIGFPE": "false"},
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, (
        f"neoPimpleFoam with '{scheme}' failed (rc={result.returncode}):\n"
        f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    )
