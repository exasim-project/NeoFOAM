# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF kernels throw on a decomposed mesh, on every rank.

Their boundary loops take a boundary face for one of a non-coupled patch; on a processor
face OpenFOAM uses the neighbour rank's cell instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from neofoam.tooling.casebuild import run, write

from ._case import parity_case

_UNSUPPORTED = "coupled (processor) patches are not supported"

# binding -> the kernel its error names
KERNELS = {
    "upwind_flux": "upwindAlphaFlux",
    "vanleer_flux": "vanLeerAlphaFlux",
    "interface_nhatf": "computeNHatf",
    "interface_compression_velocity": "interfaceCompressionVelocity",
    "add_interface_compression_flux": "addInterfaceCompressionFlux",
    "mules_explicit_solve": "mulesExplicitSolve",
    "mules_correct": "mulesCorrect",
    "linear_interpolate": "linearInterpolate",
}


@pytest.fixture(scope="module")
def errors(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str | None]]:
    """What every binding raised, by rank, on the 5x5x5 cube split in two along x."""
    case = (
        parity_case("cartesian_nx5")
        | write(
            "system/decomposeParDict",
            {"numberOfSubdomains": 2, "method": "simple", "coeffs": {"n": "(2 1 1)"}},
        )
        | run("decomposePar")
        | run(sys.executable, str(Path(__file__).parent / "_refusal_worker.py"), np=2)
    ).build_at(tmp_path_factory.mktemp("parallel") / "case")
    return [json.loads((case.path / f"errors_{rank}.json").read_text()) for rank in range(2)]


@pytest.mark.parametrize("binding, kernel", KERNELS.items())
def test_vof_binding_refuses_processor_patches(
    errors: list[dict[str, str | None]], binding: str, kernel: str
) -> None:
    expected = f"RuntimeError: {kernel}: {_UNSUPPORTED}"
    assert [rank[binding] for rank in errors] == [expected, expected]
