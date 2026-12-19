# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF kernels on a decomposed mesh: they throw on every rank, but for the velocity update.

Their boundary loops take a boundary face for one of a non-coupled patch; on a processor
face OpenFOAM uses the neighbour rank's cell instead. ``update_velocity_buoyant`` needs only
the face's flux, so it must match OpenFOAM there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from neofoam.tooling.casebuild import run, write

from ._case import parity_case

_UNSUPPORTED = "coupled (processor) patches are not supported"

# binding -> the kernel its error names
KERNELS = {
    "interface_nhatf": "computeNHatf",
    "interface_compression_velocity": "interfaceCompressionVelocity",
    "add_interface_compression_flux": "addInterfaceCompressionFlux",
    "mules_explicit_solve": "mulesExplicitSolve",
    "mules_correct": "mulesCorrect",
    "interface_curvature": "interfaceCurvature",
    "sn_grad_into": "snGradInto",
}


@pytest.fixture(scope="module")
def two_rank_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The results of ``_two_rank_worker`` on the 5x5x5 cube split in two along x."""
    case = (
        parity_case("cartesian_nx5")
        | write(
            "system/decomposeParDict",
            {"numberOfSubdomains": 2, "method": "simple", "coeffs": {"n": "(2 1 1)"}},
        )
        | run("decomposePar")
        | run(sys.executable, str(Path(__file__).parent / "_two_rank_worker.py"), np=2)
    ).build_at(tmp_path_factory.mktemp("parallel") / "case")
    return case.path


@pytest.mark.parametrize("binding, kernel", KERNELS.items())
def test_vof_binding_refuses_processor_patches(
    two_rank_case: Path, binding: str, kernel: str
) -> None:
    errors = [json.loads((two_rank_case / f"errors_{rank}.json").read_text()) for rank in range(2)]

    expected = f"RuntimeError: {kernel}: {_UNSUPPORTED}"
    assert [rank[binding] for rank in errors] == [expected, expected]


@pytest.mark.parametrize("rank", [0, 1])
def test_update_velocity_buoyant_matches_openfoam_on_two_ranks(
    two_rank_case: Path, rank: int
) -> None:
    result, expected = np.load(two_rank_case / f"velocity_{rank}.npy")

    np.testing.assert_array_equal(result, expected)
