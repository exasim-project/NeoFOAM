# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF kernels throw on a decomposed mesh, on every rank.

Their boundary loops take a boundary face for one of a non-coupled patch; on a processor
face OpenFOAM uses the neighbour rank's cell instead.
"""

from __future__ import annotations

from typing import Any

import pytest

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


@pytest.mark.parametrize("binding, kernel", KERNELS.items())
def test_vof_binding_refuses_processor_patches(
    ranks: list[dict[str, Any]], binding: str, kernel: str
) -> None:
    """On the case split in two (the ``ranks`` fixture)."""
    expected = f"RuntimeError: {kernel}: {_UNSUPPORTED}"
    assert [rank["errors"][binding] for rank in ranks] == [expected, expected]
