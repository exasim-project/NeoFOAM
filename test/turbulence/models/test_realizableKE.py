# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""realizableKE loads the turbulenceProperties of the mesh region it is instantiated on.

``_templates.fluid.MESH_REGIONS`` gives the default region a laminar and the region
``solid`` a RAS ``constant/<region>/turbulenceProperties``, so the simulation type
tells which file was read.
"""

from pathlib import Path

import pytest
from _templates.fluid import MESH_REGIONS

from neofoam.turbulence.models import realizableKE


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return MESH_REGIONS.build_at(tmp_path_factory.mktemp("meshRegions") / "case").path


@pytest.mark.parametrize(("mesh_region", "expected"), [("solid", "RAS"), ("region0", "laminar")])
def test_realizableKE_loads_the_mesh_region_s_dictionary(
    case: Path, mesh_region: str, expected: str
) -> None:
    runtime = realizableKE.instantiate(case, mesh_region=mesh_region)

    assert runtime.config.simulationType == expected
