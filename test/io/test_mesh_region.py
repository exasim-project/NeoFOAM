# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A config of an OpenFOAM mesh region reads the region's file, and the case's controlDict.

The case (``_templates.fluid.MESH_REGIONS``) gives the default region and the region
``solid`` different ``constant/turbulenceProperties`` and ``system/setFields.yaml``, and
``solid`` a decoy ``system/solid/controlDict``: the case's ``controlDict`` is the only one
a region reads.
"""

from pathlib import Path
from typing import Any, Callable

import pytest
from _templates.fluid import MESH_REGIONS

from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.io import mesh_region_kwargs, region_file, region_path
from neofoam.preprocess import SetFieldsConfig
from neofoam.turbulence.config import TurbulencePropertiesConfig


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return MESH_REGIONS.build_at(tmp_path_factory.mktemp("meshRegions") / "case").path


def _simulation_type(config: Any) -> Any:
    return config.simulationType


def _default_T(config: Any) -> Any:
    return config.defaults["T"]


def _end_time(config: Any) -> Any:
    return config.endTime


@pytest.mark.parametrize(
    ("config", "mesh_region", "entry", "expected"),
    [
        (TurbulencePropertiesConfig, "solid", _simulation_type, "RAS"),
        (TurbulencePropertiesConfig, "region0", _simulation_type, "laminar"),
        (SetFieldsConfig, "solid", _default_T, 320),
        (SetFieldsConfig, "region0", _default_T, 300),
        (TimeControlConfig, "solid", _end_time, 7),
    ],
    ids=["constant-solid", "constant-region0", "system-solid", "system-region0", "controlDict"],
)
def test_config_load_reads_the_mesh_region_s_file(
    case: Path, config: Any, mesh_region: str, entry: Callable[[Any], Any], expected: Any
) -> None:
    loaded = config.load(case_dir=case, mesh_region=mesh_region)

    assert entry(loaded) == expected


@pytest.mark.parametrize(
    ("file", "mesh_region", "expected"),
    [
        ("constant/thermalProperties", "solid", "constant/solid/thermalProperties"),
        ("system/fvSolution", "solid", "system/solid/fvSolution"),
        ("system/postProcess.yaml", "solid", "system/solid/postProcess.yaml"),
        ("constant/thermalProperties", "region0", "constant/thermalProperties"),
        ("system/controlDict", "solid", "system/controlDict"),
        ("system/controlDict.yaml", "solid", "system/controlDict.yaml"),
        ("system/coupling.yaml", "solid", "system/coupling.yaml"),
    ],
)
def test_region_file_is_where_the_mesh_region_keeps_it(
    file: str, mesh_region: str, expected: str
) -> None:
    assert region_file(file, mesh_region) == Path(expected)


@pytest.mark.parametrize(
    ("mesh_region", "expected"),
    [("region0", {}), ("solid", {"mesh_region": "solid"})],
)
def test_mesh_region_kwargs_name_only_a_named_region(
    mesh_region: str, expected: dict[str, str]
) -> None:
    assert mesh_region_kwargs(mesh_region) == expected


@pytest.mark.parametrize("mesh_region", ["", ".", "..", "../solid", "fluid/solid"])
def test_region_path_refuses_a_name_that_is_no_directory_name(mesh_region: str) -> None:
    with pytest.raises(ValueError, match="not a directory name"):
        region_path(Path("constant"), mesh_region)
