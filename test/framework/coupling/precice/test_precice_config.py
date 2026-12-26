# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A ``type: precice`` coupling of ``system/coupling.yaml``: a region's coupling through preCICE.

Reads region ``a``'s coupling (``_regions.region_coupling``); needs no pyprecice (imported at
the first coupling test).
No ``__init__.py`` here: the directory would shadow pyprecice's ``precice``.
"""

from typing import Any

import pytest
from framework.coupling.precice._regions import region_coupling
from pydantic import ValidationError

from neofoam.framework.coupling import CouplingConfig, PreciceCouplingConfig
from neofoam.framework.coupling.precice import PreciceBackend
from neofoam.framework.types import Placement
from neofoam.tooling.casebuild import CaseDir, Pipeline, empty, write

NATIVE = {
    "name": "thermal",
    "exchanges": ["wall"],
    "convergence": [{"type": "relative", "data": "T", "limit": 1.0e-5}],
}
WALL = {"name": "wall", "ports": {"b": "interface", "c": "interface"}}


def _precice(**changed: Any) -> dict[str, Any]:
    """Region ``a``'s ``coupling.yaml`` as data, its preCICE coupling's entries ``changed``."""
    data = region_coupling("a")
    data["couplings"][0].update(changed)
    return data


@pytest.fixture
def pipeline() -> Pipeline:
    """The case of region ``a``: its preCICE coupling alone."""
    return empty() | write("system/coupling.yaml", region_coupling("a"))


def test_a_precice_coupling_couples_its_region_in_one_loop(case: CaseDir) -> None:
    coupling = CouplingConfig.load(case_dir=case.path).participant_exchanges(["a"], None)["a"]

    (loop,) = coupling.loops
    assert coupling.ports == ("interface",)
    assert (loop.name, loop.placement_of("a")) == ("precice", Placement(("solve",)))


def test_a_precice_coupling_couples_its_region_through_a_precice_backend(case: CaseDir) -> None:
    coupling = CouplingConfig.load(case_dir=case.path).participant_exchanges(["a"], None)["a"]

    assert isinstance(coupling.backend, PreciceBackend)
    assert (coupling.backend.participant, coupling.backend.meshes) == ("A", {"interface": "A-Mesh"})


def test_a_precice_coupling_needs_no_exchanges_and_no_native_loop(case: CaseDir) -> None:
    config = CouplingConfig.load(case_dir=case.path)

    assert (config.exchanges, config.loops()) == ([], [])


def test_coupling_config_finds_its_precice_coupling(case: CaseDir) -> None:
    config = CouplingConfig.load(case_dir=case.path)

    assert isinstance(config.precice(), PreciceCouplingConfig)


def test_a_precice_coupling_of_a_region_the_case_does_not_run_raises(case: CaseDir) -> None:
    config = CouplingConfig.load(case_dir=case.path)

    with pytest.raises(ValueError, match=r"couples region a, which is not in \['b'\]"):
        config.participant_exchanges(["b"], None)


def test_a_precice_coupling_beside_a_native_one_couples_each_region_once() -> None:
    data = _precice()
    data["exchanges"] = [WALL]
    data["couplings"].append(NATIVE)

    couplings = CouplingConfig.model_validate(data).participant_exchanges(["a", "b", "c"], None)

    assert couplings["a"].backend is not None
    assert (couplings["b"].backend, couplings["b"].group) == (None, ("b", "c"))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_precice(type="openfoam"), r"couplings.0\n.*unknown coupling type 'openfoam'"),
        (_precice(meshes={}), r"couplings.0.meshes\n.*at least 1 item"),
        (_precice(mesh={"x": "y"}), r"couplings.0.mesh\n.*Extra inputs"),
        (
            _precice(wraps={"b": {"operations": ["solve"]}}),
            r"places its op in the regions \['b'\]; it couples region a only",
        ),
        (
            {"couplings": _precice()["couplings"] * 2},
            r"a case couples one region through preCICE",
        ),
        (
            {
                "exchanges": [WALL],
                "couplings": [*_precice()["couplings"], {**NATIVE, "name": "precice"}],
            },
            r"two coupling loops are named 'precice'",
        ),
        (
            {
                "exchanges": [{"name": "wall", "ports": {"a": "other", "c": "interface"}}],
                "couplings": [*_precice()["couplings"], NATIVE],
            },
            r"region a couples natively and through preCICE",
        ),
        (
            _precice(meshes={"interface": {"edge": "A-Edges"}}),
            "couplings.0.meshes.interface",
        ),
    ],
    ids=[
        "unknown-type",
        "no-meshes",
        "typo",
        "wraps-another-region",
        "two-precice-couplings",
        "duplicate-loop-name",
        "region-native-and-precice",
        "mesh-of-an-unknown-entity",
    ],
)
def test_coupling_config_rejects_a_broken_precice_coupling(
    data: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        CouplingConfig.model_validate(data)


def test_a_precice_coupling_gives_a_patch_s_face_and_point_data_a_mesh_each() -> None:
    meshes = {"interface": {"face": "A-Faces", "point": "A-Points"}}
    config = CouplingConfig.model_validate(_precice(meshes=meshes))
    coupling = config.participant_exchanges(["a"], None)["a"]

    (loop,) = coupling.loops
    assert loop.exchanges == ("A-Faces+A-Points",)
    assert isinstance(coupling.backend, PreciceBackend)
    assert coupling.backend.meshes == meshes
