# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""potentialFoam tool: its options, the regions it solves, and where Phi is fixed.

The options come from the cases' ``system/preprocess.yaml``, built in ``region_cases``.
The regions check monkeypatches ``solve_region``, so nothing is solved. Where Phi is fixed
is read off the fields createFields.H makes on the blockMesh of ``potential_channel``, whose
``p`` is fixed at the inlet and ``p_rgh`` at the outlet; a pressure without a file is fixed
where ``U`` is not, here at the outlet. The solve itself is checked against the
potentialFoam binary in ``test_potential_foam_binary_parity.py``.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import pybFoam as pyf
import pytest
from pybFoam.meshing import generate_blockmesh

from neofoam.framework.tools import ToolRuntime
from neofoam.tools import potential_foam
from neofoam.tools.potential_foam import PotentialFoamStep, potentialFoamTool, start_fields
from neofoam.tools.run import detect_tools
from neofoam.tools.split_mesh_regions import MeshRegions
from tools.region_cases import potential_case

SPLIT = MeshRegions(names=("air", "solid"))


def _potential_step(**entry: Any) -> Any:
    cfg = PotentialFoamStep(tool="potentialFoam", **entry)
    runtime = ToolRuntime(spec=potentialFoamTool, name="preprocess.potentialFoam", config=cfg)
    return runtime.run_build()[0]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (
            "potential_regions",
            {"regions": ["air"], "pName": "p_rgh", "writephi": True, "backend": "pybFoam"},
        ),
        (
            "potential_channel",
            {"regions": None, "pName": "p_rgh", "writephi": True, "backend": "pybFoam"},
        ),
    ],
)
def test_potential_foam_step_reads_the_options_of_the_case(
    tmp_path: Path, case: str, expected: dict[str, Any]
) -> None:
    case_dir = potential_case(case).build_at(tmp_path / case).path

    (runtime,) = [rt for rt in detect_tools(case_dir) if rt.spec is potentialFoamTool]

    assert runtime.config.model_dump(exclude={"tool"}) == expected


def test_potential_foam_step_defaults_are_the_utilitys() -> None:
    cfg = PotentialFoamStep(tool="potentialFoam")

    assert cfg.model_dump(exclude={"tool"}) == {
        "regions": None,
        "pName": "p",
        "writephi": False,
        "backend": "pybFoam",
    }


@pytest.mark.parametrize(
    ("listed", "prior", "expected"),
    [
        (None, SPLIT, ["air", "solid"]),
        (["air"], SPLIT, ["air"]),
        (None, object(), [None]),
    ],
    ids=["split", "listed", "single-mesh"],
)
def test_potential_foam_solves_the_regions_it_runs_on(
    monkeypatch: pytest.MonkeyPatch, listed: Any, prior: Any, expected: list[Optional[str]]
) -> None:
    solved: list[Optional[str]] = []
    monkeypatch.setattr(
        potential_foam, "solve_region", lambda _time, region, _cfg: solved.append(region)
    )

    _potential_step(regions=listed).initializer({"_foam_time": "TIME", "_prev_mesh": prior})

    assert solved == expected


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("air", Path("system/air/fvSolution")),
        ("region0", Path("system/fvSolution")),
        (None, Path("system/fvSolution")),
    ],
    ids=["named", "region0", "single-mesh"],
)
def test_potential_foam_reads_the_fv_solution_of_the_region(
    monkeypatch: pytest.MonkeyPatch, region: Optional[str], expected: Path
) -> None:
    read: list[Path] = []
    monkeypatch.setattr(potential_foam.pyf, "createMesh", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        potential_foam,
        "solve_potential_flow",
        lambda _mesh, fv_solution, *_: read.append(fv_solution),
    )

    potential_foam.solve_region("TIME", region, PotentialFoamStep(tool="potentialFoam"))

    assert read == [expected]


@pytest.fixture
def channel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The Time of a copy of ``potential_channel``, with its blockMesh written."""
    case = potential_case("potential_channel").build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)
    arguments = pyf.argList(["potentialFoam"])
    time = pyf.Time(arguments)
    generate_blockmesh(time, pyf.dictionary.read("system/blockMeshDict"))
    yield time  # the Time keeps a reference to the argList: both live for the test


@pytest.mark.parametrize(
    ("p_name", "fixed"),
    [("p_rgh", "outlet"), ("p", "inlet"), ("p_without_file", "outlet")],
)
def test_start_fields_fix_phi_where_the_pressure_p_name_is_fixed(
    channel: Any, p_name: str, fixed: str
) -> None:
    mesh = pyf.createMesh(channel)  # the fields live on it

    fields = start_fields(mesh, p_name)

    boundary = fields.potential.boundaryFieldRef()
    types = {boundary[i].name(): boundary[i].type() for i in range(len(boundary))}
    expected = {"inlet": "zeroGradient", "outlet": "zeroGradient", "walls": "zeroGradient"}
    assert types == {**expected, fixed: "fixedValue", "frontAndBack": "empty"}
