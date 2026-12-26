# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The fluid as a region of a multi-region case, and its coupled patch of ``T``.

``CASE``: mesh region ``fluid`` only (4 x 3 cells, Boussinesq: the tutorial
flowOverHeatedPlate's fluid dictionaries), ``T`` 300 K inside and 310 K on ``interface``;
the case's ``system/controlDict`` (endTime 5) differs from the times of its
``system/controlDict.yaml`` (0.02). The region is
initialized uncoupled; a coupled patch is built without its binding: the coupled
run is ``test_heated_plate.py``. Face centres and heat fluxes are closed-form on this
uniform mesh, so they hold to the round-off of one kernel (``ROUND_OFF`` of the peak).
``COUPLED_T`` is a ``T`` whose ``interface`` is marked ``coupledTemperature`` but is
``calculated``, which the fluid rejects.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.control import CONTROL
from algorithms.vof._assertions import ROUND_OFF

from neofoam.fields.bc import (
    CalculatedBC,
    EmptyBC,
    FixedFluxPressureBC,
    FixedValueBC,
    GenericBC,
    NoSlipBC,
    SlipBC,
    ZeroGradientBC,
)
from neofoam.foam.coupling import FoamFields, FoamGeometry
from neofoam.framework.coupling import Cells, Patch
from neofoam.solver.incompressibleFluid.coupled_patches import (
    PATCH_TYPES,
    CoupledTemperature,
    _boussinesq_config,
    start_entries,
)
from neofoam.solver.incompressibleFluid.incompressibleFluid import incompressibleFluid
from neofoam.solver.regions import WallTemperature, coupled_entries
from neofoam.tooling.casebuild import Dim, box, copy, empty, field, patch, write
from neofoam.tooling.casebuild import Patch as BoxPatch

TUTORIAL = Path(__file__).parents[3] / "tutorials" / "flowOverHeatedPlate"
#: the patches of the region fluid but ``frontAndBack``
_WALLS = ("inlet", "outlet", "top", "interface")
#: 1 x 0.3 x 0.1, 4 x 3 cells: the heated wall (interface) at y = 0
_CHANNEL = box(
    n=(4, 3, 1),
    dims=(1.0, 0.3, 0.1),
    patches={
        "inlet": BoxPatch("xMin"),
        "outlet": BoxPatch("xMax"),
        "top": BoxPatch("yMax", type="wall"),
        "interface": BoxPatch("yMin", type="wall"),
        "frontAndBack": BoxPatch("zMin", "zMax", type="empty"),
    },
)
#: the heated channel, region fluid alone, with the tutorial's fluid dictionaries
CASE = (
    empty()
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "multiRun",
            "endTime": 5,
            "deltaT": 1,
            "writeInterval": 1,
            "writePrecision": 10,
            "adjustTimeStep": False,
        },
    )
    # the times the region steps on (not those of the controlDict)
    | copy(TUTORIAL / "system" / "controlDict.yaml", "system/controlDict.yaml")
    | patch("system/controlDict.yaml", endTime=0.02, writeInterval=1, remove=["participants.solid"])
    | copy(TUTORIAL / "system" / "fluid" / "fvSchemes", "system/fluid/fvSchemes")
    | copy(TUTORIAL / "system" / "fluid" / "fvSolution", "system/fluid/fvSolution")
    | copy(TUTORIAL / "constant" / "fluid", "constant/fluid")
    | write("system/fluid/blockMeshDict", _CHANNEL)
    | field(
        "fluid/T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={
            "inlet": FixedValueBC(value=300.0),
            "interface": FixedValueBC(value=310.0),
            "outlet": ZeroGradientBC(),
            "top": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "fluid/U",
        dimensions=Dim.VELOCITY,
        internal=(0.1, 0.0, 0.0),
        bc={
            "inlet": FixedValueBC(value=(0.1, 0.0, 0.0)),
            "outlet": ZeroGradientBC(),
            "top": SlipBC(),
            "interface": NoSlipBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "fluid/alphat",
        dimensions=Dim(length=2, time=-1),
        internal=0.0,
        bc={**dict.fromkeys(_WALLS, CalculatedBC(value=0.0)), "frontAndBack": EmptyBC()},
    )
    | field(
        "fluid/p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={**dict.fromkeys(_WALLS, CalculatedBC(value=0.0)), "frontAndBack": EmptyBC()},
    )
    | field(
        "fluid/p_rgh",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "outlet": FixedValueBC(value=0.0),
            **dict.fromkeys(("inlet", "top", "interface"), FixedFluxPressureBC(value=0.0)),
            "frontAndBack": EmptyBC(),
        },
    )
)
#: a ``T`` whose coupled ``interface`` is ``calculated``, not ``fixedValue``
COUPLED_T = empty() | field(
    "T",
    dimensions=Dim.TEMPERATURE,
    internal=300.0,
    bc={
        "outer": FixedValueBC(value=400.0),
        "interface": GenericBC(type="calculated", coupled="coupledTemperature", value=300.0),
        "walls": ZeroGradientBC(),
    },
)
#: the tutorial's fluid ``T`` at time 0
TUTORIAL_T = empty() | copy(TUTORIAL / "0.orig" / "fluid" / "T", "0/T")
RHO_CP, NU, PR = 5000.0, 2e-4, 0.01
DELTA_COEFF = 1.0 / 0.05  # the wall cells are 0.1 high
INTERFACE_X = np.array([0.125, 0.375, 0.625, 0.875])
INTERFACE_YZ = np.array([[0.0, 0.05]] * 4)


@pytest.fixture(scope="module")
def region(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The region ``fluid`` of a meshed copy of the case, initialized from the case's root."""
    case = CASE.build_at(tmp_path_factory.mktemp("heatedChannel") / "case")
    run(case, tool("blockMesh", "-region", "fluid"))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(case.path)
        runtime = incompressibleFluid.instantiate(region="fluid", mesh_region="fluid")
        ctx = runtime.initialize()
        yield {"case_dir": case.path, "runtime": runtime, "ctx": ctx}


@pytest.fixture
def patch(region: dict[str, Any]) -> Iterator[CoupledTemperature]:
    """A coupled patch on ``interface``, its 0/T values put back after the test."""
    ctx = region["ctx"]
    instance = CoupledTemperature("T", "interface", ctx)
    yield instance
    instance.set_wall_T(np.full(4, 310.0))
    np.asarray(ctx.fields["alphat"]["interface"])[:] = 0.0


def test_fluid_region_reads_its_case_directory(region: dict[str, Any]) -> None:
    ctx = region["ctx"]
    assert ctx.region == "fluid"
    assert ctx.fields["T"].mesh().nCells() == 12  # constant/fluid/polyMesh
    np.testing.assert_array_equal(np.asarray(ctx.fields["T"]["interface"]), np.full(4, 310.0))
    # system/fluid/fvSolution, constant/fluid/transportProperties
    settings = ctx.models["pressure_velocity"].config
    assert (settings.case_dir, settings.mesh_region) == (Path("."), "fluid")
    config = _boussinesq_config(ctx, "interface")
    assert config is not None and (config.rho, config.cp) == (1.0, 5000.0)
    # no default region's mesh or fields at the case's root
    assert not (region["case_dir"] / "constant" / "polyMesh").exists()
    assert not (region["case_dir"] / "0" / "T").exists()


def test_fluid_region_steps_on_the_times_of_the_case(region: dict[str, Any]) -> None:
    loops = [
        model
        for model in region["runtime"].state.core_models
        if getattr(getattr(model, "spec", None), "name", None) in ("solutionLoop", "fieldWriter")
    ]
    assert len(loops) == 2
    for model in loops:  # system/controlDict.yaml, not system/controlDict
        assert (model.config.endTime, model.config.deltaT) == (0.02, 0.01)


def test_fluid_region_uncoupled_has_no_coupled_patches(region: dict[str, Any]) -> None:
    ctx = region["ctx"]
    assert ctx.models["coupled_patches"] == []
    assert type(ctx.models["writer"].hook).__name__ == "RuntimeWriteHook"


def test_foam_geometry_gives_the_face_centres_of_a_patch(region: dict[str, Any]) -> None:
    points = FoamGeometry(region["ctx"].fields["T"].mesh()).face_centres("interface")

    assert_close(points[:, 0], INTERFACE_X, ROUND_OFF, "heatedChannel: interface x")
    assert_close(points[:, 1:], INTERFACE_YZ, ROUND_OFF, "heatedChannel: interface yz")


def test_coupled_temperature_receives_the_fixed_value(
    patch: CoupledTemperature, region: dict[str, Any]
) -> None:
    T = region["ctx"].fields["T"]
    values = np.array([301.0, 302.0, 303.0, 304.0])
    patch.receive(WallTemperature(T=values))
    np.testing.assert_array_equal(np.asarray(T["interface"]), values)
    T.correctBoundaryConditions()  # a fixedValue patch keeps them
    np.testing.assert_array_equal(patch.wall_T(), values)


def test_coupled_temperature_sends_the_heat_flux_into_the_fluid(
    patch: CoupledTemperature, region: dict[str, Any]
) -> None:
    # rho cp (nu/Pr + alphat) (T_wall - T_cell) deltaCoeffs: 5000 * 0.02 * 10 * 20
    sent = patch.send()
    assert_close(sent.q, np.full(4, RHO_CP * NU / PR * 10.0 * DELTA_COEFF), ROUND_OFF, "initial q")
    assert np.all(sent.q > 0)  # the wall is the hotter: into the fluid
    patch.set_wall_T([290.0, 300.0, 305.0, 310.0])
    np.asarray(region["ctx"].fields["alphat"]["interface"])[:] = 0.01
    assert_close(
        patch.heat_flux(),
        RHO_CP * (NU / PR + 0.01) * np.array([-10.0, 0.0, 5.0, 10.0]) * DELTA_COEFF,
        ROUND_OFF,
        "q with alphat",
    )


@pytest.mark.parametrize(
    ("unset", "message"), [(("rho",), "set rho "), (("rho", "cp"), "set rho and cp ")]
)
def test_coupled_temperature_requires_rho_and_cp(
    region: dict[str, Any], monkeypatch: pytest.MonkeyPatch, unset: tuple[str, ...], message: str
) -> None:
    ctx = region["ctx"]
    runtime = next(
        m
        for m in ctx.models.values()
        if getattr(m, "config", None) is _boussinesq_config(ctx, "interface")
    )
    monkeypatch.setattr(runtime, "config", runtime.config.model_copy(update=dict.fromkeys(unset)))
    with pytest.raises(ValueError, match=message + r".*constant/transportProperties"):
        CoupledTemperature("T", "interface", ctx)


def test_coupled_temperature_requires_the_boussinesq_model() -> None:
    ctx = SimpleNamespace(models={}, fields={})
    with pytest.raises(ValueError, match="needs the boussinesq model"):
        CoupledTemperature("T", "interface", ctx)  # type: ignore[arg-type]


def test_coupled_entries_of_the_fluid_are_fixed_value_patches() -> None:
    T = TUTORIAL / "0.orig" / "fluid" / "T"

    assert coupled_entries(T, PATCH_TYPES) == {"interface": "coupledTemperature"}


def test_coupled_entries_of_the_fluid_reject_a_calculated_patch(tmp_path: Path) -> None:
    T = COUPLED_T.build_at(tmp_path / "case").path / "0" / "T"

    with pytest.raises(ValueError, match="has type calculated; a coupledTemperature patch is "):
        coupled_entries(T, PATCH_TYPES)


def test_start_entries_of_a_fluid_with_a_coupled_T_name_its_patches(tmp_path: Path) -> None:
    case = TUTORIAL_T.build_at(tmp_path / "case")

    assert start_entries(case.path, "0") == {"interface": "coupledTemperature"}


def test_start_entries_of_a_fluid_without_T_are_none(tmp_path: Path) -> None:
    case = empty().build_at(tmp_path / "case")

    assert start_entries(case.path, "0") == {}


#: location, its 0/T values
INITIAL = [
    pytest.param(Patch("interface"), [310.0] * 4, id="patch"),
    pytest.param(Cells(), [300.0] * 12, id="cells"),
]
#: location, its 0/T values, values written to it
WRITES = [
    pytest.param(Patch("interface"), [310.0] * 4, [301.0, 302.0, 303.0, 304.0], id="patch"),
    pytest.param(Cells(), [300.0] * 12, [float(cell) for cell in range(12)], id="cells"),
]


@pytest.mark.parametrize(("location", "initial"), INITIAL)
def test_foam_fields_read_a_location(
    region: dict[str, Any], location: Any, initial: list[float]
) -> None:
    fields = FoamFields(region["ctx"].fields)

    assert fields.read("T", location).tolist() == initial


@pytest.mark.parametrize(("location", "initial", "written"), WRITES)
def test_foam_fields_write_a_location(
    region: dict[str, Any], location: Any, initial: list[float], written: list[float]
) -> None:
    fields = FoamFields(region["ctx"].fields)

    fields.write("T", location, written)

    read_back = fields.read("T", location)
    fields.write("T", location, initial)
    assert read_back.tolist() == written
