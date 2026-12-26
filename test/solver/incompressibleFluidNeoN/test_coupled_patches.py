# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupled patch of the NeoN fluid's ``T`` before it touches a field: its requirements.

``coupledTemperature`` sits on a ``calculated`` patch (NeoN reapplies any other
condition) and needs the Boussinesq model with ``rho`` and ``cp``; the coupled run
itself is ``test_buoyant_cht.py``.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from neofoam.fields.bc import FixedValueBC, GenericBC
from neofoam.solver.incompressibleFluid.models.boussinesq import BoussinesqConfig
from neofoam.solver.incompressibleFluidNeoN.coupled_patches import (
    PATCH_TYPES,
    CoupledTemperature,
    start_entries,
)
from neofoam.solver.regions import coupled_entries
from neofoam.tooling.casebuild import Dim, empty, field

#: A ``0/T`` whose patch ``interface`` is coupled, ``ceiling`` not.
COUPLED_T = empty() | field(
    "T",
    dimensions=Dim.TEMPERATURE,
    internal=300.0,
    bc={
        "interface": GenericBC(type="calculated", coupled="coupledTemperature", value=300.0),
        "ceiling": FixedValueBC(value=300.0),
    },
)
HEATED_PLATE_T = Path(__file__).parents[3] / "tutorials" / "flowOverHeatedPlate"


def _ctx_with(config: BoussinesqConfig) -> SimpleNamespace:
    """A context holding only the boussinesq model of ``config``."""
    boussinesq = SimpleNamespace(spec=SimpleNamespace(name="boussinesq"), config=config)
    return SimpleNamespace(models={"boussinesq_boussinesq": boussinesq}, fields={})


def test_coupled_temperature_requires_the_boussinesq_model() -> None:
    ctx = SimpleNamespace(models={}, fields={})

    with pytest.raises(ValueError, match="needs the boussinesq model"):
        CoupledTemperature("T", "interface", ctx)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("given", "message"), [({"cp": 1000.0}, "set rho "), ({}, "set rho and cp ")]
)
def test_coupled_temperature_requires_rho_and_cp(given: dict[str, float], message: str) -> None:
    config = BoussinesqConfig(beta=3e-3, TRef=300.0, Pr=0.7, Prt=0.85, **given)

    with pytest.raises(ValueError, match=message + r".*constant/transportProperties"):
        CoupledTemperature("T", "interface", _ctx_with(config))  # type: ignore[arg-type]


def test_coupled_entries_of_the_neon_fluid_are_calculated_patches(tmp_path: Path) -> None:
    case = COUPLED_T.build_at(tmp_path / "case")

    assert coupled_entries(case.path / "0" / "T", PATCH_TYPES) == {
        "interface": "coupledTemperature"
    }


def test_coupled_entries_of_the_neon_fluid_reject_a_fixed_value_patch() -> None:
    # the pybFoam fluid's coupled patch is fixedValue
    with pytest.raises(ValueError, match="calculated"):
        coupled_entries(HEATED_PLATE_T / "0.orig" / "fluid" / "T", PATCH_TYPES)


def test_start_entries_name_the_coupled_patches(tmp_path: Path) -> None:
    case = COUPLED_T.build_at(tmp_path / "case")

    assert start_entries(case.path / "0") == {"interface": "coupledTemperature"}


def test_start_entries_without_T_are_none(tmp_path: Path) -> None:
    assert start_entries(tmp_path) == {}
