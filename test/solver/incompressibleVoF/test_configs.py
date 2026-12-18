# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Solver-core configs for incompressibleVoF: ``configs.py``.

Round-trips the OpenFOAM-decorated configs through the real ``DictFile`` /
``pybFoam`` IO path (never in-memory field access alone), using a real
interFoam ``damBreak`` case: this repo's ``tutorials/damBreak``, whose
``constant/transportProperties``, ``constant/g``,
``constant/turbulenceProperties`` and ``system/controlDict`` are those of
``$FOAM_TUTORIALS/multiphase/interFoam/laminar/damBreak/damBreak``. The pure
``phases``/``dimensions``/``value`` parse ↔
serialize logic is additionally exercised by direct model construction
(pydantic unit-test style, matching ``test_boussinesq.py``), since only one of
the two directions is observable by reading a single on-disk file.
"""

import shutil
from pathlib import Path

import pytest
from _templates.control import CONTROL
from pydantic import ValidationError

from neofoam.solver.incompressibleVoF.configs import (
    ControlDictConfig,
    GravityConfig,
    PhaseTransport,
    TransportPropertiesConfig,
    TurbulencePropertiesConfig,
    _fmt_component,
)
from neofoam.tooling.casebuild import Step, empty, write

_TUTORIAL = Path(__file__).parents[3] / "tutorials" / "damBreak"


@pytest.fixture
def damBreak(tmp_path: Path) -> Path:
    """A private copy of the real damBreak case files (never mutate checked-in)."""
    shutil.copytree(_TUTORIAL, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_transport_properties_loads_and_round_trips_the_real_case(
    damBreak: Path,
) -> None:
    """The interFoam damBreak ``transportProperties`` is water/air, as modelled —
    and saved back and reloaded it reproduces the same values."""
    cfg = TransportPropertiesConfig.load(case_dir=damBreak)
    assert cfg.phases == ["water", "air"]
    assert cfg.water == PhaseTransport(nu=1e-6, rho=1000.0)
    assert cfg.air == PhaseTransport(nu=1.48e-5, rho=1.0)
    assert cfg.sigma == 0.07

    cfg.save(case_dir=damBreak)
    assert TransportPropertiesConfig.load(case_dir=damBreak) == cfg


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("(water air)", ["water", "air"]),
        ("(oil water gas)", ["oil", "water", "gas"]),
        ("  (water air)  ", ["water", "air"]),
        (["water", "air"], ["water", "air"]),
    ],
)
def test_phases_parses_both_openfoam_string_and_list_forms(
    raw: object, expected: list[str]
) -> None:
    """``_parse_phases`` accepts the on-disk ``(a b)`` token and a plain list alike."""
    cfg = TransportPropertiesConfig(phases=raw)  # type: ignore[arg-type]
    assert cfg.phases == expected


def test_gravity_config_loads_and_round_trips_the_real_case(damBreak: Path) -> None:
    """The damBreak ``constant/g`` is Earth gravity acting in -y — and saved back
    and reloaded it reproduces the same values."""
    cfg = GravityConfig.load(case_dir=damBreak)
    assert cfg.dimensions == [0, 1, -2, 0, 0, 0, 0]
    assert cfg.value == [0.0, -9.81, 0.0]

    cfg.save(case_dir=damBreak)
    assert GravityConfig.load(case_dir=damBreak) == cfg


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[0 1 -2 0 0 0 0]", [0, 1, -2, 0, 0, 0, 0]),
        ("[1 0 0 0 0 0 0]", [1, 0, 0, 0, 0, 0, 0]),
        ([0, 1, -2, 0, 0, 0, 0], [0, 1, -2, 0, 0, 0, 0]),
    ],
)
def test_dimensions_parses_both_openfoam_string_and_list_forms(
    raw: object, expected: list[int]
) -> None:
    """``_parse_dimensions`` accepts the on-disk ``[..]`` token and a plain list."""
    cfg = GravityConfig(dimensions=raw)  # type: ignore[arg-type]
    assert cfg.dimensions == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("(0 -9.81 0)", [0.0, -9.81, 0.0]),
        ("(0 0 -9.81)", [0.0, 0.0, -9.81]),
        ([0.0, 0.0, -9.81], [0.0, 0.0, -9.81]),
    ],
)
def test_value_parses_both_openfoam_string_and_list_forms(
    raw: object, expected: list[float]
) -> None:
    """``_parse_value`` accepts the on-disk ``(..)`` token and a plain list."""
    cfg = GravityConfig(value=raw)  # type: ignore[arg-type]
    assert cfg.value == expected


@pytest.mark.parametrize(
    ("component", "expected"),
    [
        (0.0, "0"),
        (-9.81, "-9.81"),
        (3.0, "3"),
        (2.5, "2.5"),
        (-1.0, "-1"),
    ],
)
def test_fmt_component_drops_gratuitous_trailing_zero(component: float, expected: str) -> None:
    assert _fmt_component(component) == expected


def test_the_paren_strings_are_serialized_back_from_their_lists() -> None:
    """``_serialize_phases`` and ``_serialize_value`` (the latter through
    ``_fmt_component``) are the inverses of their parsers.

    The paren token is what a *case file* carries, so it is opt-in via
    ``context={"format": "openfoam"}`` — the context both OpenFOAM write paths pass. A
    plain dump keeps the list its JSON Schema advertises, for the form renderer.
    """
    openfoam = {"format": "openfoam"}
    assert TransportPropertiesConfig(phases=["oil", "water"]).model_dump(context=openfoam)[
        "phases"
    ] == ("(oil water)")
    assert (
        GravityConfig(value=[0.0, -9.81, 2.5]).model_dump(context=openfoam)["value"]
        == "(0 -9.81 2.5)"
    )


def test_the_plain_dump_keeps_the_lists_the_schema_advertises() -> None:
    """Ungated, the paren token contradicted ``model_json_schema()`` and the case wizard
    rendered ``"(water air)"`` as one editable row per character."""
    assert TransportPropertiesConfig(phases=["oil", "water"]).model_dump()["phases"] == [
        "oil",
        "water",
    ]
    assert GravityConfig(value=[0.0, -9.81, 2.5]).model_dump()["value"] == [0.0, -9.81, 2.5]
    # ``dimensions`` stays a token in both dumps — the form renders the fixed units
    # vector as one text field, so string is the shape its schema advertises there.
    assert GravityConfig().model_dump()["dimensions"] == "[0 1 -2 0 0 0 0]"


def test_control_dict_config_loads_interfoam_adaptive_stepping_from_real_case(
    damBreak: Path,
) -> None:
    """Adds interFoam's adaptive-stepping keys over ``TimeControlConfig``."""
    cfg = ControlDictConfig.load(case_dir=damBreak)
    assert cfg.application == "interFoam"
    assert cfg.adjustTimeStep is True
    assert cfg.maxCo == 1.0
    assert cfg.maxAlphaCo == 1.0
    assert cfg.maxDeltaT == 1.0
    # Inherited from TimeControlConfig / WriteControlConfig.
    assert cfg.endTime == 1.0
    assert cfg.deltaT == 0.001
    assert cfg.startTime == 0.0


def test_turbulence_properties_config_loads_laminar_from_real_case(
    damBreak: Path,
) -> None:
    """damBreak is laminar: no RAS/LES sub-dictionary."""
    cfg = TurbulencePropertiesConfig.load(case_dir=damBreak)
    assert cfg.simulationType == "laminar"
    assert cfg.RAS is None
    assert cfg.LES is None


def _control_dict(adjust_time_step: bool) -> Step:
    """A controlDict with or without adaptive stepping, and without maxAlphaCo."""
    return empty() | write(
        "system/controlDict",
        CONTROL | {"endTime": 1, "deltaT": 0.001, "adjustTimeStep": adjust_time_step, "maxCo": 1},
    )


def test_control_dict_config_requires_max_alpha_co_with_adjust_time_step(tmp_path: Path) -> None:
    """alphaCourantNo.H reads maxAlphaCo without a default, so the config has none either."""
    case = _control_dict(adjust_time_step=True).build_at(tmp_path / "case")

    with pytest.raises(ValidationError, match="maxAlphaCo"):
        ControlDictConfig.load(case_dir=case.path)


def test_control_dict_config_needs_no_max_alpha_co_for_a_fixed_step(tmp_path: Path) -> None:
    case = _control_dict(adjust_time_step=False).build_at(tmp_path / "case")

    assert ControlDictConfig.load(case_dir=case.path).maxAlphaCo is None
