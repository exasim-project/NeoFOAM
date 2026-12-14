# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the aggregate case model (``neofoam.io.case_spec``).

Two layers are exercised:

1. ``build_case_output_model`` — purely in-process: the aggregate ``CaseSpec``
   carries one ``Optional`` field per config class the solver may consume.
2. ``load_case`` + ``save_case`` — the deterministic roundtrip through
   the OpenFOAM IO strategy, on checked-in cases (read-only).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pybFoam as pyf
import pytest
from _cases.cpp import CASES

from neofoam.framework.solver.configurations import configurations
from neofoam.io.case_spec import (
    build_case_output_model,
    case_spec_to_configs,
    case_uses,
    load_case,
    mentions,
    own_keys,
    save_case,
)
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.solver.incompressibleFluid.configs import ControlDictConfig
from neofoam.solver.incompressibleFluid.incompressibleFluid import incompressibleFluid

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CASE = REPO_ROOT / "test" / "solver" / "incompressibleFluid" / "val_pitzDaily"
NO_FINAL_VELOCITY_SOLVER = Path(__file__).parent / "cases" / "no_final_velocity_solver"
EPSILON_WITHOUT_K = Path(__file__).parent / "cases" / "epsilon_without_k"
COUPLED_VELOCITY_SOLVER = Path(__file__).parent / "cases" / "coupled_velocity_solver"
MOVING_ROW = (
    REPO_ROOT / "test" / "solver" / "incompressibleFluid" / "cases" / "moving_four_cell_channel"
)
PATTERN_KEYS_CASE = REPO_ROOT / "tutorials" / "pitzDaily"


# ---------------------------------------------------------------------------
# Pure-Python: schema shape
# ---------------------------------------------------------------------------


def test_case_output_model_has_one_optional_field_per_config() -> None:
    """The aggregate exposes every solver config as an Optional field."""
    model = build_case_output_model()
    # The five solver-core dictionaries pitzDaily needs are in there.
    expected = {
        "control_dict_config",
        "pimple_fv_schemes",
        "pimple_fv_solution",
        "transport_properties_config",
        "turbulence_properties_config",
    }
    assert expected.issubset(set(model.model_fields))
    # All fields default to None, so the agent can leave irrelevant ones out.
    instance = model()
    for name in model.model_fields:
        assert getattr(instance, name) is None


def test_case_spec_to_configs_filters_none_and_preserves_order() -> None:
    """Only populated BaseConfig fields are returned, in declaration order."""
    model = build_case_output_model()
    cd = ControlDictConfig(endTime=0.1, deltaT=0.01)
    spec = model(control_dict_config=cd)
    configs = case_spec_to_configs(spec)
    assert configs == [cd]


@pytest.mark.parametrize(
    ("config", "owned"),
    [
        ("Pimple_fvSolution", {("solvers", "UFinal"), ("solvers", "pFinal")}),
        ("Simple_fvSolution", set()),
        ("kEpsilon_fvSolution", {("solvers", "epsilon")}),
    ],
)
def test_own_keys_leave_out_the_keys_a_rival_requires(
    config: str, owned: set[tuple[str, ...]]
) -> None:
    """``k`` is kOmegaSST's too; realizableKE requires kEpsilon's very blocks, so no rival."""
    classes = list(configurations(incompressibleFluid))
    cls = next(c for c in classes if c.__name__ == config)

    assert own_keys(cls, classes) == owned


@pytest.mark.parametrize(
    ("keys", "mentioned"),
    [
        ({("solvers", "pFinal")}, True),
        ({("solvers", "UFinal")}, False),
        ({("PIMPLE", "nCorrectors")}, True),
        (set(), False),
    ],
)
def test_mentions_reads_the_keys_the_file_spells_out(
    keys: set[tuple[str, ...]], mentioned: bool
) -> None:
    fv_solution = NO_FINAL_VELOCITY_SOLVER / "system" / "fvSolution"

    assert mentions(fv_solution, keys) is mentioned


@pytest.mark.parametrize(
    ("config", "mentioned"),
    [("kEpsilon_fvSolution", True), ("kOmegaSST_fvSolution", False)],
)
def test_mentions_counts_a_field_a_pattern_key_matches(
    tmp_path: Path, config: str, mentioned: bool
) -> None:
    """pitzDaily covers ``epsilon`` only through ``"(U|k|epsilon)"``, and no ``omega``."""
    shutil.copytree(PATTERN_KEYS_CASE, tmp_path / "case")
    classes = list(configurations(incompressibleFluid))
    cls = next(c for c in classes if c.__name__ == config)
    own = own_keys(cls, classes)

    assert mentions(tmp_path / "case" / "system" / "fvSolution", own) is mentioned


@pytest.mark.parametrize(
    ("config", "used"),
    [
        ("kEpsilon_fvSolution", True),
        ("kOmegaSST_fvSolution", False),
        ("Simple_fvSolution", True),
    ],
)
def test_case_uses_a_config_its_file_mentions_an_own_key_of(
    tmp_path: Path, config: str, used: bool
) -> None:
    """pitzDaily runs kEpsilon, not kOmegaSST; ``Simple_fvSolution`` owns no key, so it counts."""
    shutil.copytree(PATTERN_KEYS_CASE, tmp_path / "case")
    classes = list(configurations(incompressibleFluid))
    cls = next(c for c in classes if c.__name__ == config)

    assert case_uses(cls, classes, tmp_path / "case") is used


def test_case_uses_refuses_a_config_bound_to_no_file() -> None:
    """``KEpsilonCoeffs`` is part of a turbulenceProperties slice, no file of its own."""
    classes = list(configurations(incompressibleFluid))
    cls = next(c for c in classes if c.__name__ == "KEpsilonCoeffs")

    with pytest.raises(ValueError, match="KEpsilonCoeffs is bound to no file"):
        case_uses(cls, classes, PATTERN_KEYS_CASE)


# ---------------------------------------------------------------------------
# Roundtrip via the OpenFOAM IO strategy
# ---------------------------------------------------------------------------


def test_load_case_reads_every_present_config(tmp_path: Path) -> None:
    """``load_case`` materialises the configs whose schemas match.

    ``ControlDictConfig`` / ``TransportPropertiesConfig`` /
    ``TurbulencePropertiesConfig`` round-trip cleanly through the
    OpenFOAM IO strategy. ``Pimple_fvSchemes`` / ``Pimple_fvSolution``
    fail validation against the bundled pitzDaily fixture (the schemas
    require fields the fixture doesn't carry — ``ddt(U)``, ``p_rgh``,
    etc.; see REVIEW.md for why the schemas are slices); they end up as
    ``None`` rather than raising, and ``fill_case``'s static-asset
    mirror keeps a runnable file on disk.
    """
    spec = load_case(SOURCE_CASE)
    assert spec.control_dict_config is not None
    assert spec.transport_properties_config is not None
    assert spec.turbulence_properties_config is not None

    # Spot-check a few values to prove this is the *fixture's* data, not defaults.
    assert spec.transport_properties_config.transportModel == "Newtonian"
    assert spec.turbulence_properties_config.simulationType == "RAS"
    assert spec.turbulence_properties_config.RAS is not None
    assert spec.turbulence_properties_config.RAS.RASModel == "SpalartAllmaras"
    assert (spec.control_dict_config.endTime or 0.0) > 0.0


def test_load_case_warns_about_a_partly_present_slice() -> None:
    """No key or pattern covers ``UFinal``, while ``pFinal`` shows a PIMPLE case."""
    warnings: list[dict[str, str]] = []

    load_case(NO_FINAL_VELOCITY_SOLVER, warnings=warnings)

    assert warnings == [
        {
            "file": "system/fvSolution",
            "config": "Pimple_fvSolution",
            "reason": "missing solvers.UFinal",
        }
    ]


def test_load_case_warns_about_a_slice_whose_blocks_an_alternative_shares() -> None:
    """kEpsilon and realizableKE require the same blocks: an ``epsilon`` alone shows both."""
    warnings: list[dict[str, str]] = []

    load_case(EPSILON_WITHOUT_K, warnings=warnings)

    assert warnings == [
        {
            "file": "system/fvSolution",
            "config": "kEpsilon_fvSolution",
            "reason": "missing solvers.k",
        },
        {
            "file": "system/fvSolution",
            "config": "realizableKE_fvSolution",
            "reason": "missing solvers.k",
        },
    ]


def test_load_case_reads_a_pattern_key_as_the_fields_solver() -> None:
    """``"(U|nuTilda)"`` is the ``U`` solver of the PIMPLE slice, as it is for OpenFOAM."""
    warnings: list[dict[str, str]] = []

    spec = load_case(SOURCE_CASE, warnings=warnings)

    assert spec.pimple_fv_solution.solvers["U"].solver == "smoothSolver"
    assert warnings == []


def test_load_case_takes_a_regex_key_for_no_slice() -> None:
    """``"p.*"`` answers ``found("p_rgh")``, yet a case without buoyancy has no such slice."""
    warnings: list[dict[str, str]] = []

    load_case(MOVING_ROW, warnings=warnings)

    assert "boussinesq_fvSolution" not in [warning["config"] for warning in warnings]


def test_load_case_takes_default_none_for_no_boussinesq_slice(tmp_path: Path) -> None:
    """``ddtSchemes { default none; }`` is no failed value of the slice's ``default`` key."""
    k_epsilon = CASES["setup_kEpsilon"].build_at(tmp_path / "setup_kEpsilon").path
    warnings: list[dict[str, str]] = []

    load_case(k_epsilon, warnings=warnings)

    assert "boussinesq_fvSchemes" not in [warning["config"] for warning in warnings]


def test_load_case_reads_a_coupled_block_with_component_controls() -> None:
    """``tolerance (1e-05 1e-05 1e-05)`` of a coupled ``U`` is no reason to refuse the file."""
    warnings: list[dict[str, str]] = []

    spec = load_case(COUPLED_VELOCITY_SOLVER, warnings=warnings)

    assert spec.pimple_fv_solution.solvers["U"]["relTol"] == "( 0.1 0.1 0.1 )"
    assert warnings == []


def test_save_case_writes_a_coupled_block_back_unchanged(tmp_path: Path) -> None:
    """The slice alone writes the file: ``UFinal`` names a typed solver, yet stays as read."""
    case = Path(shutil.copytree(COUPLED_VELOCITY_SOLVER, tmp_path / "case"))
    fv_solution = str(case / "system" / "fvSolution")
    before = _to_python(pyf.dictionary.read(fv_solution))["solvers"]

    loaded = load_case(case).pimple_fv_solution

    written = save_case(build_case_output_model()(pimple_fv_solution=loaded), case)

    assert Path(fv_solution) in written
    assert _to_python(pyf.dictionary.read(fv_solution))["solvers"] == before


def test_save_case_writes_files_via_registered_io_strategies(tmp_path: Path) -> None:
    """A CaseSpec roundtrips to disk and re-loads with the same values.

    Covers the three IO-strategy fixes:

    - ``TurbulencePropertiesConfig`` writes the nested ``RAS`` sub-dict
      from scratch (no longer raises "Cannot create nested dictionary
      'RAS' via pybFoam bindings").
    - The generated file carries a ``FoamFile`` block (previously
      stripped by the writer).
    - Every populated config ends up written — no warnings are emitted.
      Configs that co-own a file (``fvSolution`` + its ``PIMPLE`` block,
      ``transportProperties`` + ``Boussinesq``) are merged into a single
      write, so the invariant is per *target file*, not per config.
    """
    spec = load_case(SOURCE_CASE)

    written = save_case(spec, tmp_path)
    populated = case_spec_to_configs(spec)
    assert {path.relative_to(tmp_path).as_posix() for path in written} == {
        config.file_name for config in populated
    }

    for path in written:
        assert "FoamFile" in path.read_text(), f"{path} missing FoamFile header"

    spec2 = load_case(tmp_path)
    assert (
        spec2.transport_properties_config.transportModel
        == spec.transport_properties_config.transportModel
    )
    assert spec2.control_dict_config.endTime == spec.control_dict_config.endTime
    # The nested RAS sub-dict round-tripped fully:
    assert spec2.turbulence_properties_config.RAS is not None
    assert (
        spec2.turbulence_properties_config.RAS.RASModel
        == spec.turbulence_properties_config.RAS.RASModel
    )
