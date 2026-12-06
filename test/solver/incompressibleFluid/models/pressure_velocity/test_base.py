# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A pressure-velocity selection is a runtime of its own; the spec stays unchanged.

The runtime also carries the configs its spec declares, read from the case in
the cwd. A pisoFoam case ships a ``PISO`` block where pimpleFoam ships
``PIMPLE``; the runtime reads whichever the case has, so ``_CASES`` pins both
spellings.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig, PisoAlgorithmConfig
from neofoam.solver.incompressibleFluid.models.pressure_velocity.base import (
    PressureVelocityAlgorithm,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.pimpleAlgorithm import pimple
from neofoam.solver.incompressibleFluid.models.pressure_velocity.simpleAlgorithm import simple
from neofoam.tooling.casebuild import empty, write


@pytest.mark.parametrize(
    ("algorithm_type", "spec", "expected"),
    [("SIMPLE", simple, "SIMPLE"), ("Pimple", pimple, "PIMPLE")],
)
def test_create_keeps_the_algorithm_type_off_the_spec(
    algorithm_type: str, spec: object, expected: str
) -> None:
    """The selected algorithm is the runtime's setting; the spec gains no attribute."""
    runtime = PressureVelocityAlgorithm.create(algorithm_type=algorithm_type)

    assert runtime.spec is spec
    assert runtime.config.algorithm_type == expected
    assert not hasattr(spec, "algorithm_type")


_CASES = {
    "piso_cavity": empty() | write("system/fvSolution", {"PISO": {"nCorrectors": 2}}),
    "pimple_full": empty()
    | write("system/fvSolution", {"PIMPLE": {"nOuterCorrectors": 2, "nCorrectors": 3}}),
}


@pytest.mark.parametrize(
    ("case_name", "config_type", "n_outer_correctors", "n_correctors"),
    [
        ("piso_cavity", PisoAlgorithmConfig, 1, 2),
        ("pimple_full", PimpleAlgorithmConfig, 2, 3),
    ],
)
def test_the_runtime_reads_the_algorithm_block_the_case_ships(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    config_type: type,
    n_outer_correctors: int,
    n_correctors: int,
) -> None:
    monkeypatch.chdir(_CASES[case_name].build_at(tmp_path / case_name).path)

    controls = PressureVelocityAlgorithm.detect_and_create().config.pimple_algorithm_config

    assert type(controls) is config_type
    assert controls.nOuterCorrectors == n_outer_correctors
    assert controls.nCorrectors == n_correctors


def test_detect_and_create_reads_the_case_dir_not_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SIMPLE case's fvSolution decides, though the cwd holds no case."""
    case = (empty() | write("system/fvSolution", {"SIMPLE": {}})).build_at(tmp_path / "case").path
    monkeypatch.chdir(tmp_path)

    runtime = PressureVelocityAlgorithm.detect_and_create(case)

    assert runtime.spec is simple
