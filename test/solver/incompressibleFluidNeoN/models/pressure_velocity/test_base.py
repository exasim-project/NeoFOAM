# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Programmatic selection of a NeoN pressure-velocity algorithm.

``PressureVelocityAlgorithm.create`` is the case-free entry point;
``detect_and_create`` is the on-disk one: it reads the given case's
``system/fvSolution``, never the cwd's. Each call returns a fresh runtime whose
``config`` carries the run's ``algorithm_type``; the module-level spec stays
unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.base import (
    PressureVelocityAlgorithm,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    pimple,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.simpleAlgorithm import (
    simple,
)
from neofoam.tooling.casebuild import empty, write


@pytest.mark.parametrize("algorithm_type", ["PIMPLE", "Pimple"])
def test_create_selects_the_pimple_spec(algorithm_type: str) -> None:
    """Either spelling of PIMPLE selects the transient spec."""
    model = PressureVelocityAlgorithm.create(algorithm_type=algorithm_type)

    assert model.spec is pimple
    assert model.config.algorithm_type == "PIMPLE"


@pytest.mark.parametrize("algorithm_type", ["SIMPLE", "Simple"])
def test_create_selects_the_simple_spec(algorithm_type: str) -> None:
    """Either spelling of SIMPLE selects the steady-state spec."""
    model = PressureVelocityAlgorithm.create(algorithm_type=algorithm_type)

    assert model.spec is simple
    assert model.config.algorithm_type == "SIMPLE"


@pytest.mark.parametrize(("algorithm_type", "spec"), [("SIMPLE", simple), ("PIMPLE", pimple)])
def test_create_keeps_the_run_state_off_the_spec(algorithm_type: str, spec: object) -> None:
    """Two selections of one spec are two runtimes; the spec gains no attribute."""
    first = PressureVelocityAlgorithm.create(algorithm_type=algorithm_type)
    second = PressureVelocityAlgorithm.create(algorithm_type=algorithm_type)

    assert first is not second
    assert first.spec is second.spec is spec
    assert not hasattr(spec, "algorithm_type")


@pytest.mark.parametrize("algorithm_type", ["PISO", "SIMPLEC"])
def test_create_rejects_an_unsupported_algorithm(algorithm_type: str) -> None:
    """Only PIMPLE and SIMPLE are selectable by name, and the error says so.

    ``PISO`` is a *case* shape, not a spec: ``detect_and_create`` maps a pisoFoam
    case onto the PIMPLE spec, which then reads its PISO control block.
    """
    with pytest.raises(ValueError, match="only supports the PIMPLE and SIMPLE"):
        PressureVelocityAlgorithm.create(algorithm_type=algorithm_type)


def test_detect_and_create_reads_the_case_dir_not_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (empty() | write("system/fvSolution", {"SIMPLE": {}})).build_at(tmp_path / "case").path
    monkeypatch.chdir(tmp_path)

    runtime = PressureVelocityAlgorithm.detect_and_create(case)

    assert runtime.spec is simple
