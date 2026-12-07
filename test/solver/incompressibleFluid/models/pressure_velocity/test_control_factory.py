# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the incompressibleFluid PIMPLE control factory.

The factory reads the ``PIMPLE`` (or, for pisoFoam cases, ``PISO``) subdict of
``system/fvSolution`` from the cwd; each test builds a case holding only that
``system/fvSolution`` into ``tmp_path``, written through the dictionary writer, and
chdirs into it.

The block is read through the typed config
(:mod:`neofoam.foam.algorithm_configs`) the pressure-velocity runtime loads, as
the solver's ``@build`` hands it to the factory; the load is the seam that picks
which of the two spellings the case ships and pins the one PISO rule the schema
cannot express — a ``PISO`` block is a single-outer-loop PIMPLE, so
``nOuterCorrectors`` is 1 whatever the block says.
"""

from pathlib import Path

import pytest

from neofoam.algorithms.solution_loop.control import PimpleControl
from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig, PisoAlgorithmConfig
from neofoam.solver.incompressibleFluid.models.pressure_velocity.base import (
    PressureVelocityAlgorithm,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.control_factory import (
    create_pimple_control,
)
from neofoam.tooling.casebuild import empty, patch, write

#: Minimal pisoFoam PISO block (from incompressible/pisoFoam/RAS/cavity).
_PISO_CAVITY = empty() | write(
    "system/fvSolution",
    {"PISO": {"nCorrectors": 2, "nNonOrthogonalCorrectors": 0, "pRefCell": 0, "pRefValue": 0}},
)

#: All PIMPLE control keys set explicitly.
_PIMPLE_FULL = empty() | write(
    "system/fvSolution",
    {
        "PIMPLE": {
            "momentumPredictor": "no",
            "nOuterCorrectors": 2,
            "nCorrectors": 3,
            "nNonOrthogonalCorrectors": 1,
            "turbCorr": "no",
        }
    },
)

#: The pimpleFoam laminar/planarContraction combination: the transport / turbulence
#: correction runs in every outer iteration, and the ``Final`` linear solver settings are
#: restricted to the last outer iteration.
_PIMPLE_TURB_EVERY_ITERATION = empty() | write(
    "system/fvSolution",
    {
        "PIMPLE": {
            "nOuterCorrectors": 3,
            "nCorrectors": 1,
            "nNonOrthogonalCorrectors": 0,
            "turbOnFinalIterOnly": "no",
            "finalOnLastPimpleIterOnly": "yes",
        }
    },
)


def load_pimple_config() -> PimpleAlgorithmConfig:
    """The algorithm block the runtime loads from the case in the cwd."""
    config: PimpleAlgorithmConfig = (
        PressureVelocityAlgorithm.detect_and_create().config.pimple_algorithm_config
    )
    return config


def test_piso_block_maps_onto_pimple_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pisoFoam PISO block builds a PimpleControl (nOuterCorrectors fixed to 1)."""
    monkeypatch.chdir(_PISO_CAVITY.build_at(tmp_path / "piso_cavity").path)
    control = create_pimple_control(load_pimple_config())
    assert isinstance(control, PimpleControl)
    assert control.nOuterCorrectors == 1
    assert control.nCorrectors == 2
    assert control.nNonOrthogonalCorrectors == 0
    assert control.momentumPredictor() is True


def test_a_piso_case_is_read_through_the_piso_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The block the case ships picks the config class bound to it."""
    monkeypatch.chdir(_PISO_CAVITY.build_at(tmp_path / "piso_cavity").path)
    config = load_pimple_config()
    assert isinstance(config, PisoAlgorithmConfig)
    assert config.nCorrectors == 2


def test_n_outer_correctors_stays_one_even_if_the_piso_block_asks_for_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PISO has no outer loop: the key is pinned, not read.

    Derived from the piso_cavity fvSolution with ``patch`` (TEST_STYLE rule 3), since
    no pisoFoam tutorial writes ``nOuterCorrectors`` into a PISO block.
    """
    case = (_PISO_CAVITY | patch("system/fvSolution", **{"PISO.nOuterCorrectors": 7})).build_at(
        tmp_path / "piso_cavity"
    )

    monkeypatch.chdir(case.path)
    assert load_pimple_config().nOuterCorrectors == 1
    assert create_pimple_control(load_pimple_config()).nOuterCorrectors == 1


def test_pimple_block_still_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing PIMPLE path keeps reading all keys."""
    monkeypatch.chdir(_PIMPLE_FULL.build_at(tmp_path / "pimple_full").path)
    control = create_pimple_control(load_pimple_config())
    assert control.nOuterCorrectors == 2
    assert control.nCorrectors == 3
    assert control.nNonOrthogonalCorrectors == 1
    assert control.momentumPredictor() is False
    assert control.turbCorr() is False
    # pimpleControl::read() defaults for the two keys the dict leaves out
    assert control.turbOnFinalIterOnly is True
    assert control.finalOnLastPimpleIterOnly is False


def test_turbulence_correction_switches_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`turbOnFinalIterOnly no` opens the correction gate in every outer iteration."""
    monkeypatch.chdir(
        _PIMPLE_TURB_EVERY_ITERATION.build_at(tmp_path / "pimple_turb_every_iteration").path
    )
    control = create_pimple_control(load_pimple_config())
    assert control.turbOnFinalIterOnly is False
    assert control.finalOnLastPimpleIterOnly is True

    corrections = []
    while control.loop():
        corrections.append(control.turbCorr())
    assert corrections == [True, True, True]
