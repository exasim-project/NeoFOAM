# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Dictionary reads the NeoN PIMPLE build performs, tested without a solver run.

``pimpleAlgorithm`` decides three things from ``system/fvSolution``: which
control block the case ships (``PIMPLE`` or ``PISO``), the corrector counts in
it, and the momentumPredictor switch. The block is picked from the case file
(``cases/<blocks>``); the counts and switches are read by
``PimpleAlgorithmConfig``, whose tests here build in-memory NeoN dictionaries
with the NeoN API. A real pisoFoam case initializing stays covered by
``test_control_block_selection``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import neon._neon as nn  # NeoN Python bindings
import pytest

from neofoam import neofoam_bindings as nfb  # NeoFOAM Python bindings
from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig
from neofoam.io import Dictionary
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    _control_block_name,
    pimpleNeoN,
)

_CASES = Path(__file__).parent / "cases"


def _fv_solution(case: str) -> Path:
    """The ``system/fvSolution`` of ``cases/<case>``, which holds empty control blocks."""
    return _CASES / case / "system" / "fvSolution"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("pimple", "PIMPLE"),
        ("piso", "PISO"),
        ("pimple_piso", "PIMPLE"),
    ],
    ids=["pimpleFoam case", "pisoFoam case", "both blocks"],
)
def test_control_block_name_selects_the_block_the_case_ships(case: str, expected: str) -> None:
    """PIMPLE wins where both are written; a PISO-only case selects PISO."""
    fv_solution = _fv_solution(case)

    assert _control_block_name(fv_solution) == expected


def test_control_block_name_without_either_block_raises() -> None:
    """A case with no control block is named as such, not left to fail in NeoN.

    The unguarded ``subDict("PIMPLE")`` this replaced raised NeoN's
    ``Key 'PIMPLE' not found in Dictionary``, naming neither file nor alternative.
    """
    with pytest.raises(ValueError, match="neither a PIMPLE nor a PISO block"):
        _control_block_name(_fv_solution("no_control"))


def test_pressure_reference_uses_the_selected_control_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pressure reference is read from the same block as the corrector counts.

    ``set_ref_cell`` looks ``pRefCell``/``pRefValue`` up in the block it is handed,
    so a hardcoded ``"PIMPLE"`` aborted a pisoFoam case with a FOAM fatal *Entry
    'PIMPLE' not found*. Only ``set_ref_cell`` (which needs a runtime and a mesh)
    is stubbed, so the block name it receives is the observation.
    """
    passed: list[str] = []

    def record_algorithm(runtime: Any, field: str, algorithm: str) -> tuple[int, float, bool]:
        passed.append(algorithm)
        return (0, 0.0, False)

    monkeypatch.setattr(nfb, "set_ref_cell", record_algorithm)
    monkeypatch.chdir(_CASES / "piso")
    step = next(s for s in pimpleNeoN.build_steps() if s.name == "models.pressure_reference")

    step.initializer({"_neon_runtime": SimpleNamespace()})

    assert passed == ["PISO"]


def test_pimple_config_reads_the_corrector_count() -> None:
    """A written corrector count is returned instead of the default."""
    control = nn.Dictionary()
    control.insert_int("nCorrectors", 2)

    assert PimpleAlgorithmConfig.from_dict(Dictionary(control)).nCorrectors == 2


def test_pimple_config_corrector_count_falls_back_to_the_default() -> None:
    """An absent key yields OpenFOAM's default."""
    assert PimpleAlgorithmConfig.from_dict(Dictionary(nn.Dictionary())).nCorrectors == 1


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("yes", True),
        ("no", False),
        ("on", True),
        ("off", False),
        ("true", True),
        ("false", False),
        ("1", True),
        ("0", False),
        ("  Yes  ", True),
    ],
)
def test_pimple_config_reads_an_openfoam_switch_word(written: str, expected: bool) -> None:
    """Every switch spelling OpenFOAM accepts maps to the same boolean."""
    control = nn.Dictionary()
    # Two switches with opposite defaults (true, false), so an unread value shows up.
    control.insert_string("momentumPredictor", written)
    control.insert_string("finalOnLastPimpleIterOnly", written)

    controls = PimpleAlgorithmConfig.from_dict(Dictionary(control))

    assert (controls.momentumPredictor, controls.finalOnLastPimpleIterOnly) == (expected, expected)


def test_pimple_config_switch_falls_back_to_the_default() -> None:
    """An absent switch yields OpenFOAM's default (true)."""
    assert PimpleAlgorithmConfig.from_dict(Dictionary(nn.Dictionary())).momentumPredictor is True


def test_pimple_config_reads_a_switch_a_typed_getter_rejects() -> None:
    """The conversion stores switches as words, so the read must not use get_bool."""
    control = nn.Dictionary()
    control.insert_string("momentumPredictor", "no")
    with pytest.raises(TypeError, match="is a string, not a bool"):
        control.get_bool("momentumPredictor")

    assert PimpleAlgorithmConfig.from_dict(Dictionary(control)).momentumPredictor is False
