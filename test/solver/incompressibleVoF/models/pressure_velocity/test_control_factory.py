# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the incompressibleVoF PIMPLE control factory.

The factory builds the control from the ``PIMPLE`` subdict of
``system/fvSolution`` that the pressure-velocity runtime loads from the cwd, so
each test chdirs into a real case directory (dict-reading tests load real
OpenFOAM case files, never a dict-as-string). The synthetic PIMPLE dicts are
forks of ``cases/pimple`` built by the package conftest's ``pimple_case``
fixture from :data:`~conftest.PIMPLE_VARIANTS`; that case lives one package up
because ``test_turbulence_correction.py`` drives the same controls through the
solver's turbulence step.

Two of them are unmodified upstream tutorial files, and they are what the
regression in this module is about — the five interFoam / interIsoFoam
verification cases drive the pressure correction with ``nCorrectors 1`` (or a
frozen-flow single corrector), which the factory used to hard-fail with *"the
PISO pressure correction requires nCorrectors >= 2"*:

* ``cases/interFoam_damBreakPorousBaffle`` — ``system/fvSolution`` from
  ``$FOAM_TUTORIALS/multiphase/interFoam/RAS/damBreakPorousBaffle``
  (``nCorrectors 1``);
* ``cases/interIsoFoam_discInConstantFlow`` — from
  ``$FOAM_TUTORIALS/multiphase/interIsoFoam/discInConstantFlow``: the
  ``frozenFlow yes`` idiom with the deliberate ``nCorrectors -1`` /
  ``nNonOrthogonalCorrectors -1`` sentinels. The factory must skip the
  pressure-velocity solve for it (a :class:`FrozenFlowControl`, no
  :class:`PimpleControl`) rather than reject the negative counts.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from neofoam.algorithms.solution_loop.control import PimpleControl
from neofoam.solver.incompressibleVoF.models.pressure_velocity.base import (
    PressureVelocityAlgorithm,
)
from neofoam.solver.incompressibleVoF.models.pressure_velocity.control_factory import (
    FrozenFlowControl,
    VofPimpleAlgorithmConfig,
    create_pimple_control,
)

_CASES = Path(__file__).parents[2] / "cases"


def _loaded_controls() -> VofPimpleAlgorithmConfig:
    """The PIMPLE block the runtime loads from the case in the cwd."""
    controls: VofPimpleAlgorithmConfig = (
        PressureVelocityAlgorithm.detect_and_create().config.vof_pimple_algorithm_config
    )
    return controls


def test_missing_ncorrectors_defaults_to_one(
    monkeypatch: pytest.MonkeyPatch, pimple_case: Callable[[str], Path]
) -> None:
    """Absent nCorrectors falls back to 1 — ``pimpleControl.C``'s ``getOrDefault``."""
    monkeypatch.chdir(pimple_case("defaults"))
    control = create_pimple_control(_loaded_controls())
    assert control.nCorrectors == 1
    assert control.momentumPredictor() is False


def test_all_pimple_keys_are_read(
    monkeypatch: pytest.MonkeyPatch, pimple_case: Callable[[str], Path]
) -> None:
    monkeypatch.chdir(pimple_case("full"))
    control = create_pimple_control(_loaded_controls())
    assert control.nOuterCorrectors == 2
    assert control.nCorrectors == 3
    assert control.nNonOrthogonalCorrectors == 1
    assert control.momentumPredictor() is False
    assert control.turbCorr() is False


def test_real_interfoam_case_with_single_corrector_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real damBreakPorousBaffle case (nCorrectors 1) builds the control
    instead of raising the old ``nCorrectors >= 2`` error."""
    monkeypatch.chdir(_CASES / "interFoam_damBreakPorousBaffle")
    control = create_pimple_control(_loaded_controls())
    assert isinstance(control, PimpleControl)
    assert control.nCorrectors == 1
    assert control.nOuterCorrectors == 3
    assert control.momentumPredictor() is False


@pytest.mark.parametrize(
    "case_name, turb_on_final_iter_only, expected_turb_corr",
    [
        # pimpleControl::read()'s default is ``turbOnFinalIterOnly true``, and
        # the ``outer3`` base leaves the key out as every interFoam tutorial
        # does — so the correction has to land on the third outer corrector alone.
        pytest.param("outer3", True, [False, False, True], id="default"),
        # The same case with ``turbOnFinalIterOnly no``.
        pytest.param("turb_every_outer", False, [True, True, True], id="no"),
    ],
)
def test_turb_on_final_iter_only_places_the_correction_where_the_case_asks(
    monkeypatch: pytest.MonkeyPatch,
    pimple_case: Callable[[str], Path],
    case_name: str,
    turb_on_final_iter_only: bool,
    expected_turb_corr: list[bool],
) -> None:
    monkeypatch.chdir(pimple_case(case_name))
    control = create_pimple_control(_loaded_controls())
    assert control.turbOnFinalIterOnly is turb_on_final_iter_only
    assert [control.loop() and control.turbCorr() for _ in range(3)] == expected_turb_corr


def test_frozen_flow_skips_pressure_velocity_and_the_turbulence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """frozenFlow yes with the -1 sentinel counts builds a FrozenFlowControl
    (no PimpleControl, no ValidationError) that switches the solve off."""
    monkeypatch.chdir(_CASES / "interIsoFoam_discInConstantFlow")
    control = create_pimple_control(_loaded_controls())
    # No PimpleControl is built, so the -1 sentinels never hit its ge=1 bound.
    assert isinstance(control, FrozenFlowControl)
    # The outer loop still runs exactly one pass (so alpha advection runs once
    # per step), then closes and re-arms for the next time step.
    assert control.loop() is True
    assert control.finalIter() is True
    assert control.loop() is False
    assert control.loop() is True
    # interIsoFoam ``continue``s out of the outer corrector before the
    # turbulence correction, so the frozen-flow control answers no.
    assert control.turbCorr() is False


def test_frozen_flow_no_with_negative_correctors_still_raises(
    monkeypatch: pytest.MonkeyPatch, pimple_case: Callable[[str], Path]
) -> None:
    """Negative corrector counts WITHOUT frozenFlow are a real misconfiguration:
    the ge=1/ge=0 bounds must still reject them (the fix must not mask typos)."""
    monkeypatch.chdir(pimple_case("negative_correctors"))
    with pytest.raises(ValidationError):
        create_pimple_control(_loaded_controls())
