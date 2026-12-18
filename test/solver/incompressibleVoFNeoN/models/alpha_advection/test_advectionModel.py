# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Runtime selection of the incompressibleVoFNeoN alpha-advection scheme (``advectionModel.py``).

The cases are ``incompressibleVoF``'s selection case ``damBreak_mules`` and its damBreak
dictionaries with the isoAdvector controls (``DAM_BREAK_DICTS | ISO_ADVECTOR``): a case must
name the same scheme in both solvers. MULES is the only member here, so an isoAdvector case
must fail by name rather than run MULES, and must select a scheme added through ``register``.
The "explicit MULES" variant patches ``advectionScheme`` back to MULES.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection import (
    advectionModel as advection_module,
)
from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection import (
    advectionModelNeoN,
    mulesNeoN,
)
from neofoam.tooling.casebuild import patch

from ....incompressibleVoF.dam_break import DAM_BREAK_DICTS, ISO_ADVECTOR

_CASES = Path(__file__).parents[3] / "incompressibleVoF/models/alpha_advection/cases"
_ISO_ADVECTOR = DAM_BREAK_DICTS | ISO_ADVECTOR


def test_registered_names_start_with_mules() -> None:
    assert advectionModelNeoN.registered_names() == ["MULES"]


def test_detect_and_create_selects_mules_from_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_CASES / "damBreak_mules")
    assert advectionModelNeoN.detect_and_create().spec is mulesNeoN


def test_detect_and_create_defaults_to_mules_without_fvSolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert advectionModelNeoN.detect_and_create().spec is mulesNeoN


def test_detect_and_create_explicit_mules_overrides_the_alpha_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (_ISO_ADVECTOR | patch("system/fvSolution", advectionScheme="MULES")).build_at(
        tmp_path / "case"
    )
    monkeypatch.chdir(case.path)
    assert advectionModelNeoN.detect_and_create().spec is mulesNeoN


def test_detect_and_create_raises_for_an_unregistered_isoadvector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_ISO_ADVECTOR.build_at(tmp_path / "case").path)
    with pytest.raises(ValueError, match="Unknown advectionScheme 'isoAdvector'"):
        advectionModelNeoN.detect_and_create()


def test_detect_and_create_selects_a_registered_scheme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(advection_module, "_SCHEMES", dict(advection_module._SCHEMES))
    added_scheme = SimpleNamespace(name="isoAdvectorNeoN")
    advectionModelNeoN.register("isoAdvector", added_scheme)
    monkeypatch.chdir(_ISO_ADVECTOR.build_at(tmp_path / "case").path)
    assert advectionModelNeoN.detect_and_create().spec is added_scheme
