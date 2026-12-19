# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``advectionModelNeoN`` picks the scheme ``incompressibleVoF`` would, and refuses isoAdvector.

MULES is the only member, so a case with isoAdvector's controls (``ISO_ADVECTOR``) must fail by
name rather than run MULES.
"""

from pathlib import Path

import pytest

from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection import (
    advectionModelNeoN,
    mulesNeoN,
)
from neofoam.tooling.casebuild import Pipeline, empty, patch

from ....incompressibleVoF.dam_break import DAM_BREAK_DICTS, ISO_ADVECTOR

MULES_CASES: dict[str, Pipeline] = {
    "mules_controls": DAM_BREAK_DICTS,
    "no_fvSolution": empty(),
    "explicit_key_over_isoAdvector_controls": (
        DAM_BREAK_DICTS | ISO_ADVECTOR | patch("system/fvSolution", advectionScheme="MULES")
    ),
}


@pytest.mark.parametrize("name", list(MULES_CASES))
def test_detect_and_create_selects_mules(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(MULES_CASES[name].build_at(tmp_path / "case").path)

    assert advectionModelNeoN.detect_and_create().spec is mulesNeoN


def test_detect_and_create_refuses_isoAdvector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir((DAM_BREAK_DICTS | ISO_ADVECTOR).build_at(tmp_path / "case").path)

    with pytest.raises(ValueError, match="Unknown advectionScheme 'isoAdvector'"):
        advectionModelNeoN.detect_and_create()
