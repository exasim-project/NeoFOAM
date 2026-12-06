# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN's MULES model refuses surface tension, which it does not apply yet.

The base case is ``tutorials/damBreak``, whose ``sigma 0.07`` must be refused rather than
run as ``sigma 0``; the accepted variant sets ``sigma 0`` in a copy through ``DictFile``.
Only ``constant/transportProperties`` is read.
"""

import shutil
from pathlib import Path

import pytest

from neofoam.io import DictFile
from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection.mules import (
    _check_no_surface_tension,
)

_CASE = Path(__file__).parents[5] / "tutorials" / "damBreak"


def test_check_no_surface_tension_refuses_a_nonzero_sigma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(_CASE)

    with pytest.raises(NotImplementedError, match="sigma"):
        _check_no_surface_tension()


def test_check_no_surface_tension_accepts_sigma_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(_CASE, tmp_path / "case")
    transport = DictFile(tmp_path / "case" / "constant" / "transportProperties")
    transport.set("sigma", 0)
    transport.write()
    monkeypatch.chdir(tmp_path / "case")

    _check_no_surface_tension()
