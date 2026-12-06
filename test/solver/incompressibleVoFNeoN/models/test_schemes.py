# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``_load_schemes``: a scheme the typed fvSchemes slices cannot parse is not implemented.

The typed schemes know OpenFOAM's common interpolations only; interFoam cases also use
``interfaceCompression`` (alpha) and the vector limiters (momentum). Such a case must stop
naming ``system/fvSchemes`` and the entry, while a missing entry stays the validation error
that names it. ``tutorials/damBreak``'s fvSchemes with one entry changed through ``DictFile``.
"""

import shutil
from pathlib import Path
from typing import Any, Optional

import pytest
from pydantic import ValidationError

from neofoam.io import DictFile
from neofoam.solver.incompressibleVoFNeoN.models._schemes import _load_schemes
from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection.mules import MulesFvSchemes
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSchemes,
)

_CASE = Path(__file__).parents[4] / "tutorials" / "damBreak"

# The slice, the edited fvSchemes entry and its value (None removes it), the error, its text.
VARIANTS: dict[str, tuple[Any, tuple[str, str], Optional[str], type[Exception], str]] = {
    "interfaceCompression_alpha": (
        MulesFvSchemes,
        ("divSchemes", "div(phi,alpha)"),
        "Gauss interfaceCompression vanLeer 1",
        NotImplementedError,
        "system/fvSchemes .*divSchemes/div\\(phi,alpha\\)",
    ),
    "limitedLinearV_momentum": (
        PimpleFvSchemes,
        ("divSchemes", "div(rhoPhi,U)"),
        "Gauss limitedLinearV 1",
        NotImplementedError,
        "system/fvSchemes .*divSchemes/div\\(rhoPhi,U\\)",
    ),
    "momentum_missing": (
        PimpleFvSchemes,
        ("divSchemes", "div(rhoPhi,U)"),
        None,
        ValidationError,
        "div\\(rhoPhi,U\\)",
    ),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_load_schemes_refuses_an_unreadable_case(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schemes_slice, entry, value, error, text = VARIANTS[name]
    shutil.copytree(_CASE, tmp_path / "case")
    schemes = DictFile(tmp_path / "case" / "system" / "fvSchemes")
    if value is None:
        schemes.remove(entry)
    else:
        schemes.set(entry, value)
    schemes.write()
    monkeypatch.chdir(tmp_path / "case")

    with pytest.raises(error, match=text):
        _load_schemes(schemes_slice)
