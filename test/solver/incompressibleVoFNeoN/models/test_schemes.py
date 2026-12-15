# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``_load_schemes``: a scheme the typed fvSchemes slices cannot parse is not implemented.

The typed schemes know OpenFOAM's common interpolations only; interFoam cases also use
``interfaceCompression`` (alpha) and the vector limiters (momentum). Such a case must stop
naming ``system/fvSchemes`` and the entry, while a missing entry stays the validation error
that names it. damBreak's fvSchemes (``DAM_BREAK_DICTS``) with one entry patched or removed.
"""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from neofoam.solver.incompressibleVoFNeoN.models._schemes import _load_schemes
from neofoam.solver.incompressibleVoFNeoN.models.alpha_advection.mules import MulesFvSchemes
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSchemes,
)
from neofoam.tooling.casebuild import Step, patch

from ...incompressibleVoF.dam_break import DAM_BREAK_DICTS

# The slice, the fvSchemes edit, the error and its text.
VARIANTS: dict[str, tuple[Any, Step, type[Exception], str]] = {
    "interfaceCompression_alpha": (
        MulesFvSchemes,
        patch(
            "system/fvSchemes",
            {"divSchemes.div(phi,alpha)": "Gauss interfaceCompression vanLeer 1"},
        ),
        NotImplementedError,
        "system/fvSchemes .*divSchemes/div\\(phi,alpha\\)",
    ),
    "limitedLinearV_momentum": (
        PimpleFvSchemes,
        patch("system/fvSchemes", {"divSchemes.div(rhoPhi,U)": "Gauss limitedLinearV 1"}),
        NotImplementedError,
        "system/fvSchemes .*divSchemes/div\\(rhoPhi,U\\)",
    ),
    "momentum_missing": (
        PimpleFvSchemes,
        patch("system/fvSchemes", remove=["divSchemes.div(rhoPhi,U)"]),
        ValidationError,
        "div\\(rhoPhi,U\\)",
    ),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_load_schemes_refuses_an_unreadable_case(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schemes_slice, edit, error, text = VARIANTS[name]
    monkeypatch.chdir((DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path)

    with pytest.raises(error, match=text):
        _load_schemes(schemes_slice)
