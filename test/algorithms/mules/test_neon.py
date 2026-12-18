# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``read_neon_mules_controls``: the kernel controls, and the settings the NeoN kernels refuse.

``incompressibleVoF``'s damBreak template holds the interFoam damBreak ``fvSolution`` and
``fvSchemes`` (``cAlpha 1``, ``nLimiterIter 5``, vanLeer/linear alpha schemes, a Gauss linear
gradient), which the kernels implement. Each refused variant changes entries of a copy with
casebuild's ``patch`` and must fail naming that entry. Only
dictionaries are read, so no mesh or NeoN runtime is needed.
"""

from pathlib import Path

import pytest
from solver.incompressibleVoF.dam_break import alpha_controls

from neofoam.algorithms.mules import read_mules_alpha_controls
from neofoam.algorithms.mules.neon import NeoNMulesControls, read_neon_mules_controls
from neofoam.tooling.casebuild import Pipeline, Step, empty, from_template, patch

_DAM_BREAK = Path(__file__).parents[2] / "solver" / "incompressibleVoF" / "cases" / "damBreak"


def _schemes(section: str, key: str, scheme: str) -> Step:
    return patch("system/fvSchemes", {(section, key): scheme})


REFUSED: dict[str, tuple[Pipeline | Step, str]] = {
    "upwind_alpha": (
        _schemes("divSchemes", "div(phi,alpha)", "Gauss upwind"),
        "div\\(phi,alpha\\)",
    ),
    "upwind_alpha_without_compression": (
        empty()
        | alpha_controls(cAlpha=0)
        | _schemes("divSchemes", "div(phi,alpha)", "Gauss upwind"),
        "div\\(phi,alpha\\)",
    ),
    "compression_scheme": (
        _schemes("divSchemes", "div(phirb,alpha)", "Gauss interfaceCompression"),
        "div\\(phirb,alpha\\)",
    ),
    "least_squares_gradient": (
        _schemes("gradSchemes", "default", "leastSquares"),
        "gradSchemes/default",
    ),
    "least_squares_nHat": (
        _schemes("gradSchemes", "nHat", "leastSquares"),
        "gradSchemes/nHat",
    ),
    "localEuler": (_schemes("ddtSchemes", "default", "localEuler"), "localEuler"),
    "extremaCoeff": (alpha_controls(extremaCoeff=0.5), "extremaCoeff"),
    "boundaryExtremaCoeff": (
        alpha_controls(boundaryExtremaCoeff=0.5),
        "boundaryExtremaCoeff",
    ),
    "smoothLimiter": (alpha_controls(smoothLimiter=0.5), "smoothLimiter"),
}

ACCEPTED: dict[str, tuple[Pipeline | Step, NeoNMulesControls]] = {
    "damBreak": (empty(), NeoNMulesControls(1.0, 5)),
    # Without compression div(phirb,alpha) is never formed.
    "compression_scheme_without_compression": (
        empty()
        | alpha_controls(cAlpha=0)
        | _schemes("divSchemes", "div(phirb,alpha)", "Gauss interfaceCompression"),
        NeoNMulesControls(0.0, 5),
    ),
    # nHat is the gradient the interface normal reads; it overrides the default.
    "linear_nHat_over_least_squares_default": (
        empty()
        | _schemes("gradSchemes", "default", "leastSquares")
        | _schemes("gradSchemes", "nHat", "Gauss linear"),
        NeoNMulesControls(1.0, 5),
    ),
    "CrankNicolson": (
        _schemes("ddtSchemes", "ddt(alpha)", "CrankNicolson 0.9"),
        NeoNMulesControls(1.0, 5),
    ),
}


def _case_with(edits: Pipeline | Step, tmp_path: Path) -> Path:
    return (from_template(_DAM_BREAK) | edits).build_at(tmp_path / "case").path


@pytest.mark.parametrize("name", list(REFUSED))
def test_read_neon_mules_controls_refuses_what_the_kernels_do_not_implement(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, entry = REFUSED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))
    controls = read_mules_alpha_controls("alpha.water")

    with pytest.raises(NotImplementedError, match=entry):
        read_neon_mules_controls("alpha.water", controls)


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_read_neon_mules_controls_returns_the_kernel_controls(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, expected = ACCEPTED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))

    controls = read_mules_alpha_controls("alpha.water")

    assert read_neon_mules_controls("alpha.water", controls) == expected
