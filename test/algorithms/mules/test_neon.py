# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``check_neon_mules_case``: the settings the NeoN MULES kernels refuse.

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
from neofoam.algorithms.mules.neon import check_neon_mules_case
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
    "least_squares_alpha_gradient": (
        _schemes("gradSchemes", "grad(alpha.water)", "leastSquares"),
        "gradSchemes/grad\\(alpha.water\\)",
    ),
    # nHat has its own scheme; vanLeer's gradient falls back to the default.
    "least_squares_default_under_linear_nHat": (
        empty()
        | _schemes("gradSchemes", "default", "leastSquares")
        | _schemes("gradSchemes", "nHat", "Gauss linear"),
        "gradSchemes/default",
    ),
    "limited_nHat_interpolation": (
        _schemes("interpolationSchemes", "interpolate(nHat)", "limitedLinear 1"),
        "interpolate\\(nHat\\)",
    ),
    "localEuler": (_schemes("ddtSchemes", "default", "localEuler"), "localEuler"),
    "extremaCoeff": (alpha_controls(extremaCoeff=0.5), "extremaCoeff"),
    "boundaryExtremaCoeff": (
        alpha_controls(boundaryExtremaCoeff=0.5),
        "boundaryExtremaCoeff",
    ),
    "smoothLimiter": (alpha_controls(smoothLimiter=0.5), "smoothLimiter"),
    "curvature_smoothing": (alpha_controls(nAlphaSmoothCurvature=2), "nAlphaSmoothCurvature"),
}

ACCEPTED: dict[str, Pipeline | Step] = {
    "damBreak": empty(),
    # Without compression neither div(phirb,alpha) nor nHatf is formed.
    "compression_schemes_without_compression": (
        empty()
        | alpha_controls(cAlpha=0)
        | _schemes("interpolationSchemes", "interpolate(nHat)", "limitedLinear 1")
        | _schemes("divSchemes", "div(phirb,alpha)", "Gauss interfaceCompression")
    ),
    # The interface normal reads nHat and vanLeer grad(alpha.water); both override the default.
    "linear_alpha_gradients_over_least_squares_default": (
        empty()
        | _schemes("gradSchemes", "default", "leastSquares")
        | _schemes("gradSchemes", "nHat", "Gauss linear")
        | _schemes("gradSchemes", "grad(alpha.water)", "Gauss linear")
    ),
    "CrankNicolson": _schemes("ddtSchemes", "ddt(alpha)", "CrankNicolson 0.9"),
}


def _case_with(edits: Pipeline | Step, tmp_path: Path) -> Path:
    return (from_template(_DAM_BREAK) | edits).build_at(tmp_path / "case").path


@pytest.mark.parametrize("name", list(REFUSED))
def test_check_refuses_what_the_kernels_do_not_implement(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, entry = REFUSED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))
    controls = read_mules_alpha_controls("alpha.water")

    with pytest.raises(NotImplementedError, match=entry):
        check_neon_mules_case("alpha.water", controls)


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_check_accepts_what_the_kernels_implement(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case_with(ACCEPTED[name], tmp_path))

    check_neon_mules_case("alpha.water", read_mules_alpha_controls("alpha.water"))
