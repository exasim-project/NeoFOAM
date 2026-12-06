# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``read_neon_mules_controls``: the kernel controls, and the settings the NeoN kernels refuse.

``cases/damBreak_mules`` holds the interFoam damBreak ``fvSolution`` and ``fvSchemes``
(``cAlpha 1``, ``nLimiterIter 5``, vanLeer/linear alpha schemes, a Gauss linear gradient),
which the kernels implement. Each refused variant changes one entry of a copy through
``DictFile``, OpenFOAM's own reader/writer, and must fail naming that entry. Only
dictionaries are read, so no mesh or NeoN runtime is needed.
"""

import shutil
from pathlib import Path
from typing import Any

import pytest

from neofoam.algorithms.mules import read_mules_alpha_controls
from neofoam.algorithms.mules.neon import NeoNMulesControls, read_neon_mules_controls
from neofoam.io import DictFile

_CASE = Path(__file__).parent / "cases" / "damBreak_mules"
_ALPHA = ("solvers", '"alpha.water.*"')

# (file, entry, value) edits per variant, applied in order.
_Edits = list[tuple[str, tuple[str, ...], Any]]

REFUSED: dict[str, tuple[_Edits, str]] = {
    "upwind_alpha": (
        [("fvSchemes", ("divSchemes", "div(phi,alpha)"), "Gauss upwind")],
        "div\\(phi,alpha\\)",
    ),
    "upwind_alpha_without_compression": (
        [
            ("fvSolution", (*_ALPHA, "cAlpha"), 0),
            ("fvSchemes", ("divSchemes", "div(phi,alpha)"), "Gauss upwind"),
        ],
        "div\\(phi,alpha\\)",
    ),
    "compression_scheme": (
        [("fvSchemes", ("divSchemes", "div(phirb,alpha)"), "Gauss interfaceCompression")],
        "div\\(phirb,alpha\\)",
    ),
    "least_squares_gradient": (
        [("fvSchemes", ("gradSchemes", "default"), "leastSquares")],
        "gradSchemes/default",
    ),
    "least_squares_nHat": (
        [("fvSchemes", ("gradSchemes", "nHat"), "leastSquares")],
        "gradSchemes/nHat",
    ),
    "localEuler": ([("fvSchemes", ("ddtSchemes", "default"), "localEuler")], "localEuler"),
    "extremaCoeff": ([("fvSolution", (*_ALPHA, "extremaCoeff"), 0.5)], "extremaCoeff"),
    "boundaryExtremaCoeff": (
        [("fvSolution", (*_ALPHA, "boundaryExtremaCoeff"), 0.5)],
        "boundaryExtremaCoeff",
    ),
    "smoothLimiter": ([("fvSolution", (*_ALPHA, "smoothLimiter"), 0.5)], "smoothLimiter"),
}

ACCEPTED: dict[str, tuple[_Edits, NeoNMulesControls]] = {
    "damBreak": ([], NeoNMulesControls(1.0, 5)),
    # Without compression div(phirb,alpha) is never formed.
    "compression_scheme_without_compression": (
        [
            ("fvSolution", (*_ALPHA, "cAlpha"), 0),
            ("fvSchemes", ("divSchemes", "div(phirb,alpha)"), "Gauss interfaceCompression"),
        ],
        NeoNMulesControls(0.0, 5),
    ),
    # nHat is the gradient the interface normal reads; it overrides the default.
    "linear_nHat_over_least_squares_default": (
        [
            ("fvSchemes", ("gradSchemes", "default"), "leastSquares"),
            ("fvSchemes", ("gradSchemes", "nHat"), "Gauss linear"),
        ],
        NeoNMulesControls(1.0, 5),
    ),
    "CrankNicolson": (
        [("fvSchemes", ("ddtSchemes", "ddt(alpha)"), "CrankNicolson 0.9")],
        NeoNMulesControls(1.0, 5),
    ),
}


def _case_with(edits: _Edits, tmp_path: Path) -> Path:
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    for file_name, entry, value in edits:
        dict_file = DictFile(case / "system" / file_name)
        dict_file.set(entry, value)
        dict_file.write()
    return case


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
