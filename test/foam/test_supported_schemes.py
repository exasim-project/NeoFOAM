# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``require_scheme`` judges the fvSchemes entry OpenFOAM reads: the key, a regex key or default."""

from pathlib import Path

import pytest

from neofoam.foam.supported_schemes import require_scheme
from neofoam.tooling.casebuild import empty, write

ACCEPTED: dict[str, dict[str, str]] = {
    "key": {"default": "leastSquares", "nHat": "Gauss linear"},
    "default": {"default": "Gauss linear"},
    "regex_key": {"default": "leastSquares", '"nH.*"': "Gauss linear"},
}

# The gradSchemes and the entry the refusal names.
REFUSED: dict[str, tuple[dict[str, str], str]] = {
    "key": ({"default": "Gauss linear", "nHat": "leastSquares"}, "gradSchemes/nHat"),
    "default": ({"default": "leastSquares"}, "gradSchemes/default"),
    "regex_key": ({"default": "Gauss linear", '"nH.*"': "leastSquares"}, "gradSchemes/nHat"),
    "absent": ({"grad(U)": "Gauss linear"}, "gradSchemes/default"),
}


def _enter_case(
    grad_schemes: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schemes = empty() | write("system/fvSchemes", {"gradSchemes": grad_schemes})
    monkeypatch.chdir(schemes.build_at(tmp_path / "case").path)


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_require_scheme_accepts_the_supported_scheme(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enter_case(ACCEPTED[name], tmp_path, monkeypatch)

    require_scheme("gradSchemes", "nHat", "Gauss linear")


@pytest.mark.parametrize("name", list(REFUSED))
def test_require_scheme_names_the_entry_it_refuses(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grad_schemes, entry = REFUSED[name]
    _enter_case(grad_schemes, tmp_path, monkeypatch)

    with pytest.raises(NotImplementedError, match=entry):
        require_scheme("gradSchemes", "nHat", "Gauss linear")
