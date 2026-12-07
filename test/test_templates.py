# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Every file under ``test/_templates`` is a plain OpenFOAM dictionary that ``patch`` can edit.

A template entry is written out: no regex key (an appended override would land after the
pattern and lose to it) and no ``$``/``#`` macro (``patch`` rewrites the file and refuses
one). Each file is read with pybFoam, the way OpenFOAM reads it, and patched in a copy.
"""

from pathlib import Path

import pybFoam as pyf
import pytest

from neofoam.tooling.casebuild import from_template, patch

TEMPLATES = Path(__file__).parent / "_templates"

TEMPLATE_FILES = sorted(
    path.relative_to(TEMPLATES)
    for path in TEMPLATES.glob("*/**/*")
    if path.is_file() and "__pycache__" not in path.parts
)


def _regex_keys(dictionary: pyf.dictionary, prefix: str = "") -> list[str]:
    """The address of every regex key in *dictionary*, nested ones included."""
    found = []
    for key in map(str, dictionary.toc()):
        if dictionary.isPattern(key):
            found.append(prefix + key)
        elif dictionary.isDict(key):
            found += _regex_keys(dictionary.subDict(key), f"{prefix}{key}.")
    return found


@pytest.mark.parametrize("template_file", TEMPLATE_FILES, ids=str)
def test_template_file_has_no_regex_key(template_file: Path) -> None:
    dictionary = pyf.dictionary.read(str(TEMPLATES / template_file))

    assert _regex_keys(dictionary) == []


@pytest.mark.parametrize("template_file", TEMPLATE_FILES, ids=str)
def test_template_file_has_no_macro(template_file: Path, tmp_path: Path) -> None:
    template, *rel_path = template_file.parts
    case = from_template(TEMPLATES / template).build_at(tmp_path / template)

    patch("/".join(rel_path))(case)  # raises ValueError on a $ or # macro
