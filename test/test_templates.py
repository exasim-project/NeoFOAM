# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Every test template is a plain OpenFOAM dictionary that ``patch`` can edit.

A template entry is written out: no regex key (an appended override would land after the
pattern and lose to it) and no ``$``/``#`` macro (``patch`` rewrites the file and refuses
one). Each file is read with pybFoam, the way OpenFOAM reads it, and patched in a copy.

The templates are the folders under ``test/_templates`` and every other folder a test builds
from with ``from_template`` or lays over one with ``copy``, listed in ``TEMPLATES``. Not listed:
the ``test/tooling/casebuild/cases`` fixtures (regex keys and macros on purpose),
``pitzDailySteady/solution/regexEquations`` (tests regex solver keys) and non-dictionary files
(``preprocess.yaml``, ``config.bj.json``).
"""

from pathlib import Path

import pybFoam as pyf
import pytest

from neofoam.tooling.casebuild import from_template, patch

TEST = Path(__file__).parent

TEMPLATES = sorted(
    path for path in (TEST / "_templates").iterdir() if path.is_dir() and path.name != "__pycache__"
) + [
    TEST / path
    for path in (
        "_cases/setup_advection",
        "_cases/setup_backwardDdt",
        "_cases/setup_ddtCorr",
        "_cases/setup_operator",
        "solver/incompressibleFluid/cases/control_only",
        "solver/incompressibleFluid/cases/four_cell_channel/common",
        "solver/incompressibleFluid/cases/lid_driven_cavity_3x3",
        "solver/incompressibleFluid/cases/moving_four_cell_channel",
        "solver/incompressibleFluid/preprocess_case",
        "solver/incompressibleFluidNeoN/cases/mrf_rotor_box",
        "solver/incompressibleFluidNeoN/cases/pitzDailySteady/solution/simplec",
        "solver/incompressibleFluidNeoN/cases/pitzDailySteady/system",
        "solver/incompressibleFluidNeoN/cases/turbulentBox",
        "solver/incompressibleVoF/cases/alphaCourant/common",
        "solver/incompressibleVoF/cases/alphaCourant/interFoam",
        "solver/incompressibleVoF/cases/alphaCourant/row4",
        "solver/incompressibleVoF/cases/alphaCourant/single_cell",
        "solver/incompressibleVoF/cases/damBreakBox",
        "solver/incompressibleVoF/cases/pimple",
        "solver/incompressibleVoF/cases/vof_four_cell_channel/common",
        "solver/incompressibleVoF/cases/vof_four_cell_channel/duct",
        "turbulence/turbulence_box",
        "turbulence/wall_function_base",
    )
]

TEMPLATE_FILES = sorted(
    (template, path.relative_to(template))
    for template in TEMPLATES
    for path in template.glob("**/*")
    if path.is_file()
    and "__pycache__" not in path.parts
    and path.suffix not in {".py", ".yaml", ".json"}
)


def _id(template_file: tuple[Path, Path]) -> str:
    template, rel_path = template_file
    return str((template / rel_path).relative_to(TEST))


def _regex_keys(dictionary: pyf.dictionary, prefix: str = "") -> list[str]:
    """The address of every regex key in *dictionary*, nested ones included."""
    found = []
    for key in map(str, dictionary.toc()):
        if dictionary.isPattern(key):
            found.append(prefix + key)
        elif dictionary.isDict(key):
            found += _regex_keys(dictionary.subDict(key), f"{prefix}{key}.")
    return found


@pytest.mark.parametrize("template_file", TEMPLATE_FILES, ids=_id)
def test_template_file_has_no_regex_key(template_file: tuple[Path, Path]) -> None:
    template, rel_path = template_file
    dictionary = pyf.dictionary.read(str(template / rel_path))

    assert _regex_keys(dictionary) == []


@pytest.mark.parametrize("template_file", TEMPLATE_FILES, ids=_id)
def test_template_file_has_no_macro(template_file: tuple[Path, Path], tmp_path: Path) -> None:
    template, rel_path = template_file
    case = from_template(template).build_at(tmp_path / "case")

    patch(rel_path.as_posix())(case)  # raises ValueError on a $ or # macro
