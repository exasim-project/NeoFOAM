# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Each C++ unit-test case is defined once: in ``test/_cases/cpp.py``, and used in CMake.

``neofoam_unit_test(<test> <case> ...)`` runs the test in the case CTest builds from
``CASES[<case>]``. A case no unit test runs in is dead, and a unit test whose case has no
entry fails only at CTest time.
"""

import re
from pathlib import Path

from _cases.cpp import CASES

_TEST_DIR = Path(__file__).parent

_UNIT_TEST_CASE = re.compile(r"^\s*neofoam_unit_test\(\s*\w+\s+(\w+)", re.MULTILINE)


def test_every_unit_test_case_has_one_entry_in_cpp_py_and_the_other_way_round() -> None:
    used = {
        case
        for cmake_lists in _TEST_DIR.rglob("CMakeLists.txt")
        for case in _UNIT_TEST_CASE.findall(cmake_lists.read_text())
    }

    assert used == set(CASES)
