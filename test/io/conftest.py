# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

"""Shared fixtures for unit tests."""

import shutil
from pathlib import Path

import pytest

CONFIGS = Path(__file__).parent / "configs"


@pytest.fixture
def temp_fixture_copy(tmp_path):
    """Copy a config file to temp dir for modification tests.

    Usage:
        test_file = temp_fixture_copy("shared.json")
        # Modify test_file without affecting original
    """

    def _copy(fixture_name):
        src = CONFIGS / fixture_name
        dst = tmp_path / fixture_name
        shutil.copy(src, dst)
        return dst

    return _copy
