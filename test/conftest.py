# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Fixtures every test can use: the module's case, built."""

from pathlib import Path

import pytest

from neofoam.tooling.casebuild import CaseDir, Pipeline


@pytest.fixture
def case(pipeline: Pipeline, tmp_path: Path) -> CaseDir:
    """The module's ``pipeline`` fixture, built in ``tmp_path / "case"``."""
    return pipeline.build_at(tmp_path / "case")
