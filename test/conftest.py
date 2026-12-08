# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Fixtures every test can use: the module's case, built, and ``prepare_case``."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import _helpers
import pytest

from neofoam.tooling.casebuild import CaseDir, Pipeline


@pytest.fixture
def case(pipeline: Pipeline, tmp_path: Path) -> CaseDir:
    """The module's ``pipeline`` fixture, built in ``tmp_path / "case"``."""
    return pipeline.build_at(tmp_path / "case")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--keep-cases",
        action="store_true",
        help="keep every case built with prepare_case (a failed test's case is always kept)",
    )


@pytest.fixture
def prepare_case(
    request: pytest.FixtureRequest,
) -> Callable[[Pipeline], AbstractContextManager[CaseDir]]:
    """Build a pipeline in ``.cases/<test name>`` next to the test file, for a ``with`` block.

    ``with prepare_case(pipeline) as case:`` -- see :func:`_helpers.prepare_case`.
    """
    path = request.path.parent / ".cases" / request.node.name
    keep = request.config.getoption("--keep-cases")
    return lambda pipeline: _helpers.prepare_case(pipeline, path, keep=keep)
