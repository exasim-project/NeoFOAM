# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Fixtures every test can use: the module's case, built, ``prepare_case``, ``restore_plugins``."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path

import _helpers
import pytest

from neofoam.core.plugin_system import PluginSystem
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


@pytest.fixture
def restore_plugins() -> Iterator[None]:
    """Unregister the plugins and families a test registered: registries are process-wide."""
    before = {family: list(plugins) for family, plugins in PluginSystem.list_plugins().items()}
    yield
    # Dropped whole: remove_plugin_model cannot rebuild a family left with no plugins.
    for family in set(PluginSystem.list_plugins()) - set(before):
        del PluginSystem._registry[family]
    for family, plugins in PluginSystem.list_plugins().items():
        for plugin_cls in list(plugins):
            if plugin_cls not in before[family]:
                PluginSystem.remove_plugin_model(family, plugin_cls)
