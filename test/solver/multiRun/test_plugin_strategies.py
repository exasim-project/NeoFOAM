# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``system/coupling.yaml`` names the mapping and acceleration of a coupling plugin.

The fixture imports ``fake_plugin.py``, which registers on import, and unregisters it
after the test, so no other test sees its types. The mapping is the identity (both
patches lie at x = 1), so the run reaches the profile of ``test_coupled_slabs`` within
its 1e-8 K: ``SLAB_TOL``, 1e-8 K of ~400 K, in units of the expected peak.
"""

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from pydantic import ValidationError

from neofoam.core.plugin_system import PluginSystem
from neofoam.framework.coupling import CouplingConfig
from neofoam.solver.multiRun import run
from neofoam.tooling.casebuild import patch
from solver.multiRun.cases import COUPLED_SLABS, COUPLED_SLABS_PROFILE, loop

PLUGIN = "solver.multiRun.fake_plugin"
SLAB_TOL = 2.5e-11


@pytest.fixture
def plugin() -> Iterator[ModuleType]:
    module = importlib.import_module(PLUGIN)
    yield module
    PluginSystem.remove_plugin_model("CouplingMapping", module.RadialBasis)
    PluginSystem.remove_plugin_model("CouplingAcceleration", module.QuasiNewton)
    del sys.modules[PLUGIN]


def _case(tmp_path: Path, columns: str = "columns") -> Path:
    """``coupled_slabs`` mapped and accelerated by ``fake_plugin.py``, with options; the
    acceleration's option ``columns`` spelt ``columns``."""
    acceleration = {"type": "fake-iqn", "relaxation": 0.7, columns: 3}
    exchange = {
        "name": "interface",
        "ports": {"left": "right", "right": "left"},
        "mapping": {"type": "fake-rbf", "radius": 0.25},
    }
    variant = loop(
        "coupled_slabs", exchanges=[{"name": "interface", "acceleration": acceleration}]
    ) | patch("system/coupling.yaml", exchanges=[exchange])
    return (COUPLED_SLABS | variant).build_at(tmp_path / "case").path


def test_multiRun_couples_through_the_strategies_of_a_plugin(
    plugin: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path))

    regions = run()

    assert plugin.calls["fake-rbf"] > 0
    assert plugin.calls["fake-iqn"] > 0
    for region, expected in COUPLED_SLABS_PROFILE.items():
        assert_close(regions[region].fields["T"], np.array(expected), SLAB_TOL, f"region {region}")


def test_coupling_config_reads_the_options_of_a_plugin_strategy(
    plugin: ModuleType, tmp_path: Path
) -> None:
    config = CouplingConfig.load(case_dir=_case(tmp_path))

    mapping: Any = config.exchanges[0].mapping
    acceleration: Any = config.couplings[0].exchanges[0].acceleration
    assert (type(mapping), mapping.radius) == (plugin.RadialBasis, 0.25)
    assert (type(acceleration), acceleration.columns) == (plugin.QuasiNewton, 3)


def test_coupling_config_naming_an_unregistered_strategy_raises(tmp_path: Path) -> None:
    with pytest.raises(
        ValidationError,
        match=r"exchanges.0.mapping.mapping\n.*Input tag 'fake-rbf' .* expected tags: "
        r"'identity', 'nearest-neighbor'",
    ):
        CouplingConfig.load(case_dir=_case(tmp_path))


def test_a_wrong_option_of_a_plugin_strategy_raises_naming_it(
    plugin: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(
        ValidationError,
        match=r"acceleration.fake-iqn.columns\n.*Field required.*\n.*\n.*acceleration.fake-iqn."
        r"column\n.*Extra inputs",
    ):
        CouplingConfig.load(case_dir=_case(tmp_path, columns="column"))
