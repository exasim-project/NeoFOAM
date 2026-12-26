# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A block of the coupledBlocks tutorial run alone: its coupled patch has no partner: it raises.

The run is a process of its own (``_helpers.run``); its error ends up in its log.
"""

from pathlib import Path

import pytest
from _helpers import run
from _templates.heat import COUPLED_BLOCKS

from solver.heatConductionNeoN._runs import build_meshed, solve_region


# left's interface is coupledHeatFlux, right's coupledTemperature
@pytest.mark.parametrize("region", ["left", "right"])
def test_uncoupled_block_with_a_coupled_patch_raises(tmp_path: Path, region: str) -> None:
    case = build_meshed(COUPLED_BLOCKS, tmp_path / "blocks", region)

    with pytest.raises(pytest.fail.Exception):
        run(case, solve_region, mesh_region=region)

    log = (case.path / "log.solve_region").read_text()
    assert "ValueError" in log, log[-3000:]
    assert "the case does not couple its region" in log, log[-3000:]
