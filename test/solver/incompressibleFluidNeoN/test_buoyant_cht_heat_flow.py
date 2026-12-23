# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``wallHeatFlux`` table of a coupled interface is the heat flow the coupling sends.

``BUOYANT_CHT`` (see ``test_buoyant_cht``) with ``HEAT_FLOW`` (``_buoyant_cht.py``: a
``system/fluid/postProcess.yaml``) laid over it: the fluid integrates ``wallHeatFlux``
over its coupled ``interface`` at every step. ``run_cht`` (a process of its own,
``_helpers.run``) reads, after the run, the heat flux the fluid's ``coupledTemperature``
patch sends, face by face, and the face areas; their product summed is the coupling's heat
flow at the last step, the state the last CSV row was written from. Both evaluate one
definition on the same fields, so they agree to round-off: ``HEAT_TOL`` = 1e-12 of the
heat flow.
"""

from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run

from neofoam.tooling.casebuild import CaseDir
from solver.incompressibleFluidNeoN._buoyant_cht import HEAT_FLOW, meshed, run_cht

#: A fraction of the heat flow the coupling sends (see the module docstring).
HEAT_TOL = 1e-12


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """The meshed case with the table."""
    return meshed(tmp_path_factory.mktemp("buoyantChtHeatFlow") / "case", HEAT_FLOW)


@pytest.fixture(scope="module")
def cht(case: CaseDir) -> dict[str, Any]:
    """What the run computed."""
    return run(case, run_cht, timeout=900)


def test_wall_heat_flow_is_the_coupling_s_heat_flow(case: CaseDir, cht: dict[str, Any]) -> None:
    interface = cht["fluid"]["patches"]["interface"]
    sent = np.array(np.dot(interface["q"], interface["areas"]))
    table = case.path / "postProcessing" / "fluid" / "heat_interface.csv"
    last = np.loadtxt(table, delimiter=",", skiprows=1, ndmin=2)[-1]

    assert sent > 0
    assert_close(np.array(last[1]), sent, HEAT_TOL, "buoyantCht interface")
