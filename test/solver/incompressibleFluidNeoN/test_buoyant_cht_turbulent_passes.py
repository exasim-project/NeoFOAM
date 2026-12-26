# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A k-epsilon fluid whose whole time step a coupling loop repeats starts every pass alike.

``TURBULENT_WHOLE_STEP`` (``_buoyant_cht.py``) lays over ``BUOYANT_CHT`` (see
``test_buoyant_cht``) a k-epsilon fluid with ``backward`` time stepping and one parallel
loop around each region's whole time step, three passes a step (its limit is never met).
``run_cht`` (in a process of its own, ``_helpers.run``) records the fluid at the first
``momentum`` of every pass: after the step's first-pass operations, before any solve.

Every pass must see what the first saw, exactly (restored by a copy, or never touched):

* the flow (``U``, ``p``, ``p_rgh``, ``phi``, ``rhok``) and the turbulence model's
  transported fields and viscosity (``k``, ``epsilon``, ``nut``): the iteration state;
  without the model's fields a pass would continue from the previous pass's ``k`` and
  ``epsilon``, a turbulence step more per pass;
* the old times and, with ``backward``, the old-old times of ``U``, ``phi``, ``T``, ``k``
  and ``epsilon``: rotated once per step, in the first pass. A rotation in every pass
  would copy the step's own old time into the old-old one.

``T`` itself is no iteration state: each pass solves it again from the last pass's
(``test_buoyant_cht_relaxed``).
"""

from typing import Any

import pytest
from _helpers import run

from solver.incompressibleFluidNeoN._buoyant_cht import TURBULENT_WHOLE_STEP, meshed, run_cht

STEPS, PASSES = 5, 3
STATE = ("U", "p", "p_rgh", "phi", "rhok", "k", "epsilon", "nut")
OLD_TIMES = tuple(
    f"{name}.{level}" for name in ("U", "phi", "T", "k", "epsilon") for level in ("old", "oldOld")
)


@pytest.fixture(scope="module")
def cht(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """What the turbulent whole-step case computed."""
    case = meshed(tmp_path_factory.mktemp("turbulentWholeStep") / "case", TURBULENT_WHOLE_STEP)
    return run(case, run_cht, timeout=900)


def test_turbulent_cht_repeats_every_step_s_pass(cht: dict[str, Any]) -> None:
    (iterations,) = cht["iterations"].values()

    assert iterations == [PASSES] * STEPS


@pytest.mark.parametrize("field", STATE + OLD_TIMES)
def test_turbulent_cht_repeated_passes_start_where_the_step_s_first_did(
    cht: dict[str, Any], field: str
) -> None:
    assert cht["fluid"]["pass_start_change"][field] == 0.0
