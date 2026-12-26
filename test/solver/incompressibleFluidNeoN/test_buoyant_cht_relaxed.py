# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Relaxing the fluid's energy equation does not change the converged coupled solution.

``RELAXED_T`` (``_buoyant_cht.py``) lays over ``BUOYANT_CHT`` (see ``test_buoyant_cht``)
an equation relaxation of 0.7 on ``T`` (and ``TFinal``: every pass of its one outer
corrector is final). Each coupling pass solves the energy equation again, relaxed
against the ``T`` of the pass before; once the loop has converged, the relaxation no
longer changes ``T``, so both runs end at the same solution, the relaxed one after more
iterations. Had a pass started from the step's first ``T`` (restored with the iteration
state), each would relax against that same start, and the loop would converge to a ``T``
30 % short of the step's change (measured: 1.9 K of the air's 7.3 K rise).

Both loops stop at a relative change of 1e-10 (about 1.4e-7 K), so 1e-6 K as in
``test_buoyant_cht`` (measured 8.8e-10 K): ``T_TOL`` = 3e-9 of the peak, just above 300 K.
Each run is a process of its own (``_helpers.run``).
"""

from pathlib import Path
from typing import Any

import pytest
from _compare import assert_close
from _helpers import run

from solver.incompressibleFluidNeoN._buoyant_cht import RELAXED_T, meshed, run_cht

#: A fraction of the peak of the unrelaxed T (see the module docstring).
T_TOL = 3e-9


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """What the case computed as it is and with the energy equation relaxed."""
    root: Path = tmp_path_factory.mktemp("buoyantChtRelaxed")
    return {
        "plain": run(meshed(root / "plain"), run_cht, timeout=900),
        "relaxed": run(meshed(root / "relaxed", RELAXED_T), run_cht, timeout=900),
    }


def test_buoyant_cht_relaxed_air_temperature_is_the_unrelaxed(
    runs: dict[str, dict[str, Any]],
) -> None:
    assert_close(
        runs["relaxed"]["fluid"]["cells"]["T"],
        runs["plain"]["fluid"]["cells"]["T"],
        T_TOL,
        "buoyantCht: the air's T, relaxed against unrelaxed",
    )


def test_buoyant_cht_relaxed_wall_temperature_is_the_unrelaxed(
    runs: dict[str, dict[str, Any]],
) -> None:
    assert_close(
        runs["relaxed"]["fluid"]["patches"]["interface"]["wall_T"],
        runs["plain"]["fluid"]["patches"]["interface"]["wall_T"],
        T_TOL,
        "buoyantCht: the interface T, relaxed against unrelaxed",
    )
