# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun couples the slabs of ``COUPLED_SLABS`` as each variant of its coupling says.

Each variant patches the case's coupling loop (or a field). Every scheme and
acceleration reaches the steady profile of ``test_coupled_slabs`` within 1e-8 K
(limit 1e-12) but the slowest, parallel with constant relaxation 0.7: its error
contracts by ~0.81 per iteration, so it stops at a relative change of 1e-10 (at ~400 K,
4e-8 K) within its 100 iterations and leaves at most 0.81 / 0.19 times that, ~1.7e-7 K
(measured 7.3e-8 K); 2e-7 K bounds it. Both bounds compare in units of the expected
peak (~400 K): ``SLAB_TOL`` (1e-8 K) and ``SLOW_TOL`` (2e-7 K).
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close

from neofoam.solver.multiRun import run
from neofoam.tooling.casebuild import Pipeline, empty, patch
from solver.multiRun.cases import COUPLED_SLABS, COUPLED_SLABS_PROFILE, loop

SLAB_TOL = 2.5e-11
SLOW_TOL = 5e-10
# a loop around each region's solve_T
WRAPS = {"left": {"operations": ["solve_T"]}, "right": {"operations": ["solve_T"]}}


def _constant(relaxation: float) -> list[dict[str, object]]:
    """The loop's exchange ``interface`` with constant relaxation."""
    return [{"name": "interface", "acceleration": {"type": "constant", "relaxation": relaxation}}]


def _convergence(limit: float, *data: str) -> list[dict[str, object]]:
    """A relative convergence measure of ``limit`` on each of ``data``."""
    return [{"type": "relative", "data": name, "limit": limit} for name in data]


def _case(variant: Pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir((COUPLED_SLABS | variant).build_at(tmp_path / "case").path)


@pytest.mark.parametrize(
    ("variant", "tol"),
    [
        pytest.param(
            loop("coupled_slabs", scheme="serial", wraps=WRAPS), SLAB_TOL, id="serial-aitken"
        ),
        pytest.param(
            loop("coupled_slabs", scheme="serial", exchanges=_constant(1.0), wraps=WRAPS),
            SLAB_TOL,
            id="serial-constant",
        ),
        pytest.param(loop("coupled_slabs", wraps=WRAPS), SLAB_TOL, id="parallel-aitken"),
        pytest.param(
            loop(
                "coupled_slabs",
                exchanges=_constant(0.7),
                convergence=_convergence(1e-10, "T_sink", "h"),
                wraps=WRAPS,
            ),
            SLOW_TOL,
            id="parallel-constant",
        ),
    ],
)
def test_coupled_slabs_reaches_the_steady_profile(
    variant: Pipeline,
    tol: float,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _case(variant, tmp_path, monkeypatch)

    regions = run()

    for region, expected in COUPLED_SLABS_PROFILE.items():
        assert_close(
            regions[region].fields["T"],
            np.array(expected),
            tol,
            f"coupled_slabs {request.node.callspec.id}, region {region}",
        )


def test_coupled_slabs_convergence_on_data_no_port_sends_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant = loop(
        "coupled_slabs",
        exchanges=["interface"],
        convergence=_convergence(1e-12, "T_sink", "h", "U"),
    )
    _case(variant, tmp_path, monkeypatch)

    with pytest.raises(
        ValueError, match=r"convergence RelativeConvergence on U, which no port of the loop sends"
    ):
        run()


def test_coupled_slabs_of_a_region_without_a_coupled_patch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # right's patch left is fixed, so right has no coupled port
    _case(empty() | patch("0/right/T.yaml", left=300.0), tmp_path, monkeypatch)

    with pytest.raises(
        ValueError, match="exchange 'interface' connects right.left, which has no coupled instance"
    ):
        run()
