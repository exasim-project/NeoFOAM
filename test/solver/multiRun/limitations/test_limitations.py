# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What the coupling design does with each case: ``PAIR``, ``CHAIN``, ``TWO_INTERFACES``.

Each case is a multiRun case of the ``probe`` solver, coupled parallel; the variants
``NO_COORDINATES``, ``RENAMED_FIELDS`` and the convergence typo patch ``PAIR``. A test
marked ``xfail(strict=True)`` asserts the behaviour we want and fails today with
the error it names; the test next to it pins what happens today. The limit 1e-6
is relative: the fixed points hold to 1e-5 of each value; each case's smallest value is at
least half its peak, so ``FIXED_POINT`` (5e-6 of the peak) is no looser.
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from framework.coupling.regions import couple

from neofoam.framework.context import Context
from neofoam.solver.multiRun import run
from neofoam.tooling.casebuild import Pipeline, empty, patch
from solver.multiRun.cases import CHAIN, PAIR, TWO_INTERFACES, loop

FIXED_POINT = 5e-6

Regions = dict[str, Context]


def _loop(*data: str) -> Pipeline:
    """``pair``'s coupling loop converging on each of ``data``."""
    convergence = [{"type": "relative", "data": name, "limit": 1.0e-6} for name in data]
    return loop("pair", convergence=convergence)


# the patches give no points: nearest-neighbor (the default) cannot map them; identity could
NO_COORDINATES = (
    empty()
    | patch("constant/a/probe.yaml", coordinates=False)
    | patch("constant/b/probe.yaml", coordinates=False)
)
IDENTITY = empty() | patch(
    "system/coupling.yaml", exchanges=[{"ports": {"a": "to_b", "b": "to_a"}, "mapping": "identity"}]
)
# x = 1 + y_b, y = 0.5 * x_a
RENAMED_FIELDS = (
    empty()
    | patch("constant/a/probe.yaml", gains={"to_b.y": 1.0})
    | patch("constant/b/probe.yaml", field="y")
    | _loop("x", "y")
)


def _case(case: Pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(case.build_at(tmp_path / "case").path)


def _assert_final(regions: Regions, expected: dict[str, float], case: str) -> None:
    final = {region: ctx.models["history"][-1][1] for region, ctx in regions.items()}
    assert list(final) == list(expected), case
    assert_close(
        np.array(list(final.values())), np.array(list(expected.values())), FIXED_POINT, case
    )


def _solves(regions: Regions) -> dict[str, int]:
    return {region: len(ctx.models["history"]) for region, ctx in regions.items()}


def test_pair_reaches_the_fixed_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _case(PAIR, tmp_path, monkeypatch)

    regions = run()

    _assert_final(regions, {"a": 2.0, "b": 1.0}, "pair")
    # each port receives what the other sent the iteration before: 39 iterations, then the final one
    assert _solves(regions) == {"a": 40, "b": 40}


def test_chain_reaches_the_fixed_point_in_one_coupling_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both exchanges share b: one loop over a, b and c, led by c."""
    _case(CHAIN, tmp_path, monkeypatch)

    regions = run()

    _assert_final(regions, {"a": 3.0, "b": 2.0, "c": 2.0}, "chain")
    assert _solves(regions) == {"a": 58, "b": 58, "c": 58}
    assert [
        (op.label, [(p.name, op.exchange_of(p).name) for p in op.ports], op.is_leader)
        for op in (couple(ctx) for ctx in regions.values())
    ] == [
        ("a.coupling", [("to_b", "a-b")], False),
        ("b.coupling", [("to_a", "a-b"), ("to_c", "b-c")], False),
        ("c.coupling", [("to_b", "b-c")], True),
    ]


def test_two_interfaces_reach_the_fixed_point_in_one_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(TWO_INTERFACES, tmp_path, monkeypatch)

    regions = run()

    _assert_final(regions, {"a": 2.0, "b": 1.0}, "two_interfaces")
    assert _solves(regions) == {"a": 40, "b": 40}
    a = couple(regions["a"])
    assert [a.exchange_of(port).name for port in a.ports] == ["a-b", "a-b-2"]


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="the case maps nearest-neighbor (the default), which needs coordinates",
)
def test_no_coordinates_reaches_the_fixed_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(PAIR | NO_COORDINATES, tmp_path, monkeypatch)

    regions = run()

    _assert_final(regions, {"a": 2.0, "b": 1.0}, "no_coordinates")


def test_no_coordinates_fails_when_the_exchange_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(PAIR | NO_COORDINATES, tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="'nearest-neighbor' needs the points of both ports"):
        run()


def test_no_coordinates_with_the_identity_mapping_reaches_the_fixed_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(PAIR | NO_COORDINATES | IDENTITY, tmp_path, monkeypatch)

    regions = run()

    _assert_final(regions, {"a": 2.0, "b": 1.0}, "no_coordinates identity")


def test_renamed_fields_reach_the_fixed_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One model per direction: a sends X and receives Y, b the other way round."""
    _case(PAIR | RENAMED_FIELDS, tmp_path, monkeypatch)

    regions = run()

    _assert_final(regions, {"a": 2.0, "b": 1.0}, "renamed_fields")
    ports = [port for ctx in regions.values() for port in couple(ctx).ports]
    assert [
        ([s.model.__name__ for s in p.sends], [s.model.__name__ for s in p.receives]) for p in ports
    ] == [(["X"], ["Y"]), (["Y"], ["X"])]


def test_convergence_on_unknown_data_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``data: T`` matches no port (both solve x): the leader region raises building its Leader."""
    _case(PAIR | _loop("T"), tmp_path, monkeypatch)

    with pytest.raises(
        ValueError, match=r"convergence RelativeConvergence on T, which no port of the loop sends"
    ):
        run()
