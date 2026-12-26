# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Two probe regions coupled to the fixed point of ``a = 1 + b``, ``b = 0.5 a``: (2, 1).

Serial around each ``solve_x``: b receives a's value of the same iteration, so the
error halves every iteration and drops below the relative limit 1e-6 after
iteration 20; iteration 21 is the final one, the second time step starts
converged. The values are dyadic fractions, exact in floating point: ``EXACT`` is 1e-15 at
their peak 2. The limit 1e-6 is relative: the fixed point (2, 1) of the variants holds to
1e-5 at b's 1, ``FIXED_POINT`` of the peak 2.
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from framework.coupling.regions import Outcomes, couple, tree

from neofoam.framework.context import Context
from neofoam.framework.coupling import CouplingNotConvergedWarning, NearestNeighborMapping
from neofoam.framework.coupling.loop._leader import CouplingOutcome, Leader
from neofoam.framework.execution_observer import observe
from neofoam.framework.initialization import InitStep
from neofoam.framework.operations import Operation, Operations
from neofoam.solver.multiRun import run
from neofoam.tooling.casebuild import Pipeline, empty, patch
from solver.multiRun.cases import AFFINE_PAIR, loop

ITERATIONS = 21
#: The first time step, iteration by iteration (serial): a_k = 2 - 2**(1 - k), b_k = 1 - 2**-k.
EXPECTED = {
    "a": [2 - 2.0 ** (1 - k) for k in range(1, ITERATIONS + 1)],
    "b": [1 - 2.0**-k for k in range(1, ITERATIONS + 1)],
}
EXACT = 5e-16
FIXED_POINT = 5e-6
AITKEN = {"type": "aitken", "relaxation": 0.5}

Regions = dict[str, Context]


def _history(regions: Regions, region: str, time_index: int) -> list[float]:
    return [x for index, x in regions[region].models["history"] if index == time_index]


def _variant(variant: Pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir((AFFINE_PAIR | variant).build_at(tmp_path / "case").path)


class _Recorder(Outcomes):
    """What every region reported, by region; the coupling outcomes as :class:`Outcomes`."""

    def __init__(self) -> None:
        super().__init__()
        self.graphs: dict[str, list[object]] = {}
        self.init_regions: list[set[str]] = []
        self.ran: list[tuple[str, Context]] = []
        self.tests: dict[object, list[tuple[str, int, bool]]] = {"a": [], "b": []}
        self.couplings: list[tuple[str, CouplingOutcome]] = []

    def coupling_finished(self, coupling: Leader, outcome: CouplingOutcome) -> None:
        super().coupling_finished(coupling, outcome)
        self.couplings.append((coupling.label, outcome))

    def init_steps(self, steps: list[InitStep]) -> None:
        self.init_regions.append({step.region or "" for step in steps})

    def operations(self, operations: Operations, ctx: Context) -> None:
        self.graphs[ctx.region or ""] = tree(operations.ops)

    def before_operation(self, op: Operation, ctx: Context) -> None:
        self.ran.append((op.name or "", ctx))

    def after_loop_test(self, op: Operation, ctx: Context, iteration: int, result: bool) -> None:
        self.tests[ctx.region].append((op.name or "", iteration, result))


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> tuple[Regions, _Recorder]:
    recorder = _Recorder()
    with pytest.MonkeyPatch.context() as monkeypatch, observe(recorder):
        monkeypatch.chdir(AFFINE_PAIR.build_at(tmp_path_factory.mktemp("affine") / "case").path)
        return run(), recorder


@pytest.fixture(scope="module")
def regions(case: tuple[Regions, _Recorder]) -> Regions:
    return case[0]


def test_affine_pair_regions_read_their_own_config(regions: Regions) -> None:
    assert {region: ctx.models["probe"].gains for region, ctx in regions.items()} == {
        "a": {"interface.x": 1.0},
        "b": {"interface.x": 0.5},
    }


def test_affine_pair_regions_run_both_time_steps(regions: Regions) -> None:
    assert [(ctx.region, ctx.time.index) for ctx in regions.values()] == [("a", 2), ("b", 2)]


def test_affine_pair_coupling_op_of_the_last_region_leads(regions: Regions) -> None:
    a_op, b_op = couple(regions["a"]), couple(regions["b"])

    assert [(op.label, op.is_leader) for op in (a_op, b_op)] == [
        ("a.coupling", False),
        ("b.coupling", True),
    ]
    assert a_op.controller is None and b_op.controller is not None


def test_affine_pair_coupling_ops_hold_the_interface_port(regions: Regions) -> None:
    a_op, b_op = couple(regions["a"]), couple(regions["b"])

    (a_port,), (b_port,) = a_op.ports, b_op.ports
    assert [(port.end, port.names) for port in (a_port, b_port)] == [
        (("a", "interface"), {"x"}),
        (("b", "interface"), {"x"}),
    ]


def test_affine_pair_ports_partner_each_other(regions: Regions) -> None:
    a_op, b_op = couple(regions["a"]), couple(regions["b"])

    (a_port,), (b_port,) = a_op.ports, b_op.ports
    assert (a_op.partner(a_port), b_op.partner(b_port)) == ("b.interface", "a.interface")


def test_affine_pair_port_exchanges_through_the_default_mapping(regions: Regions) -> None:
    a_op = couple(regions["a"])

    exchange = a_op.exchange_of(a_op.ports[0])

    assert (exchange.name, type(exchange.mapping)) == ("a-b", NearestNeighborMapping)


@pytest.mark.parametrize("region", ["a", "b"])
def test_affine_pair_exchanges_the_partners_value_every_iteration(
    regions: Regions, region: str
) -> None:
    assert_close(
        np.array(_history(regions, region, 1)),
        np.array(EXPECTED[region]),
        EXACT,
        f"affine_pair {region}",
    )


def test_affine_pair_second_time_step_starts_converged(regions: Regions) -> None:
    assert [len(_history(regions, region, 2)) for region in ("a", "b")] == [2, 2]


def test_affine_pair_records_the_coupling_outcome_of_every_time_step(
    case: tuple[Regions, _Recorder],
) -> None:
    regions, recorded = case
    leader = couple(regions["b"]).controller
    assert leader is not None

    outcomes = recorded.of(leader.label)

    assert [(o.iterations, o.converged) for o in outcomes] == [(ITERATIONS, True), (2, True)]
    # a changed by 2**-20 of a_21 = 2 - 2**-20 in the final iteration: 2**-21 within 1e-6
    assert outcomes[0].residuals == {"x": pytest.approx(2.0**-21, rel=1e-6)}
    assert outcomes[1].residuals["x"] < 1e-6


@pytest.mark.parametrize(
    ("variant", "iterations"),
    [
        pytest.param(
            loop("affine_pair", exchanges=[{"name": "a-b", "acceleration": AITKEN}]),
            5,
            id="serial-aitken",
        ),
        pytest.param(loop("affine_pair", scheme="parallel"), 40, id="parallel-constant"),
    ],
)
def test_affine_pair_scheme_and_acceleration_change_only_the_iterations(
    variant: Pipeline,
    iterations: int,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _variant(variant, tmp_path, monkeypatch)

    regions = run()

    final = [regions[region].fields["x"][0] for region in ("a", "b")]
    assert_close(
        np.array(final),
        np.array([2.0, 1.0]),
        FIXED_POINT,
        f"affine_pair {request.node.callspec.id}",
    )
    assert len(_history(regions, "a", 1)) == iterations


def test_affine_pair_stops_at_max_iterations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _variant(loop("affine_pair", maxIterations=5), tmp_path, monkeypatch)

    with pytest.warns(CouplingNotConvergedWarning, match="did not converge in 5 iterations"):
        regions = run()

    assert _history(regions, "a", 1) == EXPECTED["a"][:5]


def test_affine_pair_a_serial_loop_around_the_time_step_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _variant(loop("affine_pair", "wraps"), tmp_path, monkeypatch)

    with pytest.raises(
        ValueError,
        match=r"coupling 'coupling' is serial but holds the time step of its regions; make it "
        r"parallel or place it around named operations \(wraps\.[ab]\.operations\)",
    ):
        run()


def test_affine_pair_regions_step_the_smallest_time_step_any_asks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # b steps the controlDict's 1.0
    _variant(empty() | patch("constant/a/probe.yaml", deltaT=0.5), tmp_path, monkeypatch)

    regions = run()

    assert [
        (time.value, time.index, time.delta_t)
        for time in (regions[region].time for region in ("a", "b"))
    ] == [(2.0, 4, 0.5), (2.0, 4, 0.5)]


def test_affine_pair_initializes_each_region_on_its_own(
    case: tuple[Regions, _Recorder],
) -> None:
    _regions, observed = case

    assert sorted(sorted(regions) for regions in observed.init_regions) == [["a"], ["b"]]


@pytest.mark.parametrize("region", ["a", "b"])
def test_affine_pair_region_graph_holds_its_solve_in_its_coupling_op(
    case: tuple[Regions, _Recorder], region: str
) -> None:
    _regions, observed = case

    assert observed.graphs[region] == [
        (
            "time_loop",
            [
                "set_time_step",
                f"{region}.time_step",
                "increment_time",
                (f"{region}.coupling", ["solve_x"]),
            ],
        )
    ]


def test_affine_pair_operations_run_on_their_region_s_context(
    case: tuple[Regions, _Recorder],
) -> None:
    regions, observed = case

    assert {(name, ctx.region) for name, ctx in observed.ran} == {
        (name, region)
        for region in ("a", "b")
        for name in (
            "solutionLoop.set_time_step",
            f"{region}.time_step",
            "solutionLoop.increment_time",
            "solve_x",
        )
    }
    assert all(ctx is regions[ctx.region or ""] for _name, ctx in observed.ran)


@pytest.mark.parametrize("region", ["a", "b"])
def test_affine_pair_coupling_op_runs_the_leader_s_iterations(
    case: tuple[Regions, _Recorder], region: str
) -> None:
    _regions, observed = case
    label = f"{region}.coupling"

    tests = [test for test in observed.tests[region] if test[0] == label]

    assert tests == [
        *[(label, k, True) for k in range(1, ITERATIONS + 1)],
        (label, ITERATIONS + 1, False),
        (label, 1, True),
        (label, 2, True),
        (label, 3, False),
    ]


def test_affine_pair_leader_reports_each_time_step_s_outcome(
    case: tuple[Regions, _Recorder],
) -> None:
    _regions, observed = case

    assert [(label, o.iterations, o.converged) for label, o in observed.couplings] == [
        ("b.coupling", ITERATIONS, True),
        ("b.coupling", 2, True),
    ]
