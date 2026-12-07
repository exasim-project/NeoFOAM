# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Two slabs coupled at x = 1 reach the steady profile of conduction in series.

``COUPLED_SLABS``: slab ``left`` (x in [0, 1], conductivity 1, 400 K at
x = 0) and slab ``right`` (x in [1, 2], conductivity 3, 300 K at x = 2), their
patches at x = 1 ``coupledConduction``, coupled parallel around the whole time
step. The time step (1e6) is long against the diffusion time (1), so each step
is a steady solve: linear in each slab, 325 K at the interface, which finite
volumes reproduce exactly at the cell centres. The coupling stops at a relative
change of 1e-12, so 1e-8 K bounds what is left: ``SLAB_TOL``, 1e-8 K of ~400 K, in
units of the expected peak.

What multiRun writes besides the fields: the run takes two time steps; the coupling
loop ``right.coupling`` takes 16 iterations in the first and 11 in the second (its
final iteration included; Aitken restarts each time step). Each region logs to
``log.<region>`` in the case, every coupling iteration is a row of
``postProcessing/multiRun/coupling.csv`` and the summary goes into
``postProcessing/multiRun/summary.json``. The slab solver runs no linear solver, so
the summary counts no solves.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from framework.coupling.regions import tree

from neofoam.framework.context import Context
from neofoam.framework.execution_observer import ExecutionObserver, observe
from neofoam.framework.operations import Operations
from neofoam.solver.multiRun import run
from solver.multiRun.cases import COUPLED_SLABS, COUPLED_SLABS_PROFILE

SLAB_TOL = 2.5e-11
OUTPUT = Path("postProcessing") / "multiRun"


class _Graphs(ExecutionObserver):
    """The graph each region resolved, by region."""

    def __init__(self) -> None:
        self.trees: dict[object, list[object]] = {}

    def operations(self, operations: Operations, ctx: Context) -> None:
        self.trees[ctx.region] = tree(operations.ops)


Observed = tuple[Path, dict[str, Context], _Graphs]


@pytest.fixture(scope="module")
def observed(tmp_path_factory: pytest.TempPathFactory) -> Observed:
    """``coupled_slabs`` after its one multiRun: the case, its regions and their graphs."""
    graphs = _Graphs()
    with pytest.MonkeyPatch.context() as monkeypatch, observe(graphs):
        path = COUPLED_SLABS.build_at(tmp_path_factory.mktemp("slabs") / "case").path
        monkeypatch.chdir(path)
        return path, run(), graphs


@pytest.fixture(scope="module")
def case(observed: Observed) -> Path:
    return observed[0]


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_slabs_reach_the_steady_profile(observed: Observed, region: str) -> None:
    _case, regions, _graphs = observed

    assert_close(
        regions[region].fields["T"],
        np.array(COUPLED_SLABS_PROFILE[region]),
        SLAB_TOL,
        f"coupled_slabs region {region}",
    )


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_slabs_wrap_the_whole_time_step_in_the_coupling_op(
    observed: Observed, region: str
) -> None:
    _case, _regions, graphs = observed

    assert graphs.trees[region] == [
        (
            "time_loop",
            [
                (
                    f"{region}.coupling",
                    [
                        "set_time_step",
                        f"{region}.time_step",
                        "increment_time",
                        "store_old_time",
                        "solve_T",
                    ],
                )
            ],
        )
    ]


@pytest.mark.parametrize("region", ["left", "right"])
def test_multirun_logs_each_region_to_its_own_file(case: Path, region: str) -> None:
    log = (case / f"log.{region}").read_text()

    assert "Time = 1e+06" in log


def test_multirun_writes_a_coupling_row_per_iteration(case: Path) -> None:
    with open(case / OUTPUT / "coupling.csv", newline="") as file:
        rows = list(csv.DictReader(file))

    assert list(rows[0]) == ["coupling", "time", "iteration", "T_sink", "h", "converged"]
    assert [row["iteration"] for row in rows] == [str(n) for n in [*range(1, 17), *range(1, 12)]]


@pytest.mark.parametrize("region", ["left", "right"])
def test_multirun_summary_counts_a_region_s_coupling_iterations(case: Path, region: str) -> None:
    summary = json.loads((case / OUTPUT / "summary.json").read_text())

    entry = summary["regions"][region]
    assert entry["solver"] == "slab"
    assert entry["solves"] == 0
    assert entry["coupling_iterations"] == {"steps": 2, "min": 11, "mean": 13.5, "max": 16}
