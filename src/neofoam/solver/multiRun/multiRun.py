# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun: one solver per region in one case, each on its own thread."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from neofoam.framework import execution_observer
from neofoam.framework.context import Context
from neofoam.framework.coupling import (
    CommChannel,
    CouplingConfig,
    InProcessCommChannel,
    ParticipantExchanges,
    comm_channel_timeout,
    run_participants,
)
from neofoam.framework.solver import Solver
from neofoam.framework.solver.registry import resolve_solver
from neofoam.framework.solver.runtime import SolverRuntime
from neofoam.solver.neon_runtime import ensure_neon_initialized
from neofoam.solver.regions import ControlDictConfig
from neofoam.solver.vtkhdf_output import warn_unindexed_regions

from ._output import log_path, region_output, threaded_output
from ._preprocess import mesh_unmeshed
from ._report import CouplingLog, CouplingRow, write_coupling_csv
from ._summary import (
    Ranges,
    RegionReport,
    field_ranges,
    linear_solves,
    summary,
    summary_table,
    write_summary,
)

multiRun = Solver("multiRun")

multiRun.config(ControlDictConfig)


def couplings(regions: list[str], comm_channel: CommChannel) -> dict[str, ParticipantExchanges]:
    """Each region's coupling from ``system/coupling.yaml``; none without it."""
    if not CouplingConfig.get_default_path().exists():
        return {}
    return CouplingConfig.load().participant_exchanges(regions, comm_channel)


def run() -> dict[str, Context]:
    """Run the multi-region case in the working directory; return each region's final Context.

    The entry point of ``python -m neofoam.solver.multiRun``; a single-region case
    runs its own solver instead. ``system/controlDict.yaml`` lists the region
    solvers; each region is an ordinary solver instantiated with ``region=`` on the
    case's mesh region of that name (``constant/<region>``, ``system/<region>``,
    ``0/<region>``), as OpenFOAM's multi-region solvers run it.
    While a region has no mesh yet, the case's ``system/preprocess.yaml`` meshes the
    case first (:func:`~neofoam.solver.multiRun._preprocess.mesh_unmeshed`).
    Regions share nothing but a :class:`~neofoam.framework.coupling.CommChannel`,
    over which the coupled patches listed in ``system/coupling.yaml`` exchange
    their data. Each region runs on a thread of its own and writes its output into
    ``log.<region>`` in the case; the process's stdout keeps multiRun's own: its
    start, a line per coupling iteration and the summary.

    Example::

        cd <case>
        python -m neofoam.solver.multiRun
    """
    started = time.perf_counter()
    config = ControlDictConfig.load(case_dir=Path("."))
    regions = list(config.participants)
    _check_layout(regions)
    mesh_unmeshed(regions)
    comm_channel = InProcessCommChannel(timeout=comm_channel_timeout(default=None))
    coupling = couplings(regions, comm_channel)
    solvers = config.solvers()
    # NeoN comes up on this thread, before any region's: Kokkos once per process
    ensure_neon_initialized(["multiRun"])
    runtimes = {
        region: resolve_solver(name).instantiate(
            region=region, coupling=coupling.get(region), mesh_region=region
        )
        for region, name in solvers.items()
    }
    ranges: dict[str, tuple[float, Ranges]] = {}
    tasks = {region: _region_task(region, runtime, ranges) for region, runtime in runtimes.items()}
    with threaded_output() as stream:
        print(_start_line(solvers), file=stream, flush=True)
        log = CouplingLog(stream, execution_observer.current())
        try:
            with execution_observer.observe(log):
                contexts = run_participants(tasks, comm_channel)
        finally:
            write_coupling_csv(log.rows)
        warn_unindexed_regions(regions, Path("."))
        reports = {
            region: _report(solvers[region], *ranges[region], log_path(region))
            for region in regions
        }
        _finish(reports, log.rows, time.perf_counter() - started, stream)
    return contexts


def _check_layout(regions: list[str]) -> None:
    """Raise ``ValueError`` if a region keeps its files in ``<region>/``, the old layout."""
    old = [
        region
        for region in regions
        if any((Path(region) / part).is_dir() for part in ("0", "constant", "system"))
    ]
    if old:
        raise ValueError(
            f"the regions {old} keep their files in <region>/{{0,constant,system}}; a multiRun "
            "case has OpenFOAM's multi-region layout: constant/<region>/polyMesh, "
            "0/<region>/, system/<region>/fvSchemes and fvSolution, and one system/controlDict "
            "for the case"
        )


def _start_line(solvers: dict[str, str]) -> str:
    """multiRun's first line: the regions with their solvers, where they log."""
    listed = ", ".join(f"{region} ({name})" for region, name in solvers.items())
    return f"multiRun: {len(solvers)} regions on threads: {listed}; each logs to log.<region>"


def _region_task(
    region: str, runtime: SolverRuntime, ranges: dict[str, tuple[float, Ranges]]
) -> Callable[[], Context]:
    """Run ``region`` with its output into its log; keep its wall time and field ranges."""

    def task() -> Context:
        with region_output(log_path(region)):
            started = time.perf_counter()
            ctx = runtime.run()
            ranges[region] = (time.perf_counter() - started, field_ranges(ctx.fields))
        return ctx

    return task


def _report(solver: str, wall_time: float, ranges: Ranges, log: Path) -> RegionReport:
    """A region's report, its linear solves counted in its log."""
    solves, iterations = linear_solves(log)
    return RegionReport(solver, wall_time, solves, iterations, ranges)


def _finish(
    reports: dict[str, RegionReport], rows: list[CouplingRow], wall_time: float, stream: TextIO
) -> None:
    """Write the summary into summary.json and as a table to ``stream``."""
    run_summary = summary(reports, rows, wall_time)
    write_summary(run_summary)
    print(summary_table(run_summary), file=stream, flush=True)
