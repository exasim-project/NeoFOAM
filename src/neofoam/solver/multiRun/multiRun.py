# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun: one solver per region in one case, on threads or, under ``mpirun``, on processes."""

import dataclasses
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, TextIO

from neofoam.framework import execution_observer
from neofoam.framework.context import Context
from neofoam.framework.coupling import (
    CommChannel,
    CouplingConfig,
    InProcessCommChannel,
    MpiCommChannel,
    ParticipantExchanges,
    RegionComm,
    comm_channel_timeout,
    run_participants,
)
from neofoam.framework.solver import Solver, SolverSpec
from neofoam.framework.solver.registry import resolve_solver
from neofoam.framework.solver.runtime import SolverRuntime
from neofoam.lifecycle import keep_alive
from neofoam.mpi import register_comm
from neofoam.solver.neon_runtime import ensure_neon_initialized
from neofoam.solver.regions import ControlDictConfig, use_region_comm
from neofoam.solver.vtkhdf_output import warn_unindexed_regions

from ._launch import (
    RegionLayout,
    abort,
    abort_all,
    check_decomposed,
    check_layout,
    check_on_threads,
    check_size,
    check_world,
    failure,
    import_mpi,
    join_foam_world,
    launched_size,
)
from ._output import log_path, mpi_output, region_output, threaded_output
from ._preprocess import mesh_unmeshed
from ._report import CouplingLog, CouplingRow, write_coupling_csv
from ._summary import (
    Ranges,
    RegionReport,
    field_ranges,
    linear_solves,
    merged_ranges,
    summary,
    summary_table,
    write_summary,
)

multiRun = Solver("multiRun")

multiRun.config(ControlDictConfig)


def couplings(
    regions: list[str], comm_channel: Optional[CommChannel]
) -> dict[str, ParticipantExchanges]:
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
    case first (:func:`~neofoam.solver.multiRun._preprocess.mesh_unmeshed`), on threads
    only: under ``mpirun`` the case must be meshed and decomposed already.
    Regions share nothing but a :class:`~neofoam.framework.coupling.CommChannel`,
    over which the coupled patches listed in ``system/coupling.yaml`` exchange
    their data. Each region runs on a thread (:func:`run_threads`), under
    ``mpirun`` on processes of its own (:func:`run_mpi`).

    Example::

        cd <case>
        python -m neofoam.solver.multiRun
        mpirun -np 3 python -m neofoam.solver.multiRun
    """
    config = ControlDictConfig.load(case_dir=Path("."))
    if launched_size() > 1:
        return run_mpi(config)
    check_on_threads(RegionLayout(config.processes()))
    return run_threads(config)


def run_threads(config: ControlDictConfig) -> dict[str, Context]:
    """Run each region on a thread of its own, coupled in-process: :func:`run` without MPI.

    Each region writes its output into ``log.<region>`` in the case; the process's
    stdout keeps multiRun's own: its start, a line per coupling iteration and the
    summary.
    """
    started = time.perf_counter()
    regions = list(config.participants)
    check_layout(regions)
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
        print(_start_line(solvers, "threads"), file=stream, flush=True)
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


def _start_line(solvers: dict[str, str], on: str) -> str:
    """multiRun's first line: the regions with their solvers, where they run and log."""
    listed = ", ".join(f"{region} ({name})" for region, name in solvers.items())
    return f"multiRun: {len(solvers)} regions on {on}: {listed}; each logs to log.<region>"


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


def run_mpi(config: ControlDictConfig) -> dict[str, Context]:
    """Run this process's region of the case, under MPI; return its final Context.

    :func:`run` takes it under ``mpirun``. Every process checks the case first;
    rank 0 reports what does not fit and the run aborts. An error on any process
    later, from its log to the summary, aborts every process (``MPI_Abort``), so
    none waits for it. MPI is finalized at exit.
    """
    mpi = import_mpi()
    world = mpi.COMM_WORLD
    layout = RegionLayout(config.processes())
    spec, planned, timeout = _plan(config, layout, world)
    region = layout.region_of(world.rank)
    # a communicator of its own: no other message meets the coupling's
    coupling_comm = world.Dup()
    comm = world.Split(layout.first(region), key=world.rank)
    register_comm("multiRun coupling", coupling_comm)
    register_comm(f"multiRun region {region}", comm)
    started = time.perf_counter()
    if world.rank == 0:
        print(_start_line(config.solvers(), f"MPI processes ({layout})"), flush=True)
    try:
        # the region's root writes its log, as OpenFOAM's master writes a parallel run's
        with mpi_output(log_path(region), comm.rank == 0) as (stdout, _stderr):
            log = CouplingLog(stdout, execution_observer.current())
            with execution_observer.observe(log):
                coupling = mpi_coupling(planned, layout, coupling_comm, comm, timeout)
                join_foam_world(layout, region)
                use_region_comm(comm)  # the region's VTKHDF files are written over its ranks
                runtime = spec.instantiate(
                    argv=layout.argv(region), region=region, coupling=coupling, mesh_region=region
                )
                ctx = _run_region(runtime, region, comm)
                if coupling is not None and coupling.comm_channel is not None:
                    coupling.comm_channel.close(region)
            ranges = comm.gather(field_ranges(ctx.fields), root=0)
            wall_time = time.perf_counter() - started
        world.Barrier()
        region_report = None
        if comm.rank == 0:
            region_report = _report(
                config.solvers()[region], wall_time, merged_ranges(ranges), log_path(region)
            )
        _finish_mpi(world, (region, region_report), log.rows, started)
    except BaseException as error:
        abort(world, f"region {region} (rank {comm.rank} of {comm.size}) failed:\n{failure(error)}")
    return {region: ctx}


def _plan(
    config: ControlDictConfig, layout: RegionLayout, world: Any
) -> tuple[SolverSpec, Optional[ParticipantExchanges], Optional[float]]:
    """This process's solver, planned coupling and timeout; aborts every process on a misfit."""
    # every process checks, rank 0 reports the first problem: none starts a run that cannot fit
    problem = None
    try:
        check_size(layout, world.size)
        check_layout(list(layout.processes))
        check_decomposed(layout)
        specs = {region: resolve_solver(name) for region, name in config.solvers().items()}
        region = layout.region_of(world.rank)
        planned = couplings(list(config.participants), None).get(region)
        plan = specs[region], planned, comm_channel_timeout()
    except Exception as error:
        problem = failure(error)
    problems = [found for found in world.allgather(problem) if found is not None]
    if problems:
        abort_all(world, problems[0])
    return plan


def _run_region(runtime: SolverRuntime, region: str, comm: Any) -> Context:
    """Run ``runtime``, this process's part of ``region`` (over ``comm``), to its end."""
    ctx = runtime.initialize()
    keep_alive(ctx)
    check_world(region, comm, uses_neon="neon_runtime" in ctx.models)
    runtime.resolve_operations(ctx).run(ctx)
    runtime.finalize(ctx)
    return ctx


def _finish_mpi(
    world: Any,
    report: tuple[str, Optional[RegionReport]],
    rows: list[CouplingRow],
    started: float,
) -> None:
    """Gather the regions' reports (of their roots) and coupling rows on rank 0; it writes them."""
    gathered = world.gather((report, rows), root=0)
    if world.rank != 0:
        return
    reports = {region: found for (region, found), _rows in gathered if found is not None}
    every_row = [row for _report, rows_of_rank in gathered for row in rows_of_rank]
    write_coupling_csv(every_row)
    warn_unindexed_regions(list(reports), Path("."))
    _finish(reports, every_row, time.perf_counter() - started, sys.stdout)


def mpi_coupling(
    planned: Optional[ParticipantExchanges],
    layout: RegionLayout,
    coupling_comm: Any,
    comm: Any,
    timeout: Optional[float],
) -> Optional[ParticipantExchanges]:
    """The coupling of a region on MPI processes, from ``planned``; ``None`` if not coupled.

    Only the region's root gets a comm channel, over ``coupling_comm``.
    """
    if planned is None:
        return None
    comm_channel = None
    if comm.rank == 0:
        roots = {other: layout.first(other) for other in planned.group}
        comm_channel = MpiCommChannel(coupling_comm, roots, planned.region, timeout=timeout)
    region_comm = RegionComm(comm) if comm.size > 1 else None
    return dataclasses.replace(planned, comm_channel=comm_channel, comm=region_comm)
