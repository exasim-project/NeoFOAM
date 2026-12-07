# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun under ``mpirun``: MPI_COMM_WORLD split into the regions of ``participants``."""

import os
import sys
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neofoam.mpi import initialize

# the environment variables in which MPI launchers pass the number of processes;
# srun's own last: an sbatch script has SLURM_NTASKS too, a job step only SLURM_STEP_NUM_TASKS
SIZE_VARIABLES = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "SLURM_STEP_NUM_TASKS",
)


class MpiSetupError(ValueError):
    """The case cannot run on the MPI processes it was started on."""


def launched_size() -> int:
    """The number of MPI processes the launcher started, from its environment; 1 without one."""
    for variable in SIZE_VARIABLES:
        value = os.environ.get(variable)
        if value:
            try:
                return int(value)
            except ValueError:
                continue
    return 1


def import_mpi() -> Any:
    """mpi4py's ``MPI`` (it initializes MPI); raises ``ImportError`` naming the extra without it."""
    try:
        return initialize()
    except ImportError as error:
        raise ImportError(
            f"the case was started on {launched_size()} MPI processes, but mpi4py is not "
            "installed; install the extra neofoam[mpi] (mpi4py built against OpenFOAM's MPI)"
        ) from error


@dataclass(frozen=True)
class RegionLayout:
    """The regions on the ranks of MPI_COMM_WORLD: blocks of ``processes``, in stepping order."""

    processes: Mapping[str, int]

    @property
    def total(self) -> int:
        """The number of processes of all regions."""
        return sum(self.processes.values())

    def first(self, region: str) -> int:
        """The first global rank of ``region``."""
        regions = list(self.processes)
        return sum(self.processes[other] for other in regions[: regions.index(region)])

    def ranks(self, region: str) -> range:
        """The global ranks of ``region``."""
        first = self.first(region)
        return range(first, first + self.processes[region])

    def region_of(self, rank: int) -> str:
        """The region global rank ``rank`` runs."""
        for region in self.processes:
            if rank in self.ranks(region):
                return region
        raise MpiSetupError(f"rank {rank} runs no region of {self}")

    def argv(self, region: str) -> list[str]:
        """The arguments of ``region``'s solver: ``-parallel -world <region>``, on any processes."""
        # also on one process (processor0): OpenFOAM's split under -world is collective
        # over every process
        return ["multiRun", "-parallel", "-world", region]

    def __str__(self) -> str:
        parts = []
        for region in self.processes:
            ranks = self.ranks(region)
            where = f"rank {ranks[0]}" if len(ranks) == 1 else f"ranks {ranks[0]}-{ranks[-1]}"
            parts.append(f"{region}: {where}")
        return ", ".join(parts)


def check_size(layout: RegionLayout, size: int) -> None:
    """Raise ``MpiSetupError`` unless ``size``, MPI_COMM_WORLD's, is the regions' processes."""
    if size != layout.total:
        counts = " + ".join(f"{count} ({region})" for region, count in layout.processes.items())
        raise MpiSetupError(
            f"the case was started on {size} MPI processes, but the regions of "
            f"system/controlDict.yaml run on {counts} = {layout.total}; start it with "
            f"mpirun -np {layout.total}, or change the regions' processes"
        )


def check_on_threads(layout: RegionLayout) -> None:
    """Raise ``MpiSetupError`` if a region runs on more than one process: none started them."""
    # an unknown launcher would start every process as a run of its own, all writing one case
    several = [region for region, count in layout.processes.items() if count > 1]
    if several:
        raise MpiSetupError(
            f"the regions {several} run on more than one MPI process, but no MPI launcher "
            f"started the case on several (none of {', '.join(SIZE_VARIABLES)} is above 1); "
            f"start it with mpirun -np {layout.total}, or give every region processes: 1"
        )


def check_layout(regions: list[str]) -> None:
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


def is_foam_case(region: str, case_dir: Path = Path(".")) -> bool:
    """Whether ``region`` is an OpenFOAM mesh region (``system/<region>/fvSchemes``)."""
    # an OpenFOAM region's mesh is decomposed under MPI; an external solver's region
    # (fenicsxSolid) is none
    return (case_dir / "system" / region / "fvSchemes").is_file()


def _decomposed(case_dir: Path, region: str, part: int) -> bool:
    """Whether ``processor<part>`` has the mesh of ``region``."""
    return (case_dir / f"processor{part}" / "constant" / region / "polyMesh").is_dir()


def _unmeshed_hint(case_dir: Path, region: str) -> str:
    """How to mesh ``region`` first, if it has no mesh to decompose yet."""
    if (case_dir / "constant" / region / "polyMesh").is_dir():
        return ""
    # mpirun runs no system/preprocess.yaml: the mesh is decomposed before the run
    return "it has no mesh yet either: mesh the case first (neofoam preprocess .), then "


def check_decomposed(layout: RegionLayout, case_dir: Path = Path(".")) -> None:
    """Raise ``MpiSetupError`` unless an OpenFOAM region on n processes has processor0..n-1 only."""
    problems = []
    for region, count in layout.processes.items():
        if not is_foam_case(region, case_dir):
            continue
        on = f"{count} process" if count == 1 else f"{count} processes"
        missing = [f"processor{n}" for n in range(count) if not _decomposed(case_dir, region, n)]
        if missing:
            problems.append(
                f"region {region} runs on {on}, but its mesh lacks "
                f"{', '.join(missing)} (processor<n>/constant/{region}/polyMesh); "
                f"{_unmeshed_hint(case_dir, region)}decompose it "
                f"into {count} (numberOfSubdomains {count} in system/{region}/decomposeParDict, "
                f"decomposePar -region {region})"
            )
        elif _decomposed(case_dir, region, count):
            problems.append(
                f"region {region} runs on {on}, but its mesh is decomposed into more "
                f"(processor{count}/constant/{region} exists); decompose it into {count}"
            )
    if problems:
        raise MpiSetupError("; ".join(problems))


def join_foam_world(layout: RegionLayout, region: str, case_dir: Path = Path(".")) -> None:
    """Join OpenFOAM's split of MPI_COMM_WORLD from a region that is no OpenFOAM case."""
    # OpenFOAM's -world split is collective over every process: while one region is an
    # OpenFOAM case, a process of a region that is none (an external solver, which builds
    # no argList) builds one of -parallel -world <region>, kept until exit (arg_list); else the
    # OpenFOAM regions wait for it in their argList
    if is_foam_case(region, case_dir):
        return
    if not any(is_foam_case(other, case_dir) for other in layout.processes):
        return
    from neofoam.foam.initialization import arg_list  # noqa: PLC0415 - imports pybFoam

    arg_list(layout.argv(region))


def check_world(region: str, comm: Any, uses_neon: bool = True) -> None:
    """Raise ``MpiSetupError`` unless OpenFOAM's and NeoN's world of ``region`` is ``comm``."""
    # NeoN is loaded in every process once any region solves with it
    pybfoam = sys.modules.get("pybFoam")
    if pybfoam is not None and pybfoam.Pstream.parRun():
        world = (int(pybfoam.Pstream.myProcNo()), int(pybfoam.Pstream.nProcs()))
        if world != (comm.rank, comm.size):
            raise MpiSetupError(
                f"region {region}: OpenFOAM's world is rank {world[0]} of {world[1]}, its MPI "
                f"split rank {comm.rank} of {comm.size}"
            )
    neon = sys.modules.get("neon._neon")
    if uses_neon and neon is not None:
        if not hasattr(neon, "default_communicator"):
            raise MpiSetupError(
                f"region {region}: NeoN was built without MPI communicator support "
                "(NF_WITH_MPI_SUPPORT); a NeoN region runs under mpirun only with it"
            )
        default = type(comm).f2py(neon.default_communicator())
        if (default.rank, default.size) != (comm.rank, comm.size):
            raise MpiSetupError(
                f"region {region}: NeoN's communicator is rank {default.rank} of "
                f"{default.size}, its MPI split rank {comm.rank} of {comm.size}"
            )


def abort(world: Any, message: str) -> None:
    """Print ``message`` with the rank to stderr, flush, abort every process."""
    sys.stdout.flush()
    print(f"[multiRun rank {world.rank}/{world.size}] {message}", file=sys.stderr, flush=True)
    world.Abort(1)


def abort_all(world: Any, message: str) -> None:
    """Abort a run every process has found unfit: rank 0 prints ``message`` first."""
    if world.rank == 0:
        print(f"multiRun: {message}", file=sys.stderr, flush=True)
    world.Barrier()
    world.Abort(1)


def failure(error: BaseException) -> str:
    """``error`` as reported: its message for an ``MpiSetupError``, else its traceback."""
    if isinstance(error, MpiSetupError):
        return str(error)
    return "".join(traceback.format_exception(error))
