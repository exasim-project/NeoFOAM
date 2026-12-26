# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``neofoam.mpi`` finalizes MPI once, last, at exit; an OpenFOAM argList does not before.

MPI is initialized and finalized once per process: each case runs in a process of its own
(``_helpers.run``, without mpirun); one that needs the exit runs the exit handlers there
before it returns what ran.
"""

import atexit
import threading
from pathlib import Path

import pytest
from _helpers import run

from neofoam import lifecycle
from neofoam.foam.initialization import arg_list
from neofoam.lifecycle import register
from neofoam.mpi import initialize, register_comm
from neofoam.tooling.casebuild import CaseDir, empty

pytest.importorskip("mpi4py", reason="needs mpi4py (the extra neofoam[mpi])")


def mpi_with_a_comm() -> list[str]:
    """What runs at exit after MPI, a communicator, a teardown and an argList, finalize counted."""
    from mpi4py import MPI  # noqa: PLC0415 - imported here: the test process starts no MPI

    ran: list[str] = []
    finalize = MPI.Finalize

    def counted() -> None:
        ran.append("finalize")
        finalize()

    MPI.Finalize = counted
    initialize()
    comm = MPI.COMM_WORLD.Dup()
    register_comm("comm", comm)
    register("user", teardown=lambda: ran.append(f"teardown user freed={comm == MPI.COMM_NULL}"))
    arguments = arg_list(["worker"])
    del arguments
    # registered after neofoam.lifecycle's exit handler, so it runs before it
    atexit.register(lambda: ran.append(f"exit finalized={MPI.Is_finalized()}"))
    atexit._run_exitfuncs()
    return ran


def arg_list_before_a_free() -> bool:
    """Whether MPI is finalized once an argList is dropped while a communicator is alive."""
    from mpi4py import MPI  # noqa: PLC0415 - imported here: the test process starts no MPI

    comm = MPI.COMM_WORLD.Dup()
    arguments = arg_list(["worker"])
    del arguments
    finalized = bool(MPI.Is_finalized())
    comm.Free()
    return finalized


def start_on_threads() -> tuple[list[int], list[str]]:
    """The world sizes 8 threads see starting MPI at once, and the lifecycle entries after."""
    count = 8
    together = threading.Barrier(count)
    sizes: list[int] = []

    def start() -> None:
        together.wait()
        sizes.append(initialize().COMM_WORLD.size)

    threads = [threading.Thread(target=start) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sizes, [name for name, _teardown in lifecycle._TEARDOWNS]


@pytest.fixture
def case(tmp_path: Path) -> CaseDir:
    """An empty case to run in."""
    return empty().build_at(tmp_path / "case")


def test_mpi_is_finalized_once_after_the_other_teardowns(case: CaseDir) -> None:
    assert run(case, mpi_with_a_comm) == [
        "exit finalized=False",
        "teardown user freed=False",
        "finalize",
    ]


def test_an_arg_list_leaves_mpi_to_a_communicator_freed_after_it(case: CaseDir) -> None:
    assert run(case, arg_list_before_a_free) is False


def test_threads_starting_mpi_together_register_it_once(case: CaseDir) -> None:
    assert run(case, start_on_threads) == ([1] * 8, ["MPI"])
