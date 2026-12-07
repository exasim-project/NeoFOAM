# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The process ``_helpers.run`` starts: call a pickled function, pickle its result."""

from __future__ import annotations

import importlib.util
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


def require_copies(result: Any) -> None:
    """Raise if a field of the dataclass *result* is a view of OpenFOAM memory.

    That memory is freed with the OpenFOAM field, so the array would hold garbage.
    ``np.array`` does not copy a pybFoam field, not even with ``copy=True``.
    """
    for name, value in getattr(result, "__dict__", {}).items():
        while isinstance(value, np.ndarray) and value.base is not None:
            value = value.base
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} is a view, return a copy: np.asarray(...).copy()")


def finalize_mpi() -> None:
    """Finalize MPI if this process initialized it: mpirun fails a rank that exits without."""
    if importlib.util.find_spec("mpi4py") is None:
        return
    from mpi4py import MPI  # noqa: PLC0415 - the optional extra neofoam[mpi]

    if MPI.Is_initialized() and not MPI.Is_finalized():
        MPI.Finalize()


if __name__ == "__main__":
    call, result = map(Path, sys.argv[1:3])
    if sys.argv[3:] == ["--mpi"]:
        rank = os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("PMI_RANK"))
        if rank is None:
            raise RuntimeError("The MPI launcher did not provide a rank")
        result = result.with_suffix(f".{int(rank)}")
    function, kwargs = pickle.loads(call.read_bytes())
    returned = function(**kwargs)
    require_copies(returned)
    result.write_bytes(pickle.dumps(returned))
    # The interpreter's shutdown collects OpenFOAM and Kokkos objects in an order that
    # now and then segfaults; the result is saved, so leave without it.
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.argv[3:] == ["--mpi"]:
        finalize_mpi()
    os._exit(0)
