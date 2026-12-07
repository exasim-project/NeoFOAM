# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What the solvers share to run as the coupled regions of a ``multiRun`` case."""

from typing import Any, Optional

import pybFoam as pyf
from pydantic import BaseModel, ConfigDict, Field, field_validator

from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.io import YAML, IOStrategy

__all__ = [
    "ControlDictConfig",
    "ParticipantConfig",
    "region_comm",
    "use_region_comm",
]


class ParticipantConfig(BaseModel):
    """The solver of one region and its ``executor``.

    An entry of :class:`ControlDictConfig`'s ``participants``; a plain solver name
    there is the entry without an executor of its own. ``executor`` places this
    region's fields instead of the case's ``executor``.

    Example::

        participants:
          fluid: myFluidSolver
          solid: {solver: mySolidSolver, executor: CPU}
    """

    model_config = ConfigDict(extra="forbid")

    solver: str
    executor: Optional[str] = None


@IOStrategy(YAML("system/controlDict.yaml"))
class ControlDictConfig(TimeControlConfig):
    """``system/controlDict.yaml``: the time control of every region, and its solvers.

    ``participants`` maps each region to its solver, in stepping order; a region
    is a mesh region of the case, as in OpenFOAM's multi-region cases: its files are
    ``constant/<region>/``, ``system/<region>/`` and ``0/<region>/``, and it writes
    ``<time>/<region>/``. An entry is the solver's name or
    ``{solver: <name>, executor: <name>}`` (the region's own executor).
    ``executor`` places every region's fields (``Serial``, ``CPU``, ``GPU``) that
    names none of its own; without either they run on the ``executor`` of the case's
    ``system/controlDict``.

    Example::

        endTime: 10.0
        deltaT: 1.0
        executor: GPU
        participants:
          fluid: myFluidSolver
          solid: {solver: mySolidSolver, executor: CPU}
    """

    # The i18n prefix labels the wizard's "add a region" row (neofoam.ui.form_schema).
    participants: dict[str, ParticipantConfig] = Field(
        min_length=1, json_schema_extra={"i18n": "nf.region"}
    )
    executor: Optional[str] = None

    @field_validator("participants", mode="before")
    @classmethod
    def _plain_names(cls, value: Any) -> Any:
        """A plain solver name is the entry ``{solver: <name>}``."""
        if isinstance(value, dict):
            return {
                region: {"solver": entry} if isinstance(entry, str) else entry
                for region, entry in value.items()
            }
        return value

    def solvers(self) -> dict[str, str]:
        """Every region's solver name, in stepping order."""
        return {region: entry.solver for region, entry in self.participants.items()}


_REGION_COMM: list[Any] = []


def use_region_comm(comm: Any) -> None:
    """Make ``comm`` (mpi4py) the communicator of this process's region: :func:`region_comm`.

    For a process that runs one region of a case on part of the MPI ranks, for what
    a region does over its own ranks only (its VTKHDF files). Example::

        use_region_comm(world.Split(color, key=world.rank))
    """
    _REGION_COMM[:] = [comm]


def region_comm() -> Any:
    """The mpi4py communicator of this process's region; ``None`` in a serial run.

    What :func:`use_region_comm` set, else ``MPI_COMM_WORLD`` in a parallel run.
    Example::

        comm = region_comm()  # None: serial
    """
    if _REGION_COMM:
        return _REGION_COMM[0]
    if not (pyf.Pstream.parRun() and pyf.Pstream.nProcs() > 1):
        return None
    from mpi4py import MPI  # noqa: PLC0415 - mpi4py is needed by MPI runs only

    return MPI.COMM_WORLD
