# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What the solvers share to run as the coupled regions of a ``multiRun`` case."""

import gzip
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

import numpy as np
import pybFoam as pyf
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator

import neofoam.io.dictread as dictread
from neofoam.algorithms.field_writer.writer import FieldHook
from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.framework.coupling import Array, FaceData, PointData
from neofoam.io import YAML, IOStrategy, region_path
from neofoam.mpi import initialize

__all__ = [
    "ControlDictConfig",
    "CoupledEntriesWriteHook",
    "NearWallTemperature",
    "ParticipantConfig",
    "WallDisplacement",
    "WallHeatFlux",
    "WallTemperature",
    "WallTraction",
    "coupled_entries",
    "keep_coupled_entries",
    "region_comm",
    "region_path",
    "restore_coupled_entries",
    "use_region_comm",
]


class ParticipantConfig(BaseModel):
    """The solver of one region, its MPI ``processes`` and its ``executor``.

    An entry of :class:`ControlDictConfig`'s ``participants``; a plain solver name
    there is the entry on one process. ``processes`` above 1 needs ``mpirun``;
    ``executor`` places this region's fields instead of the case's ``executor``.

    Example::

        participants:
          fluid: {solver: myFluidSolver, processes: 2}
          solid: {solver: mySolidSolver, executor: CPU}
    """

    model_config = ConfigDict(extra="forbid")

    solver: str
    processes: PositiveInt = 1
    executor: Optional[str] = None


@IOStrategy(YAML("system/controlDict.yaml"))
class ControlDictConfig(TimeControlConfig):
    """``system/controlDict.yaml``: the time control of every region, and its solvers.

    ``participants`` maps each region to its solver, in stepping order; a region
    is a mesh region of the case, as in OpenFOAM's multi-region cases: its files are
    ``constant/<region>/``, ``system/<region>/`` and ``0/<region>/``, and it writes
    ``<time>/<region>/``. An entry is the solver's name or
    ``{solver: <name>, processes: <n>, executor: <name>}`` (MPI processes under
    ``mpirun``, the region's own executor).
    ``executor`` places every region's fields (``Serial``, ``CPU``, ``GPU``) that
    names none of its own; without either they run on the ``executor`` of the case's
    ``system/controlDict``.

    Example::

        endTime: 10.0
        deltaT: 1.0
        executor: GPU
        participants:
          fluid: {solver: myFluidSolver, processes: 2}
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

    def processes(self) -> dict[str, int]:
        """Every region's number of MPI processes, in stepping order."""
        return {region: entry.processes for region, entry in self.participants.items()}


class WallTemperature(FaceData):
    """What a Neumann side sends: its wall temperature per face.

    The partner, a Dirichlet side, receives it and sends a :class:`WallHeatFlux` back.

    Example::

        @coupled.sends
        def send(self) -> WallTemperature:
            return WallTemperature(T=self.wall_T())
    """

    T: Array


class WallHeatFlux(FaceData):
    """What a Dirichlet side sends: the heat flux per face area into its region.

    The partner, a Neumann side, receives it and sends a :class:`WallTemperature` back.

    Example::

        @coupled.sends
        def send(self) -> WallHeatFlux:
            return WallHeatFlux(q=self.h * (self.wall_T() - self.cell_T()))
    """

    q: Array


class NearWallTemperature(FaceData):
    """What a Robin (mixed) side sends: the temperature next to the wall and its conductance.

    ``T`` is the temperature of the cells next to the faces, ``kDelta`` the heat-transfer
    coefficient between them and the faces (``kappa * deltaCoeffs``, W/m^2/K), as
    OpenFOAM's ``turbulentTemperatureCoupledBaffleMixed`` exchanges them. Both sides of
    a Robin interface send and receive it: each imposes a mixed condition with the
    partner's ``T`` as reference value and the weight ``kDelta_partner / (kDelta_partner +
    kDelta_own)``, so wall temperature and heat flux agree once the iteration converged.

    Example::

        @coupled.sends
        def send(self) -> NearWallTemperature:
            return NearWallTemperature(T=self.cell_T(), kDelta=self.h)
    """

    T: Array
    kDelta: Array

    def value_fraction(self, own_kDelta: Any) -> Any:
        """The receiving side's ``valueFraction`` per face, from its own ``kDelta``."""
        return self.kDelta / (self.kDelta + np.asarray(own_kDelta, dtype=float))


class WallTraction(FaceData):
    """What a fluid sends a solid: the force per area it exerts on each face, ``(n, 3)``.

    The solid receives it and sends a :class:`WallDisplacement` back.

    Example::

        @coupled.sends
        def send(self) -> WallTraction:
            return WallTraction(traction=wall_traction(U, p, rho, self.patch, nu_eff))
    """

    traction: Array


class WallDisplacement(PointData):
    """What a solid sends a fluid: the displacement of each patch point, ``(n, 3)``.

    Example::

        @coupled.receives
        def receive(self, data: WallDisplacement) -> None:
            self.displacement.boundaryFieldRef()[self.patch] == data.D
    """

    D: Array


def coupled_entries(path: Path, patch_types: Mapping[str, str]) -> dict[str, str]:
    """The coupled patches of the field file ``path``: patch -> its ``coupled`` condition.

    ``patch_types`` maps each known condition to the ``type`` its patch must have;
    another condition or type raises ``ValueError``.

    Example::

        coupled_entries(Path("0/T"), {"coupledTemperature": "calculated"})
    """
    entries: dict[str, str] = {}
    for patch, leaves in dictread.read_section(path, "boundaryField").items():
        condition = getattr(leaves.get("coupled"), "text", None)
        if condition is None:
            continue
        if condition not in patch_types:
            raise ValueError(
                f"{path}: patch {patch} is coupled as {condition!r}; known: {sorted(patch_types)}"
            )
        patch_type = getattr(leaves.get("type"), "text", None)
        if patch_type != patch_types[condition]:
            raise ValueError(
                f"{path}: the coupled patch {patch} has type {patch_type}; "
                f"a {condition} patch is {patch_types[condition]!r}"
            )
        entries[patch] = condition
    return entries


def restore_coupled_entries(path: Path, entries: Mapping[str, str]) -> None:
    """Add ``coupled <condition>;`` to each patch of ``entries`` in the written field file ``path``.

    For a file as OpenFOAM writes it (``path.gz`` if compressed): the entry goes
    first in the patch's block; a patch that has one is left alone. Raises
    ``ValueError`` when the file has no such patch. Coupled solvers call it through
    :func:`keep_coupled_entries` after each write.

    Example::

        restore_coupled_entries(Path("0.5/T"), {"interface": "coupledTemperature"})
    """
    compressed = not path.is_file() and path.with_name(path.name + ".gz").is_file()
    target = path.with_name(path.name + ".gz") if compressed else path
    data = gzip.decompress(target.read_bytes()) if compressed else target.read_bytes()
    boundary = data.find(b"boundaryField")
    if boundary < 0:
        raise ValueError(f"{target}: no boundaryField to add the coupled entries to")
    for patch, condition in entries.items():
        start = _patch_block_start(data, boundary, patch)
        if start is None:
            raise ValueError(
                f"{target}: no patch {patch} in boundaryField to add 'coupled {condition}' to"
            )
        if _has_coupled_entry(data, start):
            continue
        entry = f"        coupled         {condition};\n".encode()
        data = data[:start] + entry + data[start:]
    target.write_bytes(gzip.compress(data) if compressed else data)


def _patch_block_start(data: bytes, boundary: int, patch: str) -> Optional[int]:
    """Where the block of ``patch`` after ``boundary`` starts, ``None`` without it."""
    opening = re.compile(rb"\n    " + re.escape(patch.encode()) + rb"[ \t]*\n    \{[ \t]*\n")
    found = opening.search(data, boundary)
    return found.end() if found is not None else None


def _has_coupled_entry(data: bytes, start: int) -> bool:
    """True if the patch block at ``start`` has a ``coupled`` entry before its ``value``."""
    head = data[start : start + 4096].split(b"\n    }", 1)[0]
    return re.search(rb"^\s*coupled\s", head.split(b"value", 1)[0], re.MULTILINE) is not None


@FieldHook.register
class CoupledEntriesWriteHook(FieldHook):
    """Write through ``inner``, then add the ``coupled`` entries back to the written files.

    Neither OpenFOAM's ``fixedValue`` nor NeoN's ``calculated`` writes the entry, so
    a written time would restart uncoupled. Build it with :func:`keep_coupled_entries`.
    """

    field_hook_type: Literal["coupledEntries"] = "coupledEntries"
    inner: Any
    time: Any
    case_dir: Path
    entries: dict[str, dict[str, str]]
    mesh_region: str = "region0"

    def time_directory(self) -> Path:
        """The mesh region's directory of the current time, in ``processor<N>/`` in parallel."""
        case = self.case_dir
        if pyf.Pstream.parRun() and pyf.Pstream.nProcs() > 1:
            case = case / f"processor{pyf.Pstream.myProcNo()}"
        return region_path(case / str(self.time.timeName()), self.mesh_region)

    def write_fields(self, fields: Mapping[str, Any]) -> None:
        self.inner.write_fields(fields)
        directory = self.time_directory()
        for field, patches in self.entries.items():
            restore_coupled_entries(directory / field, patches)


def keep_coupled_entries(
    writer: Any,
    time: Any,
    case_dir: Path,
    entries: Mapping[str, Mapping[str, str]],
    mesh_region: str = "region0",
) -> None:
    """Make ``writer`` (a ``FieldWriter``) add the ``coupled`` entries back after each write.

    Use it in a coupled solver's init with what :func:`coupled_entries` read;
    nothing changes when no patch is coupled. The files are ``mesh_region``'s.

    Example::

        keep_coupled_entries(ctx.models["writer"], foam_time, Path("."), {"T": entries}, "solid")
    """
    if not any(entries.values()):
        return
    writer.hook = CoupledEntriesWriteHook(
        inner=writer.hook,
        time=time,
        case_dir=Path(case_dir),
        entries={field: dict(patches) for field, patches in entries.items() if patches},
        mesh_region=mesh_region,
    )


_REGION_COMM: list[Any] = []


def use_region_comm(comm: Any) -> None:
    """Make ``comm`` (mpi4py) the communicator of this process's region: :func:`region_comm`.

    ``multiRun`` calls it under ``mpirun``, where a process runs one region, for
    what a region does over its own ranks only (its VTKHDF files). Example::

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
    return initialize().COMM_WORLD
