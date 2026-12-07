# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A region as a preCICE participant: :class:`PreciceBackend`, its :class:`PreciceCouplingOp`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np

from neofoam.framework.operations import IterativeOp
from neofoam.lifecycle import register
from neofoam.mpi import initialize, is_initialized

from ..data import check_rows, sent

# the entities a port's preCICE meshes sit at
Entity = Literal["face", "point", "cell"]

if TYPE_CHECKING:
    from neofoam.framework.context import Context

    from ..comm.mpi import RegionComm
    from ..coupled import CoupledPort
    from ..exchanges import CouplingLoop, ParticipantExchanges
    from ..iteration_state import IterationState, StateSnapshot
    from ..location import Geometry


def _import_precice() -> Any:
    """The ``precice`` module of pyprecice; ``ImportError`` naming the extra without it."""
    try:
        import precice  # noqa: PLC0415 - optional extra, imported when a region couples
    except ImportError as error:
        raise ImportError(
            "system/coupling.yaml couples a region through preCICE, which needs pyprecice "
            "(the extra neofoam[precice], built against the libprecice of the case's MPI)"
        ) from error
    return precice


class PreciceBackend:
    """Couples one region as the preCICE participant ``participant``, on its processes.

    Built by a ``type: precice`` coupling of ``system/coupling.yaml``
    (:class:`~neofoam.framework.coupling.config.PreciceCouplingConfig`, which names the
    region, its participant, the ``precice-config.xml`` and each coupled port's preCICE
    mesh); the region's ``@coupled`` instances and
    :class:`~neofoam.framework.coupling.IterationState` stay as for the native loop. Its
    coupling op provides the preCICE meshes of the ports of ``meshes`` and writes
    and reads the data the ports send and receive, by field name. A port's mesh
    is a name, at the points of the one entity its data lives on (a patch's face
    centres, or its points), or a name per entity (``{face: ..., point: ...}``)
    for a patch with face and point data. On a region on several processes each
    process is a rank of the participant, with its own part of the meshes: a
    patch point that processes share is a vertex of each. The participant is
    created, its meshes set and initialized at the first time-step agreement or
    coupling test, and finalized once the coupling ends, at the solver's end
    (:meth:`finalize`, through the region's ``Participant``) or at the latest when
    the process exits, so a partner never waits on a region that failed; pyprecice
    (the extra ``neofoam[precice]``) is imported only then. Not thread safe. Example::

        backend = PreciceBackend("Fluid", "../precice-config.xml", {"interface": "Fluid-Mesh"})
    """

    def __init__(
        self, participant: str, config: str, meshes: Mapping[str, Union[str, Mapping[Entity, str]]]
    ) -> None:
        self.participant = participant
        self.config = config
        self.meshes = dict(meshes)
        self._loop = ""
        self._ports: tuple[CoupledPort, ...] = ()
        self._geometries: dict[str, Geometry] = {}
        # by (port, entity): the preCICE mesh and its vertex ids
        self._mesh_of: dict[tuple[str, str], str] = {}
        self._vertices: dict[tuple[str, str], Any] = {}
        self._comm: Optional[RegionComm] = None
        self._precice: Optional[Any] = None
        self._finalized = False

    def coupling_op(
        self,
        coupling: ParticipantExchanges,
        loop: CouplingLoop,
        ports: Sequence[CoupledPort],
        geometries: Mapping[str, Geometry],
        state: IterationState,
    ) -> PreciceCouplingOp:
        """The op of the region's one loop, around the passes of a time window."""
        self._mesh_of = {
            (port.name, entity): mesh
            for port in ports
            for entity, mesh in port_meshes(port, self.meshes[port.name]).items()
        }
        self._loop, self._ports, self._geometries = loop.name, tuple(ports), dict(geometries)
        self._comm = coupling.comm
        return PreciceCouplingOp(self, f"{coupling.region}.{loop.name}", state)

    def time_step(self, coupling: ParticipantExchanges) -> Callable[[Context], None]:
        """The region steps at most to the end of preCICE's time window."""
        return self._agree_time_step

    def _agree_time_step(self, ctx: Context) -> None:
        """Shorten the region's time step to what is left of preCICE's time window."""
        ctx.time.delta_t = min(ctx.time.delta_t, self.started().get_max_time_step_size())

    def started(self) -> Any:
        """The initialized ``precice.Participant``; initializes it at the first call."""
        if self._finalized:
            raise RuntimeError(
                f"preCICE participant {self.participant}: the coupling has ended (its max-time), "
                "but the region steps on; end both at the same time"
            )
        if self._precice is None:
            self._precice = self._initialize()
            # an error skips the solver's finalize; preCICE's destructor would finalize too,
            # but a destructor need not run as the interpreter exits
            register(f"preCICE {self.participant}", teardown=self.finalize)
        return self._precice

    def finalize(self) -> None:
        """Finalize the participant once, if it started: the partners see the coupling end."""
        if self._precice is None or self._finalized:
            return
        self._finalized = True
        self._precice.finalize()

    def _initialize(self) -> Any:
        """Create the participant, set every port's mesh, write initial data, initialize."""
        precice = _import_precice()
        if is_initialized():
            initialize()  # pyprecice's import starts MPI: it ends after the participant
        if self._comm is None or self._comm.comm.size == 1:
            participant = precice.Participant(self.participant, self.config, 0, 1)
        else:
            comm = self._comm.comm
            participant = precice.Participant(
                self.participant, self.config, int(comm.rank), int(comm.size), comm
            )
        for port in self._ports:
            for entity in port.location.entities:
                mesh = self._mesh_of.get((port.name, entity))
                if mesh is None:
                    continue
                geometry = self._geometries[port.name].of_entity(entity)
                points = _points(port, entity, geometry, participant.get_mesh_dimensions(mesh))
                vertices = participant.set_mesh_vertices(mesh, points)
                self._vertices[port.name, entity] = vertices
        if participant.requires_initial_data():
            self.write(participant, (0, None))
        participant.initialize()
        return participant

    def write(self, participant: Any, when: tuple[int, Any]) -> None:
        """Write what every port sends now, a preCICE data per field; ``when``: iteration, time."""
        for port in self._ports:
            geometry = self._geometries[port.name]
            for stream in port.sends:
                entity = stream.model.entity
                data = sent(stream, port, self._loop, when)
                check_rows(stream, data, geometry.of_entity(entity).size, port)
                mesh, vertices = self._mesh(port, entity)
                for name, values in data.items():
                    participant.write_data(mesh, name, vertices, values)

    def read(self, participant: Any, delta_t: float) -> None:
        """Hand every port what preCICE maps onto its meshes, read at the end of ``delta_t``."""
        for port in self._ports:
            for stream in port.receives:
                mesh, vertices = self._mesh(port, stream.model.entity)
                data = {
                    name: participant.read_data(mesh, name, vertices, delta_t)
                    for name in stream.names
                }
                stream.method(stream.model.model_validate(data))

    def _mesh(self, port: CoupledPort, entity: str) -> tuple[str, Any]:
        """The preCICE mesh of ``port``'s ``entity`` and its vertex ids."""
        return self._mesh_of[port.name, entity], self._vertices[port.name, entity]


def port_meshes(port: CoupledPort, meshes: Union[str, Mapping[Entity, str]]) -> dict[str, str]:
    """The preCICE mesh of each entity of ``port``: ``meshes``, by entity; ``ValueError``.

    A name is the mesh of the one entity the port's data lives on; a mapping
    names one per entity of the port's location, and one for each its data lives on.
    :class:`PreciceBackend` resolves each port's entry of its ``meshes`` with it. Example::

        port_meshes(port, {"face": "Fluid-Faces", "point": "Fluid-Points"})
    """
    streams = (*port.sends, *port.receives)
    used = [e for e in port.location.entities if any(s.model.entity == e for s in streams)]
    if isinstance(meshes, str):
        if len(used) > 1:
            raise ValueError(
                f"{port.label} exchanges {' and '.join(used)} data, which need a preCICE mesh "
                f"each: give its meshes by entity, {{{', '.join(f'{e}: ...' for e in used)}}}"
            )
        return {(used or list(port.location.entities))[0]: meshes}
    unknown = sorted(set(meshes) - set(port.location.entities))
    if unknown:
        raise ValueError(
            f"{port.label} has no {', '.join(unknown)} for a preCICE mesh: its location "
            f"{port.location} has {', '.join(port.location.entities)}"
        )
    missing = [entity for entity in used if entity not in meshes]
    if missing:
        raise ValueError(
            f"{port.label} exchanges {' and '.join(missing)} data, but its preCICE meshes "
            f"{dict(meshes)} name no mesh for it"
        )
    return {str(entity): mesh for entity, mesh in meshes.items()}


def _points(port: CoupledPort, entity: str, geometry: Geometry, dimensions: int) -> Any:
    """The port's ``entity`` points in the mesh's ``dimensions`` (the first); ``ValueError``."""
    points = geometry.points
    if points is not None and len(points) == 0:
        return np.empty((0, dimensions))
    if points is None or np.ndim(points) != 2 or np.shape(points)[1] < dimensions:
        raise ValueError(
            f"{port.label} has no {dimensions}D {entity} points (its location's geometry), "
            "which its preCICE mesh needs"
        )
    return np.ascontiguousarray(points[:, :dimensions])


class PreciceCouplingOp(IterativeOp):
    """A region's op of its preCICE coupling: a loop over the passes of one time window.

    Labelled ``<region>.precice``. Its first test reads what the ports receive;
    every later test writes what they send and advances preCICE by the region's
    time step: the window repeats while preCICE requires reading the checkpoint,
    from the region's ``state`` as the window's first test snapshot it. preCICE
    decides convergence after a pass, so every pass is marked final. An implicit
    window spans one time step of the region: the snapshot holds no old-time values.
    :meth:`PreciceBackend.coupling_op` builds it. Example::

        op = backend.coupling_op(coupling, loop, ports, geometries, state)
    """

    def __init__(self, backend: PreciceBackend, label: str, state: IterationState) -> None:
        super().__init__(self._test)
        self.label = label
        self._backend = backend
        self._state = state
        self._snapshot: Optional[StateSnapshot] = None

    def _test(self, ctx: Context) -> bool:
        """Whether a pass of the window follows; reads what the ports receive for it."""
        participant = self._backend.started()
        iteration = ctx.loops[-1].iteration
        delta_t = participant.get_max_time_step_size() if ctx.time is None else ctx.time.delta_t
        if iteration > 0 and not self._repeats(ctx, participant, delta_t):
            return False
        if participant.requires_writing_checkpoint():
            self._snapshot = self._state.snapshot(ctx.fields)
        self._backend.read(participant, delta_t)
        ctx.mark_final()
        return True

    def _repeats(self, ctx: Context, participant: Any, delta_t: float) -> bool:
        """Write and advance by ``delta_t``; whether the window repeats from the snapshot."""
        iteration = ctx.loops[-1].iteration
        self._backend.write(participant, (iteration, getattr(ctx.time, "value", None)))
        participant.advance(delta_t)
        if participant.requires_reading_checkpoint():
            assert self._snapshot is not None
            self._snapshot.restore(ctx.fields)
            return True
        if self._snapshot is not None and not participant.is_time_window_complete():
            raise ValueError(
                f"{self.label}: the implicit coupling's time window is longer than the region's "
                f"time step ({delta_t}); a repeated window restores no old-time values, so the "
                "region steps the window's size"
            )
        self._snapshot = None
        if not participant.is_coupling_ongoing():
            self._backend.finalize()
        return False
