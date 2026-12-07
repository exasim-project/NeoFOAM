# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Regions on MPI processes: :class:`MpiCommChannel` between them, :class:`RegionComm` in one."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
from pydantic import BaseModel

from neofoam.framework.operations import IterativeOp

from ..coupled import CoupledPort
from ..data import Stream, sent
from ..iteration_state import IterationState
from ..location import Geometry
from ..loop._loop_op import CouplingLoopOp, PassRestart
from ..strategies.mapping import IdentityMapping
from .channel import DEFAULT_TIMEOUT, CouplingTimeout, Mailbox, pickled

if TYPE_CHECKING:
    from neofoam.framework.context import Context

    from ..exchanges import CouplingLoop, ParticipantExchanges

# What travels between roots, pickled: (source region, kind, tag, message).
_MESSAGE, _CLOSED, _ABORTED = "message", "closed", "aborted"

# Seconds a waiting root sleeps between two polls: doubling from the first.
_FIRST_PAUSE, _LONGEST_PAUSE = 1e-5, 1e-3


class MpiCommChannel(Mailbox):
    """A comm channel between the roots of regions on MPI processes: one MPI tag, a mailbox per tag.

    multiRun builds it under ``mpirun``; regions on threads of one process use
    :class:`~neofoam.framework.coupling.InProcessCommChannel`. Only a region's root,
    rank 0 of its communicator, talks to other regions (see :class:`RegionComm`).
    ``comm`` spans every process of the run (a ``Dup`` of MPI_COMM_WORLD); ``roots``
    maps each region of the group to its root's rank in it. Communicators are
    mpi4py's, duck-typed: only the launcher imports mpi4py. A deadlock between
    processes shows as a timeout only. Not thread safe.

    Example::

        comm = MPI.COMM_WORLD.Dup()
        comm_channel = MpiCommChannel(comm, {"left": 0, "right": 2}, "left")
        comm_channel.send("left", "right", "interface", {"T": np.ones(3)})
        comm_channel.close("left")
    """

    TAG = 7

    def __init__(
        self,
        comm: Any,
        roots: Mapping[str, int],
        region: str,
        timeout: Optional[float] = DEFAULT_TIMEOUT,
    ) -> None:
        super().__init__(timeout)
        if region not in roots:
            raise ValueError(f"region {region} has no root among {dict(roots)}")
        if roots[region] != comm.rank:
            raise ValueError(
                f"region {region}'s root is rank {roots[region]}, not this process "
                f"(rank {comm.rank}); only a region's root talks to the other regions"
            )
        self.comm = comm
        self.roots = dict(roots)
        self.region = region
        self._sends: list[tuple[str, str, Any]] = []
        self._left = False
        self._pause = _FIRST_PAUSE

    def start(self, regions: Iterable[str]) -> None:
        pass

    def send(self, source: str, target: str, tag: str, message: Any) -> None:
        if target not in self.roots:
            raise ValueError(f"region {source} sends '{tag}' to {target}, which is no region")
        self._post(target, tag, pickled(source, target, tag, (source, _MESSAGE, tag, message)))

    def receive(self, source: str, target: str, tag: str) -> Any:
        self._drain()
        return self._take(source, target, tag)

    def close(self, region: str) -> None:
        """This root's region leaves; wait until every other root closed and every send completed.

        Raises :class:`CouplingTimeout` after ``timeout`` s; closing twice is a no-op.
        """
        if self._left:
            return
        self._left = True
        self._tell(_CLOSED)
        since = time.monotonic()
        while self._missing() or self._pending():
            left = None if self.timeout is None else since + self.timeout - time.monotonic()
            if left is not None and left <= 0:
                raise CouplingTimeout(self._close_report())
            self._wait(left)

    def abort(self, regions: Iterable[str]) -> None:
        """``regions`` leave; this root tells the others when its own region is one of them."""
        regions = set(regions)
        self._aborted |= regions - {self.region}
        if self.region in regions and not self._left:
            self._left = True
            self._tell(_ABORTED)

    def _wait(self, left: Optional[float]) -> None:
        """Take what arrived, else sleep a pause that doubles up to ``_LONGEST_PAUSE``."""
        if self._drain():
            self._pause = _FIRST_PAUSE
            return
        time.sleep(self._pause if left is None else min(self._pause, left))
        self._pause = min(2 * self._pause, _LONGEST_PAUSE)

    def _tell(self, kind: str) -> None:
        """Tell every other root that this region left."""
        payload = pickle.dumps((self.region, kind, None, None))
        for other in self.roots:
            if other != self.region:
                self._post(other, kind, payload)

    def _post(self, target: str, tag: str, payload: bytes) -> None:
        request = self.comm.isend(payload, dest=self.roots[target], tag=self.TAG)
        self._sends.append((target, tag, request))
        self._pending()

    def _pending(self) -> list[tuple[str, str, Any]]:
        """The sends not complete yet, tested without blocking."""
        self._sends = [send for send in self._sends if not send[2].Test()]
        return self._sends

    def _missing(self) -> list[str]:
        """The other roots that have not left yet."""
        left = self._closed | self._aborted | {self.region}
        return sorted(set(self.roots) - left)

    def _drain(self) -> bool:
        """Take every message that arrived into the mailboxes; whether one arrived."""
        arrived = False
        while self.comm.iprobe(tag=self.TAG):
            source, kind, tag, message = pickle.loads(self.comm.recv(tag=self.TAG))
            if kind == _MESSAGE:
                self._messages[(source, self.region, tag)].append(message)
            elif kind == _CLOSED:
                self._closed.add(source)
            else:
                self._aborted.add(source)
            arrived = True
        return arrived

    def _close_report(self) -> str:
        """Why :meth:`close` timed out: the roots not closed, the sends not complete."""
        sends = ", ".join(f"{self.region}→{target} '{tag}'" for target, tag, _ in self._sends)
        return self._report(
            f"a coupling timeout: region {self.region} waited {self.timeout:g} s to close "
            f"(commChannelTimeout); not closed: {', '.join(self._missing()) or 'none'}; "
            f"sends not complete: {sends or 'none'}"
        )


class RegionComm:
    """The processes of a region on several, for its coupling: the root speaks for them.

    multiRun gives it to a region on more than one process (``ParticipantExchanges.comm``);
    the region's coupling ops then run on the whole ports on the root, gathered from
    its processes and scattered back (a patch's points, shared between processes,
    once each), while the others run a follower op.
    ``comm`` is the region's mpi4py communicator; rank 0 is the root. Every
    method is collective: each process of the region calls it, in the same order.

    Example::

        comm = RegionComm(MPI.COMM_WORLD.Split(color, key=rank))
        gathered = comm.gather(local_rows)  # (rows, counts) on the root, None elsewhere
        full, counts = gathered if comm.is_root else (None, None)
        mine = comm.scatter(full, counts)  # local_rows again, on every process
    """

    def __init__(self, comm: Any) -> None:
        self.comm = comm

    @property
    def is_root(self) -> bool:
        """Whether this process is the region's root, rank 0."""
        return int(self.comm.rank) == 0

    def gather(self, local: Any) -> Optional[tuple[Any, Optional[tuple[int, ...]]]]:
        """Every process's rows of ``local`` in rank order, with the rows of each, on the root.

        ``None`` on the other processes; ``(None, None)`` when every process
        passes ``None``. Raises ``ValueError`` when only some do.
        """
        parts = self.comm.gather(None if local is None else np.asarray(local, dtype=float), root=0)
        if not self.is_root:
            return None
        if all(part is None for part in parts):
            return None, None
        if any(part is None for part in parts):
            ranks = [rank for rank, part in enumerate(parts) if part is None]
            raise ValueError(f"the processes {ranks} of the region have no data, the others have")
        counts = tuple(len(part) for part in parts)
        filled = [part for part in parts if len(part)]
        return (np.concatenate(filled) if filled else parts[0]), counts

    def scatter(self, full: Any, counts: Optional[Sequence[int]]) -> Any:
        """Each process's ``counts[rank]`` rows of the root's ``full``, in order."""
        parts = None
        if self.is_root:
            full = np.asarray(full, dtype=float)
            if counts is None or len(counts) != self.comm.size or sum(counts) != len(full):
                raise ValueError(
                    f"cannot scatter {len(full)} rows over the region's {self.comm.size} "
                    f"processes by the counts {counts}"
                )
            parts = np.split(full, np.cumsum(counts)[:-1])
        return self.comm.scatter(parts, root=0)

    def counts(self, rows: Optional[int]) -> Optional[tuple[int, ...]]:
        """Every process's number of ``rows`` on the root; ``None`` elsewhere or if one lacks it."""
        counts = self.comm.gather(rows, root=0)
        if not self.is_root or any(count is None for count in counts):
            return None
        return tuple(counts)

    def bcast(self, value: Any) -> Any:
        """The root's ``value``, on every process."""
        return self.comm.bcast(value, root=0)

    def coupling_op(
        self,
        coupling: ParticipantExchanges,
        loop: CouplingLoop,
        ports: Sequence[CoupledPort],
        geometries: Mapping[str, Geometry],
        state: IterationState,
    ) -> IterativeOp:
        """The op of ``loop`` here: the coupling op on the root, a follower elsewhere.

        Every process snapshots and restores its part of the region's ``state``.
        """
        _refuse_identity(coupling, loop, ports, int(self.comm.size))
        parts = [_Port(self, port, geometries[port.name]) for port in ports]
        if self.is_root:
            return _RootOp(coupling, loop, parts, self, state)
        return _FollowerOp(loop, parts, self, state)

    def time_step(self, agree: Callable[[Context], None]) -> Callable[[Context], None]:
        """``agree`` on the root; its time step on every process of the region."""

        def step(ctx: Context) -> None:
            if self.is_root:
                agree(ctx)
            ctx.time.delta_t = self.bcast(ctx.time.delta_t)

        return step


def _spread(port: CoupledPort) -> bool:
    """Whether the port's rows are spread over the processes: a patch or the cells, no Global."""
    return not ({"value", "probe"} & set(port.location.entities))


def _refuse_identity(
    coupling: ParticipantExchanges, loop: CouplingLoop, ports: Sequence[CoupledPort], processes: int
) -> None:
    """Raise ``ValueError`` if an exchange maps a port spread over the processes by identity."""
    # the root gathers a port's rows in rank order: not the order of the region on one
    # process, nor its partner's
    spread = {port.name for port in ports if _spread(port)}
    for exchange in coupling.loop_exchanges(loop):
        port = dict(exchange.ends).get(coupling.region)
        if port in spread and isinstance(exchange.mapping, IdentityMapping):
            raise ValueError(
                f"exchange '{exchange.name}' maps {coupling.region}.{port} by 'identity', but "
                f"region {coupling.region} runs on {processes} processes, whose rows the "
                "coupling gathers in rank order, not in its partner's; choose a mapping by "
                "points (nearest-neighbor) or run the region on one process"
            )


# coordinates closer than this fraction of the points' extent are one point
POINT_TOLERANCE = 1e-9


def unique_points(points: Any, tolerance: float = POINT_TOLERANCE) -> tuple[Any, Any]:
    """Where each row of ``points`` sits among its unique rows, and those rows.

    Rows coinciding within ``tolerance`` times the points' extent are one: a
    patch point that several processes share. The unique rows keep the order in
    which they first appear, so points without duplicates keep theirs. For the
    points gathered from a region's processes; :class:`RegionComm` uses it.
    Example::

        index, unique = unique_points(gathered)  # gathered[i] is unique[index[i]]
    """
    points = np.asarray(points, dtype=float)
    if not len(points):
        return np.zeros(0, dtype=int), points
    flat = points.reshape(len(points), -1)
    low = flat.min(axis=0)
    extent = float(np.max(flat.max(axis=0) - low)) or 1.0
    keys = np.round((flat - low) / (tolerance * extent)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    renumbered = np.empty_like(order)
    renumbered[order] = np.arange(len(order))
    return renumbered[np.reshape(inverse, -1)], points[first[order]]


@dataclass
class _Layout:
    """How one entity's rows of a port spread over the region's processes, on the root."""

    # counts: the rows of each process, in rank order. A patch's points are shared
    # between processes: index places each gathered row among the region's size unique
    # points; faces and cells have none, their gathered rows are the region's
    counts: Optional[tuple[int, ...]] = None
    index: Optional[Any] = None
    size: Optional[int] = None

    def whole(self, gathered: Any) -> Any:
        """The region's rows of the processes' rows ``gathered``: a shared point's last one."""
        if self.index is None or gathered is None:
            return gathered
        gathered = np.asarray(gathered, dtype=float)
        whole = np.zeros((self.size or 0, *gathered.shape[1:]))
        whole[self.index] = gathered
        return whole

    def spread(self, whole: Any) -> Any:
        """The processes' rows, in rank order, of the region's rows ``whole``."""
        if self.index is None or whole is None:
            return whole
        return np.asarray(whole, dtype=float)[self.index]


class _Port:
    """A port over the region's processes: rows gathered to the root (a shared point once)."""

    def __init__(self, comm: RegionComm, port: CoupledPort, geometry: Geometry) -> None:
        self._comm = comm
        self.port = port
        self.geometry = geometry
        self._layouts: dict[str, _Layout] = {}
        if not _spread(port):
            return
        main = port.location.entities[0]
        if main == "point":
            self.geometry = self._points(geometry)
            return
        # the rows per process even without points or measures, for what the port receives
        counts = comm.counts(geometry.size)
        self._layouts[main] = _Layout(counts)
        points = self.gather(geometry.points, main)
        measures = self.gather(geometry.measures, main)
        entities = {s.model.entity for s in (*port.sends, *port.receives)}
        others: dict[str, Geometry] = {}
        if "point" in entities and "point" in port.location.entities:
            others["point"] = self._points(geometry.of_entity("point"))
        if comm.is_root:
            whole = Geometry.of(points, measures)
            size = whole.size if counts is None else sum(counts)
            self.geometry = Geometry(whole.points, whole.measures, size, others)

    def _points(self, geometry: Geometry) -> Geometry:
        """The region's unique points of the processes' ``geometry``, on the root (else its own)."""
        if geometry.points is None:
            raise ValueError(
                f"{self.port.label} exchanges point data on a region on several processes, "
                "which needs the patch's points (MeshGeometry.patch_points) to tell the points "
                "the processes share"
            )
        gathered = self._comm.gather(geometry.points)
        if gathered is None:
            self._layouts["point"] = _Layout()
            return geometry
        full, counts = gathered
        index, points = unique_points(full)
        self._layouts["point"] = _Layout(counts, index, len(points))
        return Geometry.of(points, None)

    def gather(self, rows: Any, entity: str = "face") -> Any:
        """The region's rows of ``entity`` of all processes' ``rows``, on the root (else None)."""
        gathered = self._comm.gather(rows)
        if gathered is None:
            return None
        full, counts = gathered
        layout = self._layouts.setdefault(entity, _Layout())
        if layout.counts is None and counts is not None:
            layout.counts = counts
        return layout.whole(full)

    def scatter(self, whole: Any, entity: str) -> Any:
        """This process's rows of the region's rows ``whole`` of ``entity`` (on the root)."""
        layout = self._layouts.get(entity, _Layout())
        return self._comm.scatter(layout.spread(whole), layout.counts)

    def gather_sent(self, stream: Stream, sent: BaseModel) -> BaseModel:
        """What the whole port sends of ``stream``: the processes' rows, or the root's value."""
        if not _spread(self.port):
            return sent
        entity = stream.model.entity
        rows = {name: self.gather(getattr(sent, name), entity) for name in stream.names}
        whole: BaseModel = stream.model.model_validate(rows)
        return whole

    def gather_sends(self, loop: str, when: tuple[int, Any]) -> None:
        """On a follower: this process's rows of what the port sends, gathered to the root."""
        for stream in self.port.sends:
            data = sent(stream, self.port, loop, when)
            if _spread(self.port):
                for name in stream.names:
                    self.gather(data[name], stream.model.entity)

    def hand_over(self, whole: Mapping[str, BaseModel]) -> None:
        """Hand each receiving stream its rows of what the whole port receives (on the root)."""
        for stream in self.port.receives:
            received = whole.get(stream.key)
            if _spread(self.port):
                rows = {
                    name: self.scatter(
                        None if received is None else getattr(received, name), stream.model.entity
                    )
                    for name in stream.names
                }
                stream.method(stream.model.model_validate(rows))
            else:
                stream.method(self._comm.bcast(received))


class _RootOp(CouplingLoopOp):
    """The coupling op on a region's root: on the whole ports, its decision broadcast."""

    def __init__(
        self,
        coupling: ParticipantExchanges,
        loop: CouplingLoop,
        parts: Sequence[_Port],
        comm: RegionComm,
        state: IterationState,
    ) -> None:
        self._comm = comm
        self._parts = list(parts)
        self._whole: dict[str, dict[str, BaseModel]] = {part.port.name: {} for part in parts}
        super().__init__(
            coupling,
            loop,
            [self._whole_port(part) for part in parts],
            {part.port.name: part.geometry for part in parts},
            state,
        )

    def _whole_port(self, part: _Port) -> CoupledPort:
        """``part``'s port on the whole rows: it sends them gathered, receives into ``_whole``."""
        whole = self._whole[part.port.name]

        def sends(stream: Stream) -> Stream:
            return Stream(stream.model, lambda: part.gather_sent(stream, stream.method()))

        def receives(stream: Stream) -> Stream:
            return Stream(stream.model, lambda data: whole.__setitem__(stream.key, data))

        return replace(
            part.port,
            sends=tuple(sends(stream) for stream in part.port.sends),
            receives=tuple(receives(stream) for stream in part.port.receives),
        )

    def _decided(self, go_on: bool, final: bool) -> None:
        """Tell the followers the decision."""
        # before the root restores the state: a restore can be collective (moving the mesh's
        # points), so every process enters it after the decision
        self._comm.bcast((go_on, final))

    def _test(self, ctx: Context) -> bool:
        """The coupling op's test, its decision told the followers, what arrived handed over."""
        go_on = super()._test(ctx)
        if go_on:
            for part in self._parts:
                part.hand_over(self._whole[part.port.name])
                self._whole[part.port.name].clear()
        return go_on


class _FollowerOp(IterativeOp):
    """A coupling op's place on a region's other processes: the root decides for them."""

    def __init__(
        self, loop: CouplingLoop, parts: Sequence[_Port], comm: RegionComm, state: IterationState
    ) -> None:
        super().__init__(self._test)
        self.loop = loop
        self._comm = comm
        self._parts = list(parts)
        self._restart = PassRestart(loop, state)

    def _test(self, ctx: Context) -> bool:
        """Send this process's rows to the root, follow its decision, take what arrived."""
        self._restart.enter(ctx)
        when = (ctx.loops[-1].iteration, getattr(ctx.time, "value", None))
        for part in self._parts:
            part.gather_sends(self.loop.name, when)
        go_on, final = self._comm.bcast(None)
        if not go_on:
            self._restart.leave()
            return False
        ctx.mark_final(final)
        self._restart.repeat(ctx)
        for part in self._parts:
            part.hand_over({})
        return True
