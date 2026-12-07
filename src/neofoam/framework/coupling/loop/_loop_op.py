# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A region's coupling op: one coupling loop in the region's graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Sequence

import numpy as np

from neofoam.framework import execution_observer
from neofoam.framework.operations import IterativeOp

from ..comm.channel import Data, Tag
from ..coupled import CoupledPort
from ..data import Stream, check_received, check_rows, sent
from ..iteration_state import IterationState, StateSnapshot
from ..location import Geometry
from ..strategies.mapping import BoundMapping
from ._leader import Decision, GroupStream, Leader, LocalStream, Loops

if TYPE_CHECKING:
    from neofoam.framework.context import Context

    from ..exchanges import CouplingLoop, Exchange, ParticipantExchanges


def _path(names: Sequence[Optional[str]]) -> str:
    """``time_loop > ab``, or ``top``."""
    return " > ".join(str(name) for name in names) or "top"


class PassRestart:
    """A coupling op's snapshot of the region's state: taken at the first pass, restored after."""

    def __init__(self, loop: CouplingLoop, state: IterationState) -> None:
        # an explicit loop never repeats a pass
        self._state = state if loop.max_iterations > 1 else None
        self._snapshot: Optional[StateSnapshot] = None

    def enter(self, ctx: Context) -> None:
        """Snapshot the state at the loop's first test of a time step."""
        if self._state and ctx.loops[-1].iteration == 0:
            self._snapshot = self._state.snapshot(ctx.fields)

    def repeat(self, ctx: Context) -> None:
        """Restore the snapshot before every pass after the first."""
        if self._snapshot is not None and ctx.loops[-1].iteration > 0:
            self._snapshot.restore(ctx.fields)

    def leave(self) -> None:
        """Drop the snapshot when the loop ends."""
        self._snapshot = None


class CouplingLoopOp(IterativeOp):
    """A region's op of a coupling loop: a loop whose test exchanges the loop's ports' data.

    Labelled ``<region>.<loop>``. The first test tells each partner what the
    port sends and its geometry and checks the pairing; every test sends the
    leader what the ports send, one stream per data model, and hands each port
    its mapped data as the leader decides. ``geometries``: each port's, by name.
    In an implicit loop it snapshots the region's ``state`` at the first test of
    a time step and restores it before every repeated pass. Not thread safe.
    """

    def __init__(
        self,
        coupling: ParticipantExchanges,
        loop: CouplingLoop,
        ports: Sequence[CoupledPort],
        geometries: Mapping[str, Geometry],
        state: IterationState,
    ) -> None:
        super().__init__(self._test)
        self.region = coupling.region
        self.loop = loop
        self.label = f"{coupling.region}.{loop.name}"
        self._coupling = coupling
        self._comm_channel = coupling.require_comm_channel()
        self._exchanges = coupling.loop_exchanges(loop)
        self._group = coupling.loop_group(loop)
        self._leader = self._group[-1]
        self._by_port = {
            dict(exchange.ends)[self.region]: exchange
            for exchange in self._exchanges
            if self.region in dict(exchange.ends)
        }
        self._ports = tuple(ports)
        self._geometries = dict(geometries)
        self._restart = PassRestart(loop, state)
        self._check()
        # set at the first test
        self._connected = False
        # by (port, stream key): a port's face and point data map from different points
        self._mappers: dict[LocalStream, BoundMapping] = {}
        self._controller: Optional[Leader] = None
        # the streams whose data the partner receives fresh, as the leader last decided
        self._fresh: frozenset[LocalStream] = frozenset()

    def _check(self) -> None:
        """Raise ``ValueError`` when an exchange connects a port with no coupled instance."""
        names = [port.name for port in self._ports]
        for name, exchange in self._by_port.items():
            if name not in names:
                raise ValueError(
                    f"exchange '{exchange.name}' connects {self.region}.{name}, which has no "
                    "coupled instance (no coupling(ctx).add on that location)"
                )

    @property
    def ports(self) -> tuple[CoupledPort, ...]:
        """The region's ports, in the order they receive."""
        return self._ports

    @property
    def is_leader(self) -> bool:
        """Whether this op decides for its loop: its region steps last of the loop's."""
        return self.region == self._leader

    @property
    def group(self) -> tuple[str, ...]:
        """The regions the loop's exchanges connect with this region, in stepping order."""
        return self._group

    @property
    def controller(self) -> Optional[Leader]:
        """The :class:`Leader`, built at its first loop test; ``None`` in other regions."""
        return self._controller

    def exchange_of(self, port: CoupledPort) -> Exchange:
        """The exchange ``port`` belongs to."""
        return self._by_port[port.name]

    def partner(self, port: CoupledPort) -> str:
        """``<region>.<port>`` of the port ``port`` exchanges with."""
        region, name = self.exchange_of(port).partner(self.region)
        return f"{region}.{name}"

    def _test(self, ctx: Context) -> bool:
        """The loop test: exchange this iteration's data; whether another iteration runs."""
        loops = self._enclosing(ctx)
        iteration = ctx.loops[-1].iteration
        if not self._connected:
            self._connect(loops)
        self._restart.enter(ctx)
        time = getattr(ctx.time, "value", None)
        current = self._current((iteration, time))
        for port in self._ports:
            exchange = self.exchange_of(port)
            for stream in port.sends:
                if (port.name, stream.key) in self._fresh:
                    tag = Tag.data(exchange.name, stream.key)
                    self._send(self._partner_region(port), tag, current[(port.name, stream.key)])
        go_on, final, decided, self._fresh = self._decide(
            current, time if iteration == 0 else None, loops, iteration
        )
        self._decided(go_on, go_on and final)
        if not go_on:
            self._fresh = frozenset()
            self._restart.leave()
            return False
        ctx.mark_final(final)
        self._restart.repeat(ctx)
        for port in self._ports:
            self._hand_over(port, decided)
        return True

    def _decided(self, go_on: bool, final: bool) -> None:
        """Called once the pass is decided, before the state is restored for a repeated pass."""

    def _current(self, when: tuple[int, Any]) -> dict[LocalStream, Data]:
        """What every port sends now, by stream; ``ValueError`` for a wrong row count."""
        current: dict[LocalStream, Data] = {}
        for port in self._ports:
            geometry = self._geometries[port.name]
            for stream in port.sends:
                data = sent(stream, port, self.loop.name, when)
                check_rows(stream, data, geometry.of_entity(stream.model.entity).size, port)
                current[(port.name, stream.key)] = data
        return current

    def _partner_region(self, port: CoupledPort) -> str:
        """The region of the port ``port`` exchanges with."""
        return self.exchange_of(port).partner(self.region)[0]

    def _enclosing(self, ctx: Context) -> Loops:
        """``ctx.loops`` without the op's own entry; coupling ops by loop name, to compare."""
        loop_names = {f"{self.region}.{loop.name}": loop.name for loop in self._coupling.loops}
        return tuple(
            (loop_names.get(entry.name or "", entry.name), entry.iteration)
            for entry in ctx.loops[:-1]
        )

    def _send(self, target: str, tag: str, message: Any) -> None:
        """Send ``message`` from this region to ``target``."""
        self._comm_channel.send(self.region, target, tag, message)

    def _receive(self, source: str, tag: str) -> Any:
        """The next message ``source`` sent this region under ``tag``."""
        return self._comm_channel.receive(source, self.region, tag)

    def _connect(self, loops: Loops) -> None:
        """Tell each partner what a port sends and the leader the region's streams; check them."""
        path = tuple(name for name, _iteration in loops)
        for port in self._ports:
            announced = {
                "label": port.label,
                "sends": {stream.key: stream.model.__qualname__ for stream in port.sends},
                "entities": {stream.key: stream.model.entity for stream in port.sends},
                "geometry": self._geometries[port.name],
            }
            self._send(self._partner_region(port), Tag.port(self.exchange_of(port).name), announced)
        streams = [
            (port.name, stream.key, stream.names) for port in self._ports for stream in port.sends
        ]
        if not self.is_leader:
            self._send(self._leader, self._tag("streams"), (path, streams))
        for port in self._ports:
            exchange = self.exchange_of(port)
            announced = self._receive(self._partner_region(port), Tag.port(exchange.name))
            check_received(exchange.name, announced, port)
            for stream in port.receives:
                self._mappers[(port.name, stream.key)] = self._bind(
                    exchange, announced, port, stream
                )
        if self.is_leader:
            self._controller = Leader(
                self._loop_streams(path, streams), self.label, self.loop, self._group
            )
        self._connected = True

    def _bind(
        self, exchange: Exchange, announced: dict[str, Any], port: CoupledPort, stream: Stream
    ) -> Any:
        """The exchange's mapping of ``stream`` onto ``port``; ``ValueError`` naming both ports."""
        # each side's geometry is that of the stream's entity: a patch's face centres or points
        sent_entity, received_entity = announced["entities"][stream.key], stream.model.entity
        try:
            exchange.mapping.check(sent_entity, received_entity)
            return exchange.mapping.bind(
                announced["geometry"].of_entity(sent_entity),
                self._geometries[port.name].of_entity(received_entity),
            )
        except ValueError as error:
            raise ValueError(
                f"exchange '{exchange.name}' ({announced['label']} -> {port.label}): {error}"
            ) from None

    def _tag(self, what: Literal["streams", "iteration", "decision"]) -> str:
        """The tag of ``what`` in this op's loop."""
        return Tag.loop(self.loop.name, what)

    def _loop_streams(self, path: tuple[Optional[str], ...], own: list[Any]) -> list[GroupStream]:
        """The leader: every region's streams; ``ValueError`` when their loops differ."""
        received = {
            region: (path, own)
            if region == self.region
            else self._receive(region, self._tag("streams"))
            for region in self._group
        }
        paths = {region: there for region, (there, _streams) in received.items()}
        if len(set(paths.values())) > 1:
            where = ", ".join(f"{region}: {_path(there)}" for region, there in paths.items())
            raise ValueError(
                f"coupling '{self.loop.name}' sits in different loops in its regions: {where}; "
                "a coupling loop must run equally often in all its regions – put the exchanges "
                "in one coupling loop or place it alike"
            )
        by_end = {end: exchange for exchange in self._exchanges for end in exchange.ends}
        return [
            GroupStream(
                region,
                port,
                key,
                tuple(names),
                by_end[(region, port)].partner(region),
                by_end[(region, port)].name,
            )
            for region in self._group
            for port, key, names in received[region][1]
        ]

    def _decide(
        self, current: dict[LocalStream, Data], time: Any, loops: Loops, iteration: int
    ) -> Decision:
        """The leader's decision for this region; the leader checks the regions' times and loops."""
        if not self.is_leader:
            self._send(self._leader, self._tag("iteration"), (time, loops, current))
            decision: Decision = self._receive(self._leader, self._tag("decision"))
            return decision
        sent_by = {
            region: (time, loops, current)
            if region == self.region
            else self._receive(region, self._tag("iteration"))
            for region in self._group
        }
        leader = self._controller
        assert leader is not None
        decisions = leader.decisions(sent_by, iteration)
        for region, decision in decisions.items():
            if region != self.region:
                self._send(region, self._tag("decision"), decision)
        return decisions[self.region]

    def _hand_over(self, port: CoupledPort, decided: dict[LocalStream, Optional[Data]]) -> None:
        """Map what the partner sent (or the carried data) onto ``port``; hand each stream over."""
        for stream in port.receives:
            received = self._mapped(port, stream, decided[(port.name, stream.key)])
            observer = execution_observer.current()
            if observer is not None:
                observer.coupling_exchanged(self, port, received)
            stream.method(received)

    def _mapped(self, port: CoupledPort, stream: Stream, data: Optional[Data]) -> Any:
        """``data`` (``None``: received fresh from the partner) mapped onto ``port``."""
        if data is None:
            tag = Tag.data(self.exchange_of(port).name, stream.key)
            data = self._receive(self._partner_region(port), tag)
        else:
            # in the leader's region the carried data is the leader's own history
            data = {name: np.array(values) for name, values in data.items()}
        return stream.model.model_validate(self._mappers[(port.name, stream.key)](data))
