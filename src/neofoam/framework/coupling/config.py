# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""How a case couples its regions, ``system/coupling.yaml``: :class:`CouplingConfig`."""

from functools import partial
from typing import Annotated, Any, Literal, Optional, Sequence, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainValidator,
    SerializeAsAny,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from neofoam.framework.types import Placement
from neofoam.io import YAML, BaseConfig, IOStrategy

from .comm.channel import DEFAULT_TIMEOUT, CommChannel
from .exchanges import (
    CouplingLoop,
    Exchange,
    ParticipantExchanges,
    build_participant_exchanges,
    check_exchanges,
    check_regions,
)
from .field_port import FieldPort
from .precice.backend import Entity, PreciceBackend
from .strategies.acceleration import CouplingAcceleration
from .strategies.convergence import CouplingConvergence
from .strategies.mapping import CouplingMapping, default_mapping


def _created(family: Any, variable: str, value: Any) -> Any:
    """The strategy of ``family`` that ``value`` names: ``{type: ..., <option>: ...}`` or a type."""
    if isinstance(value, str):
        value = {"type": value}
    if not isinstance(value, dict):
        return value
    return getattr(family.create(**{variable: value}), variable)


def _schema(what: str) -> WithJsonSchema:
    """An open object: a plugin adds its own options."""
    return WithJsonSchema({"type": "object", "description": f"a {what}: its type and options"})


MappingConfig = Annotated[
    SerializeAsAny[CouplingMapping],
    BeforeValidator(partial(_created, CouplingMapping, "mapping")),
    _schema("mapping"),
]
AccelerationConfig = Annotated[
    SerializeAsAny[CouplingAcceleration],
    BeforeValidator(partial(_created, CouplingAcceleration, "acceleration")),
    _schema("acceleration"),
]
ConvergenceConfig = Annotated[
    SerializeAsAny[CouplingConvergence],
    BeforeValidator(partial(_created, CouplingConvergence, "convergence")),
    _schema("convergence measure"),
]


class ExchangeConfig(BaseModel):
    """One exchange: the port of each of its two regions; ``name`` defaults to theirs."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    ports: dict[str, str] = Field(min_length=2, max_length=2)
    mapping: MappingConfig = Field(default_factory=default_mapping)


class FieldPortConfig(BaseModel):
    """A field port of ``ports:``: the region's ``field`` on ``patch`` (none: its cells).

    ``direction`` ``out`` reads it (the default), ``in`` writes it, ``inout`` both.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    field: str
    patch: Optional[str] = None
    direction: Literal["out", "in", "inout"] = "out"

    def field_port(self) -> FieldPort:
        """The :class:`FieldPort` this entry describes."""
        return FieldPort(self.name, self.field, self.patch, self.direction)


class LoopExchangeConfig(BaseModel):
    """An exchange of a coupling loop and the acceleration of its data; a plain name has none."""

    model_config = ConfigDict(extra="forbid")

    name: str
    acceleration: Optional[AccelerationConfig] = None


class PlacementConfig(BaseModel):
    """Where a loop's op sits in a region's graph, as a :class:`Placement`."""

    model_config = ConfigDict(extra="forbid")

    operations: Optional[list[str]] = None


class CouplingLoopConfig(BaseModel):
    """One native coupling loop of ``couplings`` (``type: native``, the default).

    ``acceleration`` relaxes the carried data of all its exchanges as one
    (:attr:`CouplingLoop.joint_acceleration`), instead of an acceleration per exchange.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["native"] = Field(default="native", exclude=True)
    name: str
    scheme: Literal["serial", "parallel"] = CouplingLoop.scheme
    maxIterations: int = Field(default=CouplingLoop.max_iterations, gt=0)
    exchanges: list[LoopExchangeConfig] = Field(min_length=1)
    acceleration: Optional[AccelerationConfig] = None
    convergence: list[ConvergenceConfig] = Field(min_length=1)
    wraps: dict[str, PlacementConfig] = Field(default_factory=dict)

    @field_validator("exchanges", mode="before")
    @classmethod
    def _plain_names(cls, value: Any) -> Any:
        """A plain exchange name is ``{name: <it>}``, without an acceleration."""
        if isinstance(value, list):
            return [{"name": entry} if isinstance(entry, str) else entry for entry in value]
        return value

    def coupling_loop(self) -> CouplingLoop:
        """The loop, with an acceleration of its own per exchange (they keep state)."""
        return CouplingLoop(
            self.name,
            tuple(exchange.name for exchange in self.exchanges),
            max_iterations=self.maxIterations,
            scheme=self.scheme,
            convergence=tuple(self.convergence),
            acceleration={
                exchange.name: exchange.acceleration.model_copy(deep=True)
                for exchange in self.exchanges
                if exchange.acceleration is not None
            },
            joint_acceleration=(
                None if self.acceleration is None else self.acceleration.model_copy(deep=True)
            ),
            placement={
                region: Placement(None if wraps.operations is None else tuple(wraps.operations))
                for region, wraps in self.wraps.items()
            },
        )


class PreciceCouplingConfig(BaseModel):
    """A coupling of ``couplings`` through preCICE (``type: precice``) of one region.

    The region ``region`` is the preCICE participant ``participant``. ``meshes``
    gives each coupled port of ``region`` the preCICE mesh it provides (in
    ``config``'s dimensions): a name, at the points its data lives on (a patch's
    face centres, or its points), or one per entity, ``{face: ..., point: ...}``,
    for a patch with face and point data; each data field a port's
    ``@coupled`` instances send or receive is the preCICE data of that name.
    Mapping, acceleration and convergence are ``config``'s (``precice-config.xml``,
    relative to the case). ``wraps`` places the op ``<region>.<name>`` as a native
    loop's (default: the whole top scope). One preCICE coupling per case: preCICE
    runs one participant per process. Example::

        couplings:
          - {type: precice, region: fluid, participant: Fluid, meshes: {interface: Fluid-Mesh}}
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["precice"]
    name: str = "precice"
    region: str
    participant: str
    config: str = "precice-config.xml"
    meshes: dict[str, Union[str, dict[Entity, str]]] = Field(min_length=1)
    wraps: dict[str, PlacementConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _wraps_its_region(self) -> "PreciceCouplingConfig":
        """Raise ``ValueError`` if ``wraps`` places the op in another region."""
        others = sorted(set(self.wraps) - {self.region})
        if others:
            raise ValueError(
                f"preCICE coupling '{self.name}' places its op in the regions {others}; it "
                f"couples region {self.region} only"
            )
        return self

    def coupling_exchanges(self) -> tuple[Exchange, ...]:
        """An exchange per port, named after its meshes, ending at ``("precice", meshes)``."""
        return tuple(
            Exchange(name, ((self.region, port), ("precice", name)))
            for port, name in self._exchange_names().items()
        )

    def _exchange_names(self) -> dict[str, str]:
        """Each port's exchange: its mesh, or its meshes joined by ``+``."""
        return {
            port: mesh if isinstance(mesh, str) else "+".join(mesh.values())
            for port, mesh in self.meshes.items()
        }

    def coupling_loop(self) -> CouplingLoop:
        """The region's one loop over its exchanges; preCICE decides convergence."""
        placement = {
            region: Placement(None if wraps.operations is None else tuple(wraps.operations))
            for region, wraps in self.wraps.items()
        }
        return CouplingLoop(self.name, tuple(self._exchange_names().values()), placement=placement)

    def participant_exchanges(self) -> ParticipantExchanges:
        """The coupling of the region, through a :class:`PreciceBackend`."""
        backend = PreciceBackend(self.participant, self.config, self.meshes)
        return ParticipantExchanges(
            self.region,
            (self.region,),
            self.coupling_exchanges(),
            None,
            (self.coupling_loop(),),
            backend=backend,
        )


COUPLING_TYPES: dict[str, type[BaseModel]] = {
    "native": CouplingLoopConfig,
    "precice": PreciceCouplingConfig,
}


def _coupling(value: Any) -> Any:
    """The coupling ``value``'s ``type`` names (``native`` without one)."""
    if isinstance(value, (CouplingLoopConfig, PreciceCouplingConfig)):
        return value
    kind = value.get("type", "native") if isinstance(value, dict) else "native"
    if kind not in COUPLING_TYPES:
        raise ValueError(f"unknown coupling type {kind!r}; known: {sorted(COUPLING_TYPES)}")
    return COUPLING_TYPES[kind].model_validate(value)


# a union discriminated by ``type`` (default ``native``); validated by hand, so an error's
# location stays the entry's (``couplings.0.scheme``), with no tag in it
_AnyCoupling = Union[CouplingLoopConfig, PreciceCouplingConfig]
CouplingEntryConfig = Annotated[
    _AnyCoupling, PlainValidator(_coupling, json_schema_input_type=_AnyCoupling)
]


@IOStrategy(YAML("system/coupling.yaml"))
class CouplingConfig(BaseConfig):
    """``system/coupling.yaml``: field ports, the exchanges and the coupling loops.

    multiRun loads it from the case; build a coupling in Python with
    :func:`participant_exchanges` instead.
    ``ports`` lists each region's field ports, which an exchange names like the
    ports of its coupled patches. ``couplings`` lists the loops outer to inner,
    each exchange in one; checked on load.
    ``commChannelTimeout`` is in seconds, ``0`` or ``null`` without end; unset, the
    regions on threads wait without end (:func:`comm_channel_timeout`). Without the file
    no region is coupled. A coupling of ``type: precice`` (:class:`PreciceCouplingConfig`)
    couples one region through preCICE instead, with no exchange here.

    Example::

        ports:
          fluid:
            - {name: T_out, field: T, patch: outlet}   # direction: out
        exchanges:
          - {name: wall, ports: {fluid: wall, solid: right}, mapping: nearest-neighbor}
          - {name: mean_T, ports: {fluid: T_out, controller: T_meas}, mapping: area-mean}
        couplings:
          - name: thermal
            scheme: serial
            exchanges:
              - {name: wall, acceleration: {type: aitken, relaxation: 0.5}}
            convergence:
              - {type: relative, data: T, limit: 1.0e-5}
            wraps:
              fluid: {operations: [solve_T]}
              solid: {operations: [solve_T]}

    One IQN-ILS over all exchanges of a loop, instead of one acceleration per exchange::

        couplings:
          - name: thermal
            exchanges: [wall, base]
            acceleration: {type: iqn-ils, data: [T]}
            convergence:
              - {type: relative, data: T, limit: 1.0e-7}

    A region as a preCICE participant, in a case of its own::

        couplings:
          - type: precice
            region: fluid
            participant: Fluid
            config: ../precice-config.xml
            meshes: {interface: Fluid-Mesh}       # port -> preCICE mesh
            wraps:
              fluid: {operations: [inner_loop]}
    """

    model_config = ConfigDict(extra="forbid")

    ports: dict[str, list[FieldPortConfig]] = Field(default_factory=dict)
    exchanges: list[ExchangeConfig] = Field(default_factory=list)
    couplings: list[CouplingEntryConfig] = Field(min_length=1)
    commChannelTimeout: Optional[float] = Field(default=DEFAULT_TIMEOUT, ge=0, allow_inf_nan=False)

    def coupling_exchanges(self) -> list[Exchange]:
        """The exchanges; a default name another exchange has is numbered (``a-b-2``)."""
        exchanges: list[Exchange] = []
        for config in self.exchanges:
            taken = [exchange.name for exchange in exchanges]
            name = config.name or _free("-".join(config.ports), taken)
            first, second = config.ports.items()
            exchanges.append(Exchange(name, (first, second), config.mapping))
        return exchanges

    def field_ports(self) -> dict[str, list[FieldPort]]:
        """Each region's field ports."""
        return {
            region: [port.field_port() for port in ports] for region, ports in self.ports.items()
        }

    def loops(self) -> list[CouplingLoop]:
        """The native coupling loops, outer to inner."""
        return [
            loop.coupling_loop() for loop in self.couplings if isinstance(loop, CouplingLoopConfig)
        ]

    def precice(self) -> Optional[PreciceCouplingConfig]:
        """The coupling through preCICE, ``None`` without one."""
        found = [entry for entry in self.couplings if isinstance(entry, PreciceCouplingConfig)]
        return found[0] if found else None

    def participant_exchanges(
        self, regions: Sequence[str], comm_channel: Optional[CommChannel]
    ) -> dict[str, ParticipantExchanges]:
        """Each region's coupling, as :func:`participant_exchanges` builds it from the file.

        The file was checked as it loaded; only that ``regions`` (the case's, in stepping
        order) hold every region an exchange or the preCICE coupling names is left to check.
        """
        exchanges = self.coupling_exchanges()
        check_regions(regions, exchanges)
        found = build_participant_exchanges(
            regions, exchanges, comm_channel, self.loops(), self.field_ports()
        )
        precice = self.precice()
        if precice is not None:
            if precice.region not in regions:
                raise ValueError(
                    f"preCICE coupling '{precice.name}' couples region {precice.region}, which "
                    f"is not in {list(regions)}"
                )
            found[precice.region] = precice.participant_exchanges()
        return found

    @model_validator(mode="after")
    def _check(self) -> "CouplingConfig":
        """Check the coupling as the file loads, on the regions its exchanges name."""
        exchanges = self.coupling_exchanges()
        regions = list(
            dict.fromkeys(region for exchange in exchanges for region, _patch in exchange.ends)
        )
        check_exchanges(regions, exchanges, self.loops(), self.field_ports())
        _check_precice(self.couplings, regions)
        return self


def _check_precice(couplings: Sequence[Any], native_regions: Sequence[str]) -> None:
    """Raise ``ValueError`` unless the file has at most one preCICE coupling, of its own region."""
    names = [entry.name for entry in couplings]
    precice = [entry for entry in couplings if isinstance(entry, PreciceCouplingConfig)]
    if len(precice) > 1:
        raise ValueError(
            f"the preCICE couplings {[entry.name for entry in precice]}: preCICE runs one "
            "participant per process, so a case couples one region through preCICE"
        )
    for entry in precice:
        if names.count(entry.name) > 1:
            raise ValueError(
                f"two coupling loops are named '{entry.name}'; a coupling loop's name is unique"
            )
        if entry.region in native_regions:
            raise ValueError(
                f"region {entry.region} couples natively and through preCICE "
                f"('{entry.name}'); a region couples through one of them"
            )


def _free(name: str, taken: list[str]) -> str:
    """``name``, numbered if ``taken`` has it."""
    free, number = name, 1
    while free in taken:
        number += 1
        free = f"{name}-{number}"
    return free


def comm_channel_timeout(default: Optional[float] = DEFAULT_TIMEOUT) -> Optional[float]:
    """Seconds a region waits for a message, the case's ``commChannelTimeout``; ``None``: no end.

    The case is the working directory's; without ``system/coupling.yaml`` or that
    entry, ``default``. In one process a deadlock is found exactly, so the regions on
    threads take ``default=None`` and wait without end unless the case sets one.

    Example::

        InProcessCommChannel(timeout=comm_channel_timeout(default=None))
    """
    if not CouplingConfig.get_default_path().exists():
        return default
    config = CouplingConfig.load()
    if "commChannelTimeout" not in config.model_fields_set:
        return default
    return config.commChannelTimeout or None
