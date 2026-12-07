# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Coupling of regions: each region runs its own solver, regions share only a comm channel.

A ``@coupled`` class declares what it sends and receives (``FaceData``,
``PointData``, ``CellData``, ``ValueData`` models); its owner binds it to a location
(``coupling(ctx).add(Patch("top"), bc)``), which is its port. An
:class:`Exchange` pairs what one port sends with what the other receives, its
mapping moves the data between their locations. The region's :class:`Participant`
model builds one coupling op per :class:`CouplingLoop`; a loop's leader (its last
region in stepping order) decides convergence and the final iteration.
"""

from .comm.channel import (
    CommChannel,
    CommChannelClosed,
    CommChannelError,
    CouplingDeadlock,
    CouplingTimeout,
)
from .comm.in_process import InProcessCommChannel
from .comm.mpi import MpiCommChannel, RegionComm
from .config import CouplingConfig, PreciceCouplingConfig, comm_channel_timeout
from .coupled import CoupledPort, coupled
from .data import Array, CellData, FaceData, PointData, ProbeData, Scalar, ValueData
from .exchanges import CouplingLoop, Exchange, ParticipantExchanges, participant_exchanges
from .field_port import FieldAccess, FieldPort
from .iteration_state import IterationState, StateSnapshot, register_state_handler
from .location import Cells, Geometry, Global, MeshGeometry, Patch, PatchPoints
from .loop._leader import CouplingNotConvergedWarning
from .model import Participant, coupling
from .run import run_participants
from .strategies.acceleration import (
    AitkenRelaxation,
    ConstantRelaxation,
    CouplingAcceleration,
    IQNILSAcceleration,
)
from .strategies.convergence import (
    AbsoluteConvergence,
    AbsoluteOrRelativeConvergence,
    CouplingConvergence,
    RelativeConvergence,
    ResidualRelativeConvergence,
    StreamChange,
)
from .strategies.mapping import (
    AreaIntegralMapping,
    AreaMeanMapping,
    BoundMapping,
    CouplingMapping,
    IdentityMapping,
    NearestNeighborMapping,
    ProbeMapping,
    RBFGlobalDirectMapping,
    RBFMapping,
    RBFPumDirectMapping,
    UniformMapping,
    VolumeIntegralMapping,
    VolumeMeanMapping,
)

__all__ = [
    "AbsoluteConvergence",
    "AbsoluteOrRelativeConvergence",
    "AitkenRelaxation",
    "AreaIntegralMapping",
    "AreaMeanMapping",
    "Array",
    "BoundMapping",
    "CellData",
    "Cells",
    "CommChannel",
    "CommChannelClosed",
    "CommChannelError",
    "ConstantRelaxation",
    "CoupledPort",
    "CouplingAcceleration",
    "CouplingConfig",
    "CouplingConvergence",
    "CouplingDeadlock",
    "CouplingLoop",
    "CouplingMapping",
    "CouplingNotConvergedWarning",
    "CouplingTimeout",
    "Exchange",
    "FaceData",
    "FieldAccess",
    "FieldPort",
    "Geometry",
    "Global",
    "IQNILSAcceleration",
    "IdentityMapping",
    "InProcessCommChannel",
    "IterationState",
    "MeshGeometry",
    "MpiCommChannel",
    "NearestNeighborMapping",
    "Participant",
    "ParticipantExchanges",
    "Patch",
    "PatchPoints",
    "PointData",
    "PreciceCouplingConfig",
    "ProbeData",
    "ProbeMapping",
    "RBFGlobalDirectMapping",
    "RBFMapping",
    "RBFPumDirectMapping",
    "RegionComm",
    "RelativeConvergence",
    "ResidualRelativeConvergence",
    "Scalar",
    "StateSnapshot",
    "StreamChange",
    "UniformMapping",
    "ValueData",
    "VolumeIntegralMapping",
    "VolumeMeanMapping",
    "comm_channel_timeout",
    "coupled",
    "coupling",
    "participant_exchanges",
    "register_state_handler",
    "run_participants",
]
