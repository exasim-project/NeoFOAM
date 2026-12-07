# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A coupling library in place of the native loop: :class:`CouplingBackend`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from neofoam.framework.context import Context
    from neofoam.framework.operations import IterativeOp

    from .coupled import CoupledPort
    from .exchanges import CouplingLoop, ParticipantExchanges
    from .iteration_state import IterationState
    from .location import Geometry


class CouplingBackend(Protocol):
    """Builds a region's coupling op and time-step agreement; the :class:`Participant` places them.

    A region whose :class:`ParticipantExchanges` has a backend couples through it
    (e.g. :class:`~neofoam.framework.coupling.precice.PreciceBackend`) instead of
    over a comm channel; its ports, the op's name and placement stay the native ones.
    A coupling's config builds it, one per region. Example::

        backend: CouplingBackend = PreciceBackend("Fluid", "precice-config.xml", meshes)
        op = backend.coupling_op(coupling, loop, ports, geometries, state)
    """

    def coupling_op(
        self,
        coupling: ParticipantExchanges,
        loop: CouplingLoop,
        ports: Sequence[CoupledPort],
        geometries: Mapping[str, Geometry],
        state: IterationState,
    ) -> IterativeOp:
        """The region's op of ``loop``, in place of the native coupling op."""
        ...

    def time_step(self, coupling: ParticipantExchanges) -> Callable[[Context], None]:
        """The region's time-step agreement, in place of the native one."""
        ...

    def finalize(self) -> None:
        """End the coupling at the region's end, so the partners do not wait; once."""
        ...
