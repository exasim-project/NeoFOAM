# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The preCICE backend without pyprecice: it says which extra it needs when it starts;
it finalizes its participant once; which preCICE mesh each entity of a port gets.

``sys.modules["precice"] = None`` makes the import fail as a missing pyprecice does; a
stand-in ``precice`` module with a recording ``Participant`` shows the backend's calls.
"""

import sys
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from neofoam.framework.coupling import Array, FaceData, Patch, PatchPoints, PointData
from neofoam.framework.coupling.coupled import CoupledPort
from neofoam.framework.coupling.data import Stream
from neofoam.framework.coupling.precice import PreciceBackend
from neofoam.framework.coupling.precice import backend as precice_backend
from neofoam.framework.coupling.precice.backend import port_meshes


def test_starting_without_pyprecice_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "precice", None)
    backend = PreciceBackend("A", "precice-config.xml", {"interface": "A-Mesh"})

    with pytest.raises(ImportError, match=r"needs pyprecice \(the extra neofoam\[precice\]"):
        backend.started()


class _Participant:
    """Stands in for ``precice.Participant``: no ports, no initial data; records finalize."""

    def __init__(self, *args: Any) -> None:
        self.finalized = 0

    def requires_initial_data(self) -> bool:
        return False

    def initialize(self) -> None:
        pass

    def finalize(self) -> None:
        self.finalized += 1


# the teardowns the backend registers to run as the process exits (not neofoam.lifecycle's)
_at_exit: list[Callable[[], None]] = []


def _register(name: str, init: Any = None, teardown: Any = None) -> None:
    _at_exit.append(teardown)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> PreciceBackend:
    """A backend whose stand-in participant started."""
    monkeypatch.setitem(sys.modules, "precice", SimpleNamespace(Participant=_Participant))
    _at_exit.clear()
    monkeypatch.setattr(precice_backend, "register", _register)
    backend = PreciceBackend("A", "precice-config.xml", {})
    backend.started()
    return backend


def test_finalize_finalizes_the_started_participant_once(started: PreciceBackend) -> None:
    participant = started.started()

    started.finalize()
    started.finalize()

    assert participant.finalized == 1


def test_a_started_participant_is_finalized_at_exit_without_the_solver_s_finalize(
    started: PreciceBackend,
) -> None:
    participant = started.started()

    # what the interpreter does as a failed run's process exits
    for function in _at_exit:
        function()

    assert participant.finalized == 1


def test_a_region_stepping_on_after_the_coupling_ended_is_told_so(
    started: PreciceBackend,
) -> None:
    started.finalize()

    with pytest.raises(RuntimeError, match=r"A: the coupling has ended \(its max-time\)"):
        started.started()


def test_finalize_of_a_backend_that_never_started_does_nothing() -> None:
    PreciceBackend("A", "precice-config.xml", {}).finalize()


class _F(FaceData):
    """Face data of a port."""

    F: Array


class _D(PointData):
    """Point data of a port."""

    D: Array


def _port(location: Any, *models: type) -> CoupledPort:
    """Region ``a``'s port ``interface`` at ``location``, sending ``models``."""
    return CoupledPort("a", "interface", location, tuple(Stream(m, print) for m in models), ())


@pytest.mark.parametrize(
    ("port", "meshes", "expected"),
    [
        (_port(Patch("interface"), _F), "A", {"face": "A"}),
        (_port(Patch("interface"), _D), "A", {"point": "A"}),
        (_port(PatchPoints("interface"), _D), "A", {"point": "A"}),
        (
            _port(Patch("interface"), _F, _D),
            {"face": "A-F", "point": "A-P"},
            {"face": "A-F", "point": "A-P"},
        ),
    ],
    ids=["faces", "patch-points", "points", "faces-and-points"],
)
def test_a_port_s_precice_meshes_are_one_per_entity_its_data_lives_on(
    port: CoupledPort, meshes: Any, expected: dict[str, str]
) -> None:
    assert port_meshes(port, meshes) == expected


@pytest.mark.parametrize(
    ("meshes", "message"),
    [
        ("A", r"face and point data, which need a preCICE mesh each"),
        ({"face": "A-F"}, r"exchanges point data, but its preCICE meshes"),
        ({"face": "A-F", "point": "A-P", "cell": "A-C"}, r"has no cell for a preCICE mesh"),
    ],
    ids=["one-name", "no-point-mesh", "unknown-entity"],
)
def test_port_meshes_refuses_meshes_that_miss_the_port_s_entities(
    meshes: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        port_meshes(_port(Patch("interface"), _F, _D), meshes)
