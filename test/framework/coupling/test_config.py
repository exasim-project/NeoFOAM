# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``system/coupling.yaml`` read into :class:`CouplingConfig`.

``MINIMAL`` sets only the required entries; an invalid file is it with one entry changed
(``TOP_LEVEL_CONVERGENCE``, the old shape, is a file of its own); a broken chain is multiRun's
``CHAIN_LOOPS`` with one entry changed. A test of what ``CouplingConfig.load`` reads builds
the case's file with casebuild.
"""

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from solver.multiRun.cases import (
    CHAIN,
    CHAIN_LOOPS,
    CHAIN_LOOPS_COUPLING,
    COUPLED_SLABS,
    FIELD_PORTS,
    SERIAL_ENCLOSES,
)

from neofoam.framework.coupling import (
    AitkenRelaxation,
    CouplingConfig,
    FieldPort,
    InProcessCommChannel,
    NearestNeighborMapping,
    comm_channel_timeout,
    participant_exchanges,
)
from neofoam.tooling.casebuild import Pipeline, empty, patch, write

_THERMAL = {"type": "relative", "data": "T", "limit": 1.0e-5}

MINIMAL = {
    "exchanges": [{"ports": {"solid": "interface", "fluid": "interface"}}],
    "couplings": [{"name": "thermal", "exchanges": ["solid-fluid"], "convergence": [_THERMAL]}],
}

# The top-level shape is gone: convergence belongs to a loop of couplings.
TOP_LEVEL_CONVERGENCE = {
    "exchanges": [{"ports": {"solid": "interface", "fluid": "interface"}}],
    "convergence": [_THERMAL],
}

# An inout field port cannot pair with an in port: inout pairs with inout only.
FIELD_PORT_DIRECTIONS = {
    "ports": {
        "plant": [{"name": "T_cells", "field": "T", "direction": "inout"}],
        "controller": [{"name": "T_in", "field": "T", "patch": "inlet", "direction": "in"}],
    },
    "exchanges": [
        {
            "name": "sensor",
            "ports": {"plant": "T_cells", "controller": "T_in"},
            "mapping": "identity",
        }
    ],
    "couplings": [{"name": "control", "exchanges": ["sensor"], "convergence": [_THERMAL]}],
}


def _load(case: Pipeline, tmp_path: Path) -> CouplingConfig:
    """The coupling of ``case``, built in ``tmp_path``."""
    return CouplingConfig.load(case_dir=case.build_at(tmp_path / "case").path)


def _coupling(data: dict[str, Any]) -> Pipeline:
    """A case of the coupling ``data`` alone."""
    return empty() | write("system/coupling.yaml", data)


def _chain() -> dict[str, Any]:
    return copy.deepcopy(CHAIN_LOOPS_COUPLING)


def _set(data: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """``data`` with the entry at ``path`` (``.``-separated keys and indices) set to ``value``."""
    *parents, last = path.split(".")
    target: Any = data
    for key in parents:
        target = target[int(key)] if isinstance(target, list) else target[key]
    if isinstance(target, list):
        target[int(last)] = value
    else:
        target[last] = value
    return data


def test_coupling_config_reads_every_entry(tmp_path: Path) -> None:
    config = _load(COUPLED_SLABS, tmp_path)

    assert config.model_dump() == {
        "ports": {},
        "exchanges": [
            {
                "name": "interface",
                "ports": {"left": "right", "right": "left"},
                "mapping": {"type": "nearest-neighbor"},
            }
        ],
        "couplings": [
            {
                "name": "coupling",
                "scheme": "parallel",
                "maxIterations": 100,
                "exchanges": [
                    {
                        "name": "interface",
                        "acceleration": {
                            "type": "aitken",
                            "relaxation": 0.5,
                            "max_relaxation": None,
                        },
                    }
                ],
                "acceleration": None,
                "convergence": [
                    {"data": "T_sink", "type": "relative", "limit": 1e-12},
                    {"data": "h", "type": "relative", "limit": 1e-12},
                ],
                "wraps": {},
            }
        ],
        "commChannelTimeout": 600.0,
    }


def test_coupling_config_defaults_the_optional_entries(tmp_path: Path) -> None:
    config = _load(_coupling(MINIMAL), tmp_path)

    assert config.model_dump() == {
        "ports": {},
        "exchanges": [
            {
                "name": None,
                "ports": {"solid": "interface", "fluid": "interface"},
                "mapping": {"type": "nearest-neighbor"},
            }
        ],
        "couplings": [
            {
                "name": "thermal",
                "scheme": "serial",
                "maxIterations": 100,
                "exchanges": [{"name": "solid-fluid", "acceleration": None}],
                "acceleration": None,
                "convergence": [{"data": "T", "type": "relative", "limit": 1e-5}],
                "wraps": {},
            }
        ],
        "commChannelTimeout": 600.0,
    }


def test_coupling_config_reads_a_list_of_exchanges(tmp_path: Path) -> None:
    config = _load(CHAIN, tmp_path)

    assert [(e.name, e.ports, type(e.mapping)) for e in config.exchanges] == [
        (None, {"a": "to_b", "b": "to_a"}, NearestNeighborMapping),
        (None, {"b": "to_c", "c": "to_b"}, NearestNeighborMapping),
    ]


def _minimal(path: str, value: Any) -> dict[str, Any]:
    """``MINIMAL`` with the entry at ``path`` set to ``value``."""
    return _set(copy.deepcopy(MINIMAL), path, value)


def _exchange(acceleration: dict[str, Any]) -> dict[str, Any]:
    """The minimal loop's exchange with ``acceleration``."""
    return {"name": "solid-fluid", "acceleration": acceleration}


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (
            _minimal("couplings.0.scheme", "implicit"),
            r"couplings.0.scheme\n.*Input should be 'serial' or 'parallel'",
        ),
        (
            _minimal("exchanges.0.mapping", "nearest-projection"),
            r"exchanges.0.mapping.mapping\n.*Input tag 'nearest-projection' .* expected tags: "
            r"'identity', 'nearest-neighbor'",
        ),
        (
            _minimal("couplings.0.exchanges.0", _exchange({"type": "anderson"})),
            r"acceleration.acceleration\n.*Input tag 'anderson' .* expected tags: 'constant', "
            r"'aitken'",
        ),
        (
            _minimal("couplings.0.exchanges.0", _exchange({"type": "aitken", "relax": 0.5})),
            r"acceleration.aitken.relaxation\n.*Field required.*\n.*\n.*acceleration.aitken."
            r"relax\n.*Extra inputs",
        ),
        (
            _minimal("couplings.0.exchanges.0", _exchange({"type": "constant", "relaxation": 1.5})),
            r"acceleration.constant.relaxation\n.*less than or equal to 1",
        ),
        (
            _minimal(
                "couplings.0.convergence.0", {"type": "relative-change", "data": "T", "limit": 1.0}
            ),
            r"convergence.0.convergence\n.*Input tag 'relative-change' .* 'relative'",
        ),
        (
            _minimal("couplings.0.convergence.0", {"type": "relative", "data": "T", "lmit": 1e-5}),
            r"convergence.relative.limit\n.*Field required.*\n.*\n.*convergence.relative."
            r"lmit\n.*Extra inputs",
        ),
        (_minimal("couplings.0.convergence", []), r"couplings.0.convergence\n.*at least 1 item"),
        (
            _minimal("exchanges.0.ports", {"solid": "interface", "fluid": "interface", "air": "x"}),
            r"exchanges.0.ports\n.*at most 2 items",
        ),
        (
            TOP_LEVEL_CONVERGENCE,
            r"couplings\n.*Field required.*\n.*\nconvergence\n.*Extra",
        ),
        (
            _minimal("exchanges.0", {"sides": {"solid": "interface", "fluid": "interface"}}),
            r"exchanges.0.ports\n.*Field required.*\n.*\nexchanges.0.sides\n.*Extra",
        ),
    ],
    ids=[
        "unknown-scheme",
        "unknown-mapping",
        "unknown-acceleration",
        "acceleration-option-typo",
        "relaxation-above-one",
        "unknown-convergence",
        "convergence-option-typo",
        "no-convergence",
        "three-regions",
        "top-level-convergence",
        "removed-sides-key",
    ],
)
def test_coupling_config_rejects_an_invalid_file(data: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        CouplingConfig.model_validate(data)


def test_coupling_config_gives_every_loop_an_acceleration_of_its_own(tmp_path: Path) -> None:
    config = _load(CHAIN_LOOPS, tmp_path)

    first, second = config.loops()[0], config.loops()[0]

    assert first.acceleration["b-c"] is not second.acceleration["b-c"]


def test_coupling_config_gives_a_loop_one_acceleration_of_all_its_exchanges() -> None:
    data = _chain()
    data["couplings"][1]["acceleration"] = {"type": "aitken", "relaxation": 0.5}
    config = CouplingConfig.model_validate(data)

    first, second = config.loops()[1], config.loops()[1]

    assert isinstance(first.joint_acceleration, AitkenRelaxation) and first.acceleration == {}
    assert first.joint_acceleration is not second.joint_acceleration


def test_a_loop_without_a_scheme_is_serial() -> None:
    data = _chain()
    del data["couplings"][1]["scheme"]

    loops = CouplingConfig.model_validate(data).loops()

    assert [(loop.name, loop.scheme) for loop in loops] == [
        ("outer", "parallel"),
        ("inner", "serial"),
    ]


def test_a_serial_loop_may_enclose_a_chained_loop() -> None:
    """outer couples b and c, inner a and b: they share b only."""
    data = _chain()
    data["couplings"][0]["scheme"] = "serial"

    loops = CouplingConfig.model_validate(data).loops()

    assert [loop.scheme for loop in loops] == ["serial", "parallel"]


def test_a_serial_loop_enclosing_a_loop_of_two_of_its_regions_raises_as_the_file_loads(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValidationError,
        match=r"coupling 'fsi' is serial but encloses 'cht', which couples \['a', 'b'\] as "
        r"well; .* make 'fsi' parallel",
    ):
        _load(SERIAL_ENCLOSES, tmp_path)


def _broken(path: str, value: Any) -> dict[str, Any]:
    """The chain with the entry at ``path`` set to ``value``."""
    return _set(_chain(), path, value)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_broken("couplings.1.name", "outer"), "two coupling loops are named 'outer'"),
        (
            _broken("couplings.1.exchanges", ["a-b", "b-c"]),
            "exchange 'b-c' is in the coupling loops 'outer' and 'inner'",
        ),
        (_broken("couplings.1.exchanges", ["b-c-2"]), "names the exchange 'b-c-2', which does not"),
        (
            _broken("couplings", _chain()["couplings"][:1]),
            r"the exchanges \['a-b'\] are in no coupling loop",
        ),
        (
            _broken("exchanges.1", {"name": "a-b", "ports": {"b": "to_c", "c": "to_b"}}),
            "two exchanges are named 'a-b'",
        ),
        (
            _broken("exchanges.1", {"name": "b-c", "ports": {"a": "to_b", "c": "to_b"}}),
            r"a.to_b is in the exchanges 'a-b' and 'b-c'; a coupled port is in one exchange",
        ),
        (_broken("couplings.0.maxIteration", 5), r"couplings.0.maxIteration\n.*Extra inputs"),
        (
            _broken(
                "couplings.0.exchanges.0.acceleration", {"type": "iqn-imvj", "relaxation": 0.5}
            ),
            r"couplings.0.exchanges.0.acceleration.acceleration\n.*Input tag 'iqn-imvj' .* "
            r"expected tags: 'constant', 'aitken'",
        ),
        (
            _broken("couplings.0.acceleration", {"type": "aitken", "relaxation": 0.5}),
            r"loop 'outer' accelerates its exchanges \['b-c'\] and all of them jointly",
        ),
        (
            _broken("couplings.1.wraps.b.operation", ["solve_x"]),
            r"couplings.1.wraps.b.operation\n.*Extra inputs",
        ),
        (
            _broken("couplings.1.wraps.b.downstream", False),
            r"couplings.1.wraps.b.downstream\n.*Extra inputs",
        ),
        (
            _broken("couplings.1.wraps", {"c": {"operations": ["solve_x"]}}),
            r"loop 'inner' places its op in the regions \['c'\], which it does not couple",
        ),
        (_broken("maxIterations", 5), r"maxIterations\n.*Extra inputs"),
        (_broken("coupling", []), r"coupling\n.*Extra inputs"),
    ],
    ids=[
        "duplicate-loop-name",
        "exchange-in-two-loops",
        "unknown-exchange",
        "exchange-in-no-loop",
        "duplicate-exchange-name",
        "patch-in-two-exchanges",
        "typo-in-a-loop",
        "unknown-acceleration",
        "joint-and-per-exchange-acceleration",
        "typo-in-wraps",
        "downstream-in-wraps",
        "wraps-a-region-of-another-loop",
        "top-level-maxIterations",
        "typo-at-the-top",
    ],
)
def test_coupling_config_rejects_a_broken_chain(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        CouplingConfig.model_validate(data)


@pytest.mark.parametrize("seconds", [-1, float("inf")])
def test_coupling_config_rejects_a_broken_comm_channel_timeout(seconds: float) -> None:
    with pytest.raises(ValidationError, match="commChannelTimeout"):
        CouplingConfig.model_validate({**_chain(), "commChannelTimeout": seconds})


def test_coupling_config_reads_the_field_ports(tmp_path: Path) -> None:
    config = _load(COUPLED_SLABS | FIELD_PORTS, tmp_path)

    assert config.field_ports() == {"left": [FieldPort("T_cells", "T")]}
    assert [(e.name, e.ports) for e in config.exchanges] == [
        ("interface", {"left": "right", "right": "left"}),
        ("sensor", {"left": "T_cells", "meter": "T_left"}),
    ]


def test_coupling_config_checks_the_directions_of_its_field_ports(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="exchange 'sensor': T_cells is inout and T_in is"):
        _load(_coupling(FIELD_PORT_DIRECTIONS), tmp_path)


def test_the_config_gives_each_region_its_coupling_as_participant_exchanges_does(
    tmp_path: Path,
) -> None:
    config = _load(CHAIN_LOOPS, tmp_path)
    comm_channel = InProcessCommChannel()
    args = (config.coupling_exchanges(), comm_channel, config.loops(), config.field_ports())

    assert config.participant_exchanges(["a", "b", "c"], comm_channel) == participant_exchanges(
        ["a", "b", "c"], *args
    )


def test_the_config_s_coupling_of_regions_the_case_does_not_run_raises(tmp_path: Path) -> None:
    config = _load(CHAIN_LOOPS, tmp_path)

    with pytest.raises(
        ValueError, match=r"couple the regions \['c'\], which are not in \['a', 'b'\]"
    ):
        config.participant_exchanges(["a", "b"], InProcessCommChannel())


def _case_with_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: Any) -> None:
    """Work in a copy of the chain, its ``commChannelTimeout`` set to ``seconds``.

    ``"none"``: no case file; ``"default"``: the file as it is.
    """
    cases = {"none": empty(), "default": CHAIN_LOOPS}
    case = cases.get(
        seconds, CHAIN_LOOPS | patch("system/coupling.yaml", commChannelTimeout=seconds)
    )
    monkeypatch.chdir(case.build_at(tmp_path / "case").path)


@pytest.mark.parametrize(
    ("seconds", "timeout"),
    [("none", 600.0), ("default", 600.0), (5, 5.0), (0, None), (None, None)],
    ids=["no-file", "default", "seconds", "zero", "null"],
)
def test_the_comm_channel_timeout_is_the_file_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: Any, timeout: Any
) -> None:
    _case_with_timeout(tmp_path, monkeypatch, seconds)

    assert comm_channel_timeout() == timeout


@pytest.mark.parametrize(
    ("seconds", "timeout"),
    [("none", None), ("default", None), (5, 5.0), (0, None)],
    ids=["no-file", "unset", "seconds", "zero"],
)
def test_the_comm_channel_timeout_is_the_default_without_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: Any, timeout: Any
) -> None:
    _case_with_timeout(tmp_path, monkeypatch, seconds)

    assert comm_channel_timeout(default=None) == timeout
