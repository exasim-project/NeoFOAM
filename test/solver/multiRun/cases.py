# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The multiRun test cases: the YAML declarations of their regions, run by the test solvers.

Each case is a casebuild pipeline; a variant of it patches what it changes (:func:`loop`
changes the coupling loop). The ``*_COUPLING`` mappings are the cases' ``system/coupling.yaml``.
"""

import copy
from collections.abc import Mapping
from typing import Any

from neofoam.tooling.casebuild import Pipeline, empty, patch, write


def _case(files: Mapping[str, Mapping[str, Any]]) -> Pipeline:
    """A case of ``files``, each written whole."""
    pipeline = empty()
    for path, content in files.items():
        pipeline = pipeline | write(path, content)
    return pipeline


def _control(end_time: float, delta_t: float, **participants: str) -> dict[str, Any]:
    """A ``system/controlDict.yaml`` of the regions ``participants``, each with its solver."""
    return {"endTime": end_time, "deltaT": delta_t, "participants": participants}


def _relative(data: str, limit: float) -> dict[str, Any]:
    """A relative convergence measure on ``data``."""
    return {"type": "relative", "data": data, "limit": limit}


# Serial: the loop wraps each region's solve_x, so the time step stays outside it.
AFFINE_PAIR_COUPLING = {
    "exchanges": [{"ports": {"a": "interface", "b": "interface"}, "mapping": "nearest-neighbor"}],
    "couplings": [
        {
            "name": "coupling",
            "scheme": "serial",
            "maxIterations": 50,
            "exchanges": [{"name": "a-b", "acceleration": {"type": "constant", "relaxation": 1.0}}],
            "convergence": [_relative("x", 1.0e-6)],
            "wraps": {"a": {"operations": ["solve_x"]}, "b": {"operations": ["solve_x"]}},
        }
    ],
}

#: Two probes coupled to the fixed point of ``a = 1 + b``, ``b = 0.5 a``; two steps of 1.
AFFINE_PAIR = _case(
    {
        "system/controlDict.yaml": _control(2.0, 1.0, a="probe", b="probe"),
        "system/coupling.yaml": AFFINE_PAIR_COUPLING,
        "constant/a/probe.yaml": {"offset": 1.0, "gains": {"interface.x": 1.0}},
        "constant/b/probe.yaml": {"gains": {"interface.x": 0.5}},
    }
)

#: ``AFFINE_PAIR`` in the ``steady`` solver (no time loop: endTime and deltaT are only read
#: by multiRun's config); no time step, so the serial loop may wrap the whole outer loop.
STEADY_PAIR = _case(
    {
        "system/controlDict.yaml": _control(1.0, 1.0, a="steady", b="steady"),
        "system/coupling.yaml": {
            "exchanges": [{"ports": {"a": "interface", "b": "interface"}, "mapping": "identity"}],
            "couplings": [
                {
                    "name": "coupling",
                    "scheme": "serial",
                    "exchanges": ["a-b"],
                    "convergence": [_relative("x", 1.0e-6)],
                }
            ],
        },
        "constant/a/steady.yaml": {"offset": 1.0, "gains": {"interface.x": 1.0}},
        "constant/b/steady.yaml": {"gains": {"interface.x": 0.5}},
    }
)

COUPLED_SLABS_COUPLING = {
    "exchanges": [
        {
            "name": "interface",
            "ports": {"left": "right", "right": "left"},
            "mapping": "nearest-neighbor",
        }
    ],
    "couplings": [
        {
            "name": "coupling",
            "scheme": "parallel",
            "maxIterations": 100,
            "exchanges": [
                {"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.5}}
            ],
            "convergence": [_relative("T_sink", 1.0e-12), _relative("h", 1.0e-12)],
        }
    ],
}

#: Slab ``left`` (x in [0, 1], conductivity 1, 400 K at x = 0) and slab ``right`` (x in
#: [1, 2], conductivity 3, 300 K at x = 2), their patches at x = 1 ``coupledConduction``,
#: coupled parallel around the whole time step; two steps of 1e6.
COUPLED_SLABS = _case(
    {
        "system/controlDict.yaml": _control(2.0e6, 1.0e6, left="slab", right="slab"),
        "system/coupling.yaml": COUPLED_SLABS_COUPLING,
        "constant/left/slab.yaml": {"cells": 4, "length": 1.0, "diffusivity": 1.0},
        "constant/right/slab.yaml": {"cells": 4, "length": 1.0, "diffusivity": 3.0, "origin": 1.0},
        "0/left/T.yaml": {
            "internalField": 300.0,
            "left": 400.0,
            "right": {"type": "coupledConduction", "value": 300.0},
        },
        "0/right/T.yaml": {
            "internalField": 300.0,
            "left": {"type": "coupledConduction", "value": 300.0},
            "right": 300.0,
        },
    }
)

#: The steady profile of ``COUPLED_SLABS`` at the cell centres: linear in each slab, 325 K
#: at the interface.
COUPLED_SLABS_PROFILE = {
    "left": [390.625, 371.875, 353.125, 334.375],
    "right": [321.875, 315.625, 309.375, 303.125],
}

#: Two uncoupled slabs that differ in mesh, diffusivity and temperatures; ten steps of 0.1.
TWO_REGIONS = _case(
    {
        "system/controlDict.yaml": _control(1.0, 0.1, left="slab", right="slab"),
        "constant/left/slab.yaml": {"cells": 10, "length": 1.0, "diffusivity": 0.04},
        "constant/right/slab.yaml": {"cells": 5, "length": 0.5, "diffusivity": 0.02},
        "0/left/T.yaml": {"internalField": 300.0, "left": 400.0, "right": 300.0},
        "0/right/T.yaml": {"internalField": 350.0, "left": 320.0, "right": 280.0},
    }
)

# The chain a - b - c: the exchange a-b joins a.to_b and b.to_a, b-c b.to_c and c.to_b.
CHAIN_LOOPS_COUPLING = {
    "exchanges": [{"ports": {"a": "to_b", "b": "to_a"}}, {"ports": {"b": "to_c", "c": "to_b"}}],
    "couplings": [
        {
            "name": "outer",
            "scheme": "parallel",
            "maxIterations": 7,
            "exchanges": [{"name": "b-c", "acceleration": {"type": "aitken", "relaxation": 0.5}}],
            "convergence": [_relative("x", 1.0e-6), _relative("y", 1.0e-3)],
        },
        {
            "name": "inner",
            "scheme": "parallel",
            "exchanges": ["a-b"],
            "convergence": [_relative("x", 1.0e-8)],
            "wraps": {"b": {"operations": ["solve_x"]}},
        },
    ],
}

#: The chain a - b - c coupled in two loops, outer to inner; its coupling only.
CHAIN_LOOPS = _case({"system/coupling.yaml": CHAIN_LOOPS_COUPLING})

#: The serial loop fsi encloses cht, which couples its regions a and b as well; its coupling only.
SERIAL_ENCLOSES = _case(
    {
        "system/coupling.yaml": {
            "exchanges": [
                {"name": "fsi-ab", "ports": {"a": "to_b", "b": "to_a"}},
                {"name": "cht-ab", "ports": {"a": "wall", "b": "wall"}},
            ],
            "couplings": [
                {
                    "name": "fsi",
                    "scheme": "serial",
                    "exchanges": ["fsi-ab"],
                    "convergence": [_relative("x", 1.0e-6)],
                },
                {"name": "cht", "exchanges": ["cht-ab"], "convergence": [_relative("y", 1.0e-6)]},
            ],
        }
    }
)

PAIR_COUPLING = {
    "exchanges": [{"ports": {"a": "to_b", "b": "to_a"}}],
    "couplings": [
        {
            "name": "coupling",
            "scheme": "parallel",
            "exchanges": ["a-b"],
            "convergence": [_relative("x", 1.0e-6)],
        }
    ],
}

#: Two probes, ``x = 1 + x_b`` and ``x = 0.5 x_a``, coupled parallel; one step.
PAIR = _case(
    {
        "system/controlDict.yaml": _control(1.0, 1.0, a="probe", b="probe"),
        "system/coupling.yaml": PAIR_COUPLING,
        "constant/a/probe.yaml": {"field": "x", "offset": 1.0, "gains": {"to_b.x": 1.0}},
        "constant/b/probe.yaml": {"field": "x", "gains": {"to_a.x": 0.5}},
    }
)

#: Two exchanges that share region b: one coupling loop over a, b and c; ``x = 1 + x_b``,
#: ``x = 0.5 x_a + 0.25 x_c``, ``x = 1 + 0.5 x_b``.
CHAIN = _case(
    {
        "system/controlDict.yaml": _control(1.0, 1.0, a="probe", b="probe", c="probe"),
        "system/coupling.yaml": {
            "exchanges": [
                {"ports": {"a": "to_b", "b": "to_a"}},
                {"ports": {"b": "to_c", "c": "to_b"}},
            ],
            "couplings": [
                {
                    "name": "coupling",
                    "scheme": "parallel",
                    "exchanges": ["a-b", "b-c"],
                    "convergence": [_relative("x", 1.0e-6)],
                }
            ],
        },
        "constant/a/probe.yaml": {"field": "x", "offset": 1.0, "gains": {"to_b.x": 1.0}},
        "constant/b/probe.yaml": {"field": "x", "gains": {"to_a.x": 0.5, "to_c.x": 0.25}},
        "constant/c/probe.yaml": {"field": "x", "offset": 1.0, "gains": {"to_b.x": 0.5}},
    }
)

#: Two exchanges between a and b: patch p1 of a meets q1 of b, p2 meets q2;
#: ``x = 1 + 0.5 x_b(p1) + 0.5 x_b(p2)``, ``x = 0.25 x_a(q1) + 0.25 x_a(q2)``.
TWO_INTERFACES = _case(
    {
        "system/controlDict.yaml": _control(1.0, 1.0, a="probe", b="probe"),
        "system/coupling.yaml": {
            "exchanges": [{"ports": {"a": "p1", "b": "q1"}}, {"ports": {"a": "p2", "b": "q2"}}],
            "couplings": [
                {
                    "name": "coupling",
                    "scheme": "parallel",
                    "exchanges": ["a-b", "a-b-2"],
                    "convergence": [_relative("x", 1.0e-6)],
                }
            ],
        },
        "constant/a/probe.yaml": {"field": "x", "offset": 1.0, "gains": {"p1.x": 0.5, "p2.x": 0.5}},
        "constant/b/probe.yaml": {"field": "x", "gains": {"q1.x": 0.25, "q2.x": 0.25}},
    }
)

_LOOPS = {
    "affine_pair": AFFINE_PAIR_COUPLING,
    "coupled_slabs": COUPLED_SLABS_COUPLING,
    "pair": PAIR_COUPLING,
}


def loop(case: str, *removed: str, **changed: object) -> Pipeline:
    """The one coupling loop of ``case`` (``affine_pair``, ``coupled_slabs`` or ``pair``)
    without the entries ``removed``, ``changed`` set."""
    (entries,) = copy.deepcopy(_LOOPS[case]["couplings"])
    entries = {key: value for key, value in entries.items() if key not in removed} | changed
    return empty() | patch("system/coupling.yaml", couplings=[entries])


#: ``COUPLED_SLABS`` with a sensor: the field port ``T_cells`` reads slab ``left``'s ``T`` per
#: cell, ``volume-mean`` reduces it to one value on the Global port ``T_left`` of the probe
#: region ``meter``, which solves ``x = T_left``.
FIELD_PORTS = (
    loop(
        "coupled_slabs",
        exchanges=[
            {"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.5}},
            "sensor",
        ],
    )
    | patch(
        "system/coupling.yaml",
        ports={"left": [{"name": "T_cells", "field": "T"}]},
        exchanges=[
            {"name": "interface", "ports": {"left": "right", "right": "left"}},
            {
                "name": "sensor",
                "ports": {"left": "T_cells", "meter": "T_left"},
                "mapping": "volume-mean",
            },
        ],
    )
    | patch("system/controlDict.yaml", {"participants.meter": "probe"})
    | write("constant/meter/probe.yaml", {"values": {"T_left": "T"}, "gains": {"T_left.T": 1.0}})
)
