# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoN tables of a still, conducting air layer: wall heat flow, patch values, probes.

``STILL_AIR_LAYER`` (``test/_templates/neon_fluid.py``): ``incompressibleFluidNeoN`` with the
Boussinesq model on one column of 10 cells, 1 m high and 0.1 x 0.1 m in section, the floor
at 300 K, the ceiling at 310 K (warm above cold: stable, and one cell wide no flow can
develop). Two steps of 1e8 s, each long against the diffusion time ``L^2 Pr / nu`` = 700 s,
so the last is the steady linear profile, which FV reproduces exactly: 300.5 K + 1 K per
cell. ``TABLES``, a ``system/postProcess.yaml`` laid over it, declares a table of each NeoN
source:

* ``wallHeatFlux`` | ``surfIntegrate``: the heat flow into the air,
  ``rho cp nu/Pr dT/dy A`` = 1 x 1000 x 1e-3/0.7 x 10 x 0.01 W, in through the ceiling
  and out through the floor;
* ``patch`` | ``mean``: the ceiling's own value of ``T``; ``patch`` | ``area`` | ``sum``:
  its area;
* ``line`` (cloud) | ``rows``: ``T`` at two points, the value of the cell each lies in
  (a NeoN field is probed by cell, not interpolated: 307.5 at y = 0.71, where
  ``cellPoint`` would give 307.1), and a third point above the layer, which is dropped.

Tolerances, fractions of the expected value's peak: ``T`` is solved to 1e-12, which leaves
1.4e-10 K in the cells, so 1e-9 K, ``PROBE_TOL`` = 3e-12 of the 307.5 K peak of the probe
rows (their coordinates, under 1 m, are exact); the heat flux is the conductance times
0.5 K between the wall and its cell, so ``HEAT_TOL`` = 1e-8. The area and the wall value
are exact up to round-off: ``ROUND_OFF_TOL`` = 1e-14. The solver runs in a process of its
own (``_helpers.run``).
"""

import numpy as np
import pytest
from _compare import assert_close
from _helpers import Run, run
from _solver_cases import solve_neon_case
from _templates.neon_fluid import STILL_AIR_LAYER

from neofoam.tooling.casebuild import block_mesh, write


def _patch(patch: str) -> dict[str, str]:
    """The source of ``T`` on *patch*."""
    return {"type": "patch", "field": "T", "patch": patch}


#: The heat flow into the air through the ceiling and the floor, the ceiling's mean T and
#: area, and T probed at two points in the layer and one above it (outside the mesh).
TABLES = write(
    "system/postProcess.yaml",
    {
        "tables": [
            {
                "name": "heat_ceiling",
                "source": {"type": "wallHeatFlux", "patch": "ceiling"},
                "pipeline": [{"type": "surfIntegrate", "name": "heat_ceiling"}],
            },
            {
                "name": "heat_floor",
                "source": {"type": "wallHeatFlux", "patch": "floor"},
                "pipeline": [{"type": "surfIntegrate", "name": "heat_floor"}],
            },
            {
                "name": "T_ceiling",
                "source": _patch("ceiling"),
                "pipeline": [{"type": "mean", "name": "T_ceiling"}],
            },
            {
                "name": "area_ceiling",
                "source": _patch("ceiling"),
                "pipeline": [{"type": "area"}, {"type": "sum", "name": "area_ceiling"}],
            },
            {
                "name": "T_probes",
                "source": {
                    "type": "line",
                    "field": "T",
                    "set_type": "cloud",
                    "points": [[0.05, 0.25, 0.05], [0.05, 0.71, 0.05], [0.05, 2.0, 0.05]],
                },
                "pipeline": [{"type": "rows", "name": "T_probes"}],
            },
        ]
    },
)
HEAT_FLOW_W = 1000 * 1e-3 / 0.7 * 10 * 0.01
HEAT_FLOW = {"heat_ceiling": HEAT_FLOW_W, "heat_floor": -HEAT_FLOW_W}
#: Fractions of the expected value's peak (see the module docstring).
HEAT_TOL = 1e-8
PROBE_TOL = 3e-12
ROUND_OFF_TOL = 1e-14
T_CEILING = 310.0
AREA_CEILING = 0.01
# x, y, z, T of each probe inside the layer
PROBES = np.array([[0.05, 0.25, 0.05, 302.5], [0.05, 0.71, 0.05, 307.5]])


def _last_rows(layer: Run, name: str) -> np.ndarray:
    """The rows of the table's last time, without the time column."""
    columns = layer.table(name)
    time, *values = columns.values()
    return np.stack(values, axis=1)[time == time[-1]]


@pytest.fixture(scope="module")
def layer(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The solved layer."""
    case = (STILL_AIR_LAYER | TABLES | block_mesh()).build_at(
        tmp_path_factory.mktemp("stillAirLayer") / "case"
    )
    return run(case, solve_neon_case)


@pytest.mark.parametrize("name", list(HEAT_FLOW))
def test_wall_heat_flow_is_the_conducted_heat(layer: Run, name: str) -> None:
    assert_close(_last_rows(layer, name), np.array([[HEAT_FLOW[name]]]), HEAT_TOL, name)


def test_neon_patch_table_holds_the_wall_value(layer: Run) -> None:
    assert_close(
        _last_rows(layer, "T_ceiling"), np.array([[T_CEILING]]), ROUND_OFF_TOL, "ceiling T"
    )


def test_neon_patch_table_measures_the_face_areas(layer: Run) -> None:
    assert_close(
        _last_rows(layer, "area_ceiling"), np.array([[AREA_CEILING]]), ROUND_OFF_TOL, "ceiling area"
    )


def test_neon_probe_table_names_its_columns(layer: Run) -> None:
    assert list(layer.table("T_probes")) == ["time", "x", "y", "z", "T_probes"]


def test_neon_probe_takes_the_value_of_its_cell(layer: Run) -> None:
    assert_close(_last_rows(layer, "T_probes"), PROBES, PROBE_TOL, "T probes")
