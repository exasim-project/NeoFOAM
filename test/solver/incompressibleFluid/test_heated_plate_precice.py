# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The heated plate coupled through preCICE gives the native coupling's temperatures.

The heated plate case (``_heated_plate.CASE``: fluid ``incompressibleFluid``, plate
``heatConductionNeoN``, Dirichlet-Neumann, 3 time steps) runs twice: natively (``NATIVE``)
and as two preCICE participants (``cases/heatedPlatePrecice/precice-config.xml``), a
multiRun case per region with that region alone among its participants, both at once
(``_helpers.run_together``). Both loops are the same: serial, fluid first, Aitken 0.1 on
the plate's ``T``, relative change of ``T`` and ``q`` below 1e-8, nearest-neighbor
mapping. The native loop runs one more (final) iteration after it converged, preCICE
none, so the two differ by at most a last change: 1e-8 of the peak (~300 K), ``TOL``
(seen: 1.1e-8 K). Cells of a region are in blockMesh's order in both.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _helpers import Call, run, run_together

from neofoam.solver.multiRun import run as run_multi
from neofoam.tooling.casebuild import Pipeline, copy, empty, patch, write
from solver.incompressibleFluid._heated_plate import CASE, meshed

# without pyprecice, `precice` may import as test/framework/coupling/precice, a namespace package
if not hasattr(pytest.importorskip("precice"), "Participant"):
    pytest.skip("needs pyprecice", allow_module_level=True)

CONFIG = Path(__file__).parent / "cases" / "heatedPlatePrecice" / "precice-config.xml"
REGIONS = ("fluid", "solid")
TOL = 1e-8
#: the loop of each region: the fluid's PIMPLE loop, the plate's solve
WRAPS = {"fluid": {"operations": ["inner_loop"]}, "solid": {"operations": ["solve_T"]}}
#: the heated plate's loop converged to 1e-8 (up to 100 iterations), as preCICE's
NATIVE = CASE | write(
    "system/coupling.yaml",
    {
        "exchanges": [
            {
                "name": "interface",
                "ports": {"fluid": "interface", "solid": "top"},
                "mapping": "nearest-neighbor",
            }
        ],
        "couplings": [
            {
                "name": "cht",
                "scheme": "serial",
                "maxIterations": 100,
                "exchanges": [
                    {"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.1}}
                ],
                "convergence": [
                    {"type": "relative", "data": "T", "limit": 1.0e-8},
                    {"type": "relative", "data": "q", "limit": 1.0e-8},
                ],
                "wraps": WRAPS,
            }
        ],
    },
)
#: each region's preCICE participant and its interface patch
PARTICIPANTS = {"fluid": ("Fluid", "interface"), "solid": ("Solid", "top")}


def _participant(region: str) -> Pipeline:
    """The heated plate with ``region`` alone, coupled as its preCICE participant."""
    participant, patch_name = PARTICIPANTS[region]
    coupling = {
        "type": "precice",
        "region": region,
        "participant": participant,
        "config": "../precice-config.xml",
        "meshes": {patch_name: f"{participant}-Mesh"},
        "wraps": {region: WRAPS[region]},
    }
    others = [f"participants.{other}" for other in REGIONS if other != region]
    return (
        CASE
        | patch("system/controlDict.yaml", remove=others)
        | write("system/coupling.yaml", {"couplings": [coupling]})
    )


def _cell_T(ctx: Any) -> np.ndarray:
    """The region's cell temperatures, from NeoN's field or OpenFOAM's."""
    T = ctx.fields["T"]
    if "neon_runtime" in ctx.models:
        return np.asarray(T.internal_vector().copy_to_host()).copy()
    return np.asarray(T.internalField()).copy()


def run_cell_T() -> dict[str, dict[str, Any]]:
    """The multiRun case in the cwd: each region's cell ``T`` and end time."""
    regions = run_multi()
    return {name: {"T": _cell_T(ctx), "time": ctx.time.value} for name, ctx in regions.items()}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    root = tmp_path_factory.mktemp("heatedPlatePrecice")
    native = run(meshed(NATIVE, root / "native"), run_cell_T)
    # the participants' cases share the directory of precice-config.xml and preCICE's sockets
    (empty() | copy(CONFIG, "precice-config.xml")).build_at(root / "precice")
    calls = {
        region: Call(meshed(_participant(region), root / "precice" / region), run_cell_T)
        for region in REGIONS
    }
    precice = run_together(calls)
    return {"native": native, "precice": {region: precice[region][region] for region in REGIONS}}


@pytest.mark.parametrize("region", REGIONS)
def test_heated_plate_through_precice_gives_the_native_temperatures(
    runs: dict[str, dict[str, Any]], region: str
) -> None:
    native, precice = runs["native"][region], runs["precice"][region]

    assert precice["time"] == pytest.approx(0.03, rel=1e-12), f"{region}: end time"
    assert_close(precice["T"], native["T"], TOL, f"{region}: cell T")
