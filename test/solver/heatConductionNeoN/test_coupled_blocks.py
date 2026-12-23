# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Two solid blocks coupled Dirichlet-Neumann through non-matching faces (``multiRun``).

``COUPLED_BLOCKS``, the tutorial: ``left`` on [0, 1] (``k = 1``, 4 x 3 cells, 400 K at
x = 0, Neumann side) and ``right`` on [1, 2] (``k = 3``, 6 x 5 cells, 300 K at
x = 2, Dirichlet side), 3 against 5 interface faces mapped nearest-neighbor,
serial with Aitken around each ``solve_T``. A time step of 1e6 s is long
against the diffusion time, so each step is the steady profile: linear in each
block, the interface at ``k_l (400 - T_i) = k_r (T_i - 300)``, so 325 K. FV is
exact on a linear profile, so 1e-6 K covers the linear solver (1e-12) and the
coupling's convergence (relative 1e-10) with margin: ``T_TOL`` = 2.5e-9 of the peak
(under 1e-6 K on every peak here, 323 to 391 K). The interface temperature written with
``writePrecision`` 12 is within it too. The Neumann side's face values are the wall
temperature it sends, copied in memory: ``COPY_TOL`` = 3e-12 of 325 K (1e-9 K). The
interface face centres lie on x = 1, exact in binary up to round-off: ``POINT_TOL`` =
1e-12 of 1 m. The run is a process of its own (``_helpers.run``): Kokkos and
``Foam::Time`` are per process.
"""

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import COUPLED_BLOCKS

from neofoam.framework.coupling.strategies.mapping import nearest_neighbor
from neofoam.solver.regions import coupled_entries
from neofoam.tooling.casebuild import CaseDir
from solver.heatConductionNeoN._runs import Coupled, build_meshed, solve_coupled

T_INTERFACE = 325.0
# per cell in blockMesh order (x fastest): 400 - 75 x on left, 325 - 25 (x - 1) on right
STEADY_T = {
    "left": np.array([390.625, 371.875, 353.125, 334.375] * 3),
    "right": np.array(
        [
            322.916666666667,
            318.75,
            314.583333333333,
            310.416666666667,
            306.25,
            302.083333333333,
        ]
        * 5
    ),
}
#: Fractions of the peak (see the module docstring).
T_TOL = 2.5e-9
COPY_TOL = 3e-12
POINT_TOL = 1e-12


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    return build_meshed(
        COUPLED_BLOCKS, tmp_path_factory.mktemp("multiRun") / "case", "left", "right"
    )


@pytest.fixture(scope="module")
def blocks(case: CaseDir) -> Coupled:
    return run(case, solve_coupled)


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_blocks_reach_the_steady_profile(blocks: Coupled, region: str) -> None:
    T = blocks.regions[region].T

    assert_close(T, STEADY_T[region], T_TOL, f"coupledBlocks/{region} T")


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_blocks_interface_reaches_the_steady_wall_temperature(
    blocks: Coupled, region: str
) -> None:
    wall_T = blocks.regions[region].patches["interface"].wall_T

    assert_close(
        wall_T, np.full_like(wall_T, T_INTERFACE), T_TOL, f"coupledBlocks/{region} interface wall T"
    )


def test_coupled_blocks_sides_are_the_dirichlet_neumann_pair(blocks: Coupled) -> None:
    patches = {region: data.patches for region, data in blocks.regions.items()}

    assert [list(p) for p in patches.values()] == [["interface"], ["interface"]]
    assert patches["left"]["interface"].type == "CoupledHeatFlux"
    assert patches["right"]["interface"].type == "CoupledTemperature"


def test_coupled_blocks_interface_faces_do_not_match(blocks: Coupled) -> None:
    left = blocks.regions["left"].patches["interface"].points
    right = blocks.regions["right"].patches["interface"].points

    # face centres on x = 1; only y = 0.5 is shared
    assert left.shape == (3, 3) and right.shape == (5, 3)
    assert_close(left[:, 0], np.ones(3), POINT_TOL, "left interface x")
    assert_close(right[:, 0], np.ones(5), POINT_TOL, "right interface x")
    assert np.sum(np.isclose(left[:, None, 1], right[None, :, 1])) == 1


def test_coupled_blocks_interface_maps_nearest_neighbor(blocks: Coupled) -> None:
    left = blocks.regions["left"].patches["interface"].points
    right = blocks.regions["right"].patches["interface"].points

    assert nearest_neighbor(left, right).tolist() == [0, 0, 1, 2, 2]
    assert nearest_neighbor(right, left).tolist() == [0, 2, 4]


@pytest.mark.parametrize(("region", "faces"), [("left", 3), ("right", 5)])
def test_coupled_blocks_interface_has_a_wall_temperature_per_face(
    blocks: Coupled, region: str, faces: int
) -> None:
    assert len(blocks.regions[region].patches["interface"].wall_T) == faces


def test_coupled_blocks_neumann_side_holds_the_wall_temperature_it_sends(
    blocks: Coupled,
) -> None:
    left = blocks.regions["left"].patches["interface"]

    assert_close(left.face_T, left.wall_T, COPY_TOL, "left interface face T")


def test_coupled_blocks_neumann_side_writes_the_wall_temperature_it_sends(
    blocks: Coupled,
) -> None:
    left = blocks.regions["left"].patches["interface"]

    assert_close(left.written_T, left.wall_T, T_TOL, "left interface written T")


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_blocks_write_the_interface_temperature(blocks: Coupled, region: str) -> None:
    written = blocks.regions[region].patches["interface"].written_T

    assert_close(
        written, np.full_like(written, T_INTERFACE), T_TOL, f"coupledBlocks/{region} written T"
    )


@pytest.mark.parametrize("time", ["1e+06", "2e+06"])
@pytest.mark.parametrize(
    ("region", "condition"), [("left", "coupledHeatFlux"), ("right", "coupledTemperature")]
)
def test_coupled_blocks_written_temperature_restarts_coupled(
    case: CaseDir, blocks: Coupled, region: str, condition: str, time: str
) -> None:
    written = case.path / time / region / "T"

    # NeoN writes the calculated patch without its coupled entry; the writer adds it back
    assert coupled_entries(written, {condition: "calculated"}) == {"interface": condition}


@pytest.mark.parametrize("time", ["1e+06", "2e+06"])
def test_coupled_blocks_write_each_region_into_its_mesh_region_s_time_directory(
    case: CaseDir, blocks: Coupled, time: str
) -> None:
    written = case.path / time

    # OpenFOAM's multi-region layout: <time>/<region>/, nothing in <time>/ itself
    assert sorted(path.name for path in written.iterdir()) == ["left", "right"]
    assert [path.name for path in (written / "left").iterdir()] == ["T"]
    assert [path.name for path in (written / "right").iterdir()] == ["T"]


def test_coupled_blocks_aitken_converges_in_a_few_iterations(blocks: Coupled) -> None:
    # right steps last and leads; the final iteration included
    assert blocks.iterations == {"right": [5, 5]}
