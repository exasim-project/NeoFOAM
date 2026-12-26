# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun under ``mpirun``: each region on processes of its own gives its run on threads.

The regions are ``heatConductionNeoN``'s ``coupledBlocks`` (4 x 3 and 6 x 5 cells),
decomposed along y so the interface spans every process of a region; ``UNCOUPLED`` drops
the coupling. Each run is ``_on_processes.run_case`` under ``_helpers.run``: without ``np``
multiRun runs the regions on threads, with ``np`` one process per rank. Cells are matched
by centre. Tolerances, fractions of the expected peak: OpenFOAM's explicit diffusion
differs by round-off only (``FOAM_TOL``); NeoN and the coupled interface by the PCG
tolerance 1e-12 of ``T`` amplified over the coupling iterations (``NEON_TOL``); the
centres and face points are the same blockMesh points (``POINTS_TOL``).
"""

import re
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.heat import COUPLED_BLOCKS
from _templates.regions import decompose

from neofoam.fields.bc import CalculatedBC
from neofoam.tooling.casebuild import CaseDir, Pipeline, copy, empty, field, patch, write
from solver.multiRun._on_processes import Cells, run_case

pytest.importorskip("mpi4py", reason="needs mpi4py (the extra neofoam[mpi])")

BLOCKS = Path(__file__).parents[3] / "tutorials" / "heatConductionNeoN" / "coupledBlocks"
# s: a run that hangs fails at this timeout (a passing one takes a few seconds)
HANG_TIMEOUT = 60
# K: the initial T of both regions
INITIAL_T = 350.0
# the time steps of UNCOUPLED (endTime 5, deltaT 1) and COUPLED_BLOCKS (2e6, 1e6)
STEPS = {"uncoupled": 5, "coupled": 2}
FOAM_TOL = 1e-12
NEON_TOL = 1e-9
POINTS_TOL = 1e-12

#: coupledBlocks' regions without its coupling.yaml, their interfaces fixed: five steps of 1 s
UNCOUPLED = (
    empty()
    | copy(BLOCKS / "constant", "constant")
    | copy(BLOCKS / "0", "0")
    | copy(BLOCKS / "system" / "controlDict", "system/controlDict")
    | copy(BLOCKS / "system" / "left", "system/left")
    | copy(BLOCKS / "system" / "right", "system/right")
    | write("system/controlDict.yaml", {"endTime": 5.0, "deltaT": 1.0})
    | field("left/T", bc={"interface": CalculatedBC(value=INITIAL_T)})
    | field("right/T", bc={"interface": CalculatedBC(value=INITIAL_T)})
)
#: a numpy slab, a region that is no OpenFOAM case (no system/solid/fvSchemes)
SLAB = (
    empty()
    | write("constant/solid/slab.yaml", {"cells": 10, "length": 1.0, "diffusivity": 0.04})
    | write("0/solid/T.yaml", {"internalField": 300.0, "left": 400.0, "right": 300.0})
)


def _foam(processes: int) -> dict[str, Any]:
    """A foamDiffusion region's entry."""
    return {"solver": "foamDiffusion", "processes": processes}


def _neon(processes: int) -> dict[str, Any]:
    """A heatConductionNeoN region's entry."""
    return {"solver": "heatConductionNeoN", "processes": processes}


def _meshed(base: Pipeline, regions: dict[str, Any], path: Path) -> CaseDir:
    """``base`` running ``regions``, each OpenFOAM region blockMeshed and decomposed."""
    pipeline = base | patch("system/controlDict.yaml", participants=regions)
    foam = [region for region, entry in regions.items() if entry["solver"] != "slab"]
    for region in foam:
        pipeline = pipeline | decompose(region, regions[region]["processes"])
    case = pipeline.build_at(path)
    for region in foam:
        run(case, tool("blockMesh", "-region", region))
        run(case, tool("decomposePar", "-region", region))
    return case


def _on_threads(base: Pipeline, regions: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """``base`` with every region on one process: multiRun runs it on threads."""
    # without a launcher multiRun refuses a region on several processes
    single = {region: {**entry, "processes": 1} for region, entry in regions.items()}
    return _merged([run(_meshed(base, single, tmp_path / "threads"), run_case)])


def _by_point(points: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``points`` and their ``values`` sorted by point, independent of the decomposition."""
    order = np.lexsort(points.round(9).T[::-1])
    return points[order], values[order]


def _merged(ranks: list[dict[str, Cells]]) -> dict[str, dict[str, Any]]:
    """Each region's ``T`` by centre, its time index per process and its ports by point."""
    regions = {}
    for region in sorted({region for rank in ranks for region in rank}):
        parts = [rank[region] for rank in ranks if region in rank]
        centres, T = _by_point(
            np.concatenate([part.centres for part in parts]),
            np.concatenate([part.T for part in parts]),
        )
        ports = {}
        for label in parts[0].ports:
            points = np.concatenate([part.ports[label]["points"] for part in parts])
            ports[label] = {
                name: _by_point(points, np.concatenate([part.ports[label][name] for part in parts]))
                for name in parts[0].ports[label]
                if name != "points"
            }
        regions[region] = {
            "centres": centres,
            "T": T,
            "index": [part.index for part in parts],
            "ports": ports,
        }
    return regions


def _assert_matches(
    mpi: dict[str, Any], threads: dict[str, Any], layout: dict[str, int], tol: float, steps: int
) -> None:
    """Each region of ``layout`` on processes ran ``steps`` and gives ``T`` as on threads."""
    assert sorted(mpi) == sorted(layout)
    for region, processes in layout.items():
        case = f"{region} on {processes} processes"
        assert threads[region]["index"] == [steps], case
        assert mpi[region]["index"] == [steps] * processes, case
        assert_close(mpi[region]["centres"], threads[region]["centres"], POINTS_TOL, case)
        assert_close(mpi[region]["T"], threads[region]["T"], tol, case)
        assert np.abs(mpi[region]["T"] - INITIAL_T).max() > 1.0, f"{case}: T did not change"


def _failure(case: CaseDir, np: int, **kwargs: Any) -> str:
    """The log of ``run_case`` on ``np`` processes, which must fail, whitespace collapsed."""
    with pytest.raises(pytest.fail.Exception):
        run(case, run_case, np=np, timeout=HANG_TIMEOUT, **kwargs)
    return re.sub(r"\s+", " ", (case.path / "log.run_case").read_text())


@pytest.mark.parametrize(
    ("entry", "left", "right", "tol"),
    [
        (_foam, 1, 1, FOAM_TOL),
        (_foam, 1, 2, FOAM_TOL),
        (_foam, 2, 2, FOAM_TOL),
        (_neon, 1, 2, NEON_TOL),
        (_neon, 2, 2, NEON_TOL),
    ],
    ids=["1+1", "1+2", "2+2", "neon-1+2", "neon-2+2"],
)
def test_regions_on_processes_match_their_run_on_threads(
    tmp_path: Path, entry: Callable[[int], dict[str, Any]], left: int, right: int, tol: float
) -> None:
    regions = {"left": entry(left), "right": entry(right)}
    threads = _on_threads(UNCOUPLED, regions, tmp_path)
    case = _meshed(UNCOUPLED, regions, tmp_path / "case")

    mpi = _merged(run(case, run_case, np=left + right))

    _assert_matches(mpi, threads, {"left": left, "right": right}, tol, STEPS["uncoupled"])


@pytest.mark.parametrize(("left", "right"), [(1, 1), (1, 2), (2, 2)], ids=["1+1", "1+2", "2+2"])
def test_coupled_regions_on_processes_match_their_run_on_threads(
    tmp_path: Path, left: int, right: int
) -> None:
    regions = {"left": _neon(left), "right": _neon(right)}
    threads = _on_threads(COUPLED_BLOCKS, regions, tmp_path)
    case = _meshed(COUPLED_BLOCKS, regions, tmp_path / "case")

    mpi = _merged(run(case, run_case, np=left + right))

    _assert_matches(mpi, threads, {"left": left, "right": right}, NEON_TOL, STEPS["coupled"])
    # left's wall temperature and right's heat flux into it: 3 and 5 faces split along y
    for region, label, name, faces in (
        ("left", "left.interface", "T", 3),
        ("right", "right.interface", "q", 5),
    ):
        points, there = mpi[region]["ports"][label][name]
        expected_points, here = threads[region]["ports"][label][name]
        case_name = f"{label} {name}, {left}+{right} processes"
        assert len(there) == faces, case_name
        assert_close(points, expected_points, POINTS_TOL, case_name)
        assert_close(there, here, NEON_TOL, case_name)


def test_run_refuses_the_wrong_number_of_processes(tmp_path: Path) -> None:
    case = _meshed(UNCOUPLED, {"left": _foam(2), "right": _foam(2)}, tmp_path / "case")

    message = _failure(case, 3)

    assert (
        "the case was started on 3 MPI processes, but the regions of system/controlDict.yaml "
        "run on 2 (left) + 2 (right) = 4; start it with mpirun -np 4"
    ) in message


@pytest.mark.parametrize(
    ("left", "region", "message"),
    [
        (2, "right", "region right runs on 2 processes, but its mesh lacks processor0, processor1"),
        (1, "left", "region left runs on 1 process, but its mesh lacks processor0"),
    ],
    ids=["several", "one"],
)
def test_run_refuses_a_region_that_is_not_decomposed(
    tmp_path: Path, left: int, region: str, message: str
) -> None:
    case = _meshed(UNCOUPLED, {"left": _foam(left), "right": _foam(2)}, tmp_path / "case")
    for mesh in case.path.glob(f"processor*/constant/{region}"):
        shutil.rmtree(mesh)

    assert message in _failure(case, left + 2)


def test_run_aborts_every_process_when_a_coupled_follower_fails(tmp_path: Path) -> None:
    case = _meshed(COUPLED_BLOCKS, {"left": _neon(2), "right": _neon(2)}, tmp_path / "case")

    # rank 3 is right's second process; left's root waits for right's
    message = _failure(case, 4, fail_coupled=("right", 3))

    assert "region right (rank 1 of 2) failed" in message
    assert "RuntimeError: region right fails on rank 3 as asked" in message


def test_run_aborts_every_process_when_one_region_fails(tmp_path: Path) -> None:
    case = _meshed(UNCOUPLED, {"left": _foam(2), "right": _foam(2)}, tmp_path / "case")

    message = _failure(case, 4, fail="right")

    assert re.search(r"region right \(rank [01] of 2\) failed", message)
    assert "RuntimeError: foamDiffusion: region right fails as asked" in message


def test_run_aborts_every_process_when_a_region_cannot_open_its_log(tmp_path: Path) -> None:
    # the log is set up before the region runs: left finishes and waits for right
    case = _meshed(UNCOUPLED, {"left": _foam(1), "right": _foam(1)}, tmp_path / "case")
    (case.path / "log.right").mkdir()

    message = _failure(case, 2)

    assert "region right (rank 0 of 1) failed" in message
    assert "IsADirectoryError" in message


def test_run_warns_about_a_region_that_wrote_no_vtkhdf(tmp_path: Path) -> None:
    # foamDiffusion writes no VTKHDF files, heatConductionNeoN does
    vtkhdf = UNCOUPLED | patch("system/controlDict.yaml", vtkhdf={})
    case = _meshed(vtkhdf, {"left": _neon(1), "right": _foam(1)}, tmp_path / "case")

    run(case, run_case, np=2)

    assert (
        "vtkhdf: the regions ['right'] wrote no VTKHDF files"
        in (case.path / "log.run_case").read_text()
    )


def test_a_region_that_is_no_OpenFOAM_case_runs_beside_a_decomposed_one(tmp_path: Path) -> None:
    # regression: OpenFOAM's -world split is collective over every process;
    # the slab region built no argList and left's waited for it
    regions = {"left": _foam(2), "solid": {"solver": "slab", "processes": 1}}
    case = _meshed(UNCOUPLED | SLAB, regions, tmp_path / "case")

    mpi = _merged(run(case, run_case, np=3, timeout=HANG_TIMEOUT))

    assert mpi["left"]["index"] == [STEPS["uncoupled"]] * 2
    assert mpi["solid"]["index"] == [STEPS["uncoupled"]]
    assert np.abs(mpi["solid"]["T"] - 300.0).max() > 1.0, "the slab's T did not change"


def test_a_repeated_pass_restores_a_decomposed_mesh_collectively(tmp_path: Path) -> None:
    # regression: the root restored the iteration state before it broadcast
    # the decision; movePoints (collective over left's two processes) met the follower
    # still waiting in that broadcast
    regions = {"left": _neon(2), "right": _neon(1)}
    threads = _on_threads(COUPLED_BLOCKS, regions, tmp_path)
    case = _meshed(COUPLED_BLOCKS, regions, tmp_path / "case")

    ranks = run(case, run_case, np=3, timeout=HANG_TIMEOUT, collective_restore=True)

    _assert_matches(_merged(ranks), threads, {"left": 2, "right": 1}, NEON_TOL, STEPS["coupled"])
