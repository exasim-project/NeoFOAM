# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN on 2 and 4 ranks against native ``interFoam -parallel``, per executor.

**Oracle.** The same decomposed case run by ``interFoam -parallel`` and by
``incompressibleVoFNeoN -parallel``, both reconstructed, compared by relL2 per write time as in
the serial comparisons. A serial run sees no processor face: the halo exchanges of the VoF
kernels and of MULES (extrema and the lambda sync), the processor-face flux of the pressure
equation and the closed-domain pressure reference (``pRefPoint`` may lie on any rank) run
together, over many steps, only here (``test/algorithms/vof`` checks the kernels one by one).

**Cases.** ``test_damBreak_adaptive_time_step``'s case (``commonBCs``, interFoam's adaptive
step to ``t = 0.1``) for the open domain and the Courant reductions, and both closed tanks of
``test_closedTank_frame_acceleration`` (``frame`` against interFoam's ``tiltedG``) for the
pressure reference, ``closedTankSkewed`` with the non-orthogonal correction on the processor
faces. The ``simple`` decompositions put the interface on every rank at some write time, so
every rank runs the interface kernels next to its processor faces: on 2 ranks damBreak is cut
in y through the column, the tanks in z along the undisturbed free surface; on 4 ranks the
tanks are cut in x across the free surface, damBreak along x - y (``simple`` rotated by
-45 deg about z), whose staircase cuts cross the collapsing column's surface from its top to
its front. Axis-aligned quarters do not: by ``t = 0.1`` the front stops short of x = 0.29 and
the water stays below y = 0.29.

**Ceilings** are 3x the largest relL2 measured over the write times, ranks and executors
(the executors agree to every digit). The tanks' equal the serial ceilings; damBreak's
alpha.water is 4x its serial one, set by the diagonal 4-rank cut, on which interFoam
``-parallel`` itself differs from serial interFoam by 1.1e-5. A rank-local pressure
reference leaves the p_rgh solve unpinned on the other ranks (p_rgh 1e-2 off, or no run
within mpirun's timeout); a missing processor-face flux correction stops the run; a
processor face that reads its own cell's grad(U) in the viscous stress puts damBreak's
p_rgh 6e-5 off on the diagonal cut.

**Time steps.** The deltaT sequence of the adaptive damBreak equals interFoam's bit for bit
on the same decomposition, for the reason ``test_damBreak_adaptive_time_step`` gives; the
Courant numbers agree within ``_COURANT_RTOL``. Equal sequence lengths also prove the
solver prints each step once, not once per rank.

Decomposition independence (serial vs parallel) is not asserted separately: it follows from
these ceilings and the serial ones by the triangle inequality. The GPU runs on 2 and 4 ranks
share the one device. Every run is its own ``mpirun`` (Kokkos initialises once per process).
"""

import functools
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _templates.control import run_for

from neofoam.tooling.casebuild import Pipeline, Step, empty, patch, write

from ..incompressibleFluid.comparison_helpers import (
    get_time_directories,
    read_internal_fields,
    relative_l2_error,
)
from ..incompressibleVoF.parallel_helpers import decompose, rank_case, reconstruct, run_mpi
from .dam_break import COMMON_ATMOSPHERE, DAM_BREAK, DIAGONAL_P_RGH, sigma
from .vof_neon_cases import TILTED_G, tank

_DRIVER = Path(__file__).parent / "_parallel_driver.py"
_FIELDS = ["alpha.water", "p_rgh", "p", "U"]

#: x - y as the first axis of a ``simple`` decomposition
_DIAGONAL = {
    "origin": "(0 0 0)",
    "rotation": {"type": "axisAngle", "axis": "(0 0 1)", "angle": -45},
}

#: (NeoN's case, interFoam's additions, the simple decomposition's coeffs per rank count)
_CASES: dict[str, tuple[Pipeline, Pipeline, dict[int, dict[str, object]]]] = {
    "damBreak": (
        DAM_BREAK
        | run_for(0.1, 0.025, writePrecision=17)
        | COMMON_ATMOSPHERE
        | sigma(0)
        | DIAGONAL_P_RGH,
        empty(),
        {2: {"n": "(1 2 1)"}, 4: {"n": "(4 1 1)", "transform": _DIAGONAL}},
    ),
    "closedTank": (tank("closedTank"), TILTED_G, {2: {"n": "(1 1 2)"}, 4: {"n": "(4 1 1)"}}),
    "closedTankSkewed": (
        tank("closedTankSkewed"),
        TILTED_G,
        {2: {"n": "(1 1 2)"}, 4: {"n": "(4 1 1)"}},
    ),
}
# Measured max relL2: damBreak 8.5e-6, 4.4e-6, 7.2e-6, 2.2e-3; closedTank 2.7e-6, 2.9e-8,
# 1.8e-8, 1.2e-3; closedTankSkewed 1.4e-5, 1.2e-7, 9.8e-8, 7.5e-4 (x3).
_CEILINGS = {
    "damBreak": {"alpha.water": 2.6e-5, "p_rgh": 1.3e-5, "p": 2.2e-5, "U": 6.6e-3},
    "closedTank": {"alpha.water": 8.1e-6, "p_rgh": 8.7e-8, "p": 5.4e-8, "U": 3.5e-3},
    "closedTankSkewed": {"alpha.water": 4.1e-5, "p_rgh": 3.5e-7, "p": 3.0e-7, "U": 2.2e-3},
}
#: (case, ranks, executor)
_RUNS = [
    (case, nprocs, executor)
    for case in _CASES
    for nprocs in (2, 4)
    for executor in ("Serial", "CPU", "GPU")
]

#: mpirun's bound for a GPU run: closedTankSkewed's 200 steps take 410 s on 4 ranks sharing
#: the one device
_GPU_TIMEOUT = 900

# Measured at most 4.4e-3 (CoNum) and 7.1e-4 (interface CoNum) relative, over the 26 steps.
_COURANT_RTOL = 1.5e-2
_DELTA_T = re.compile(r"^deltaT = (\S+)$", re.M)
_COURANT = re.compile(r"^Courant Number (?:mean: \S+ )?max: (\S+)$", re.M)
_INTERFACE_COURANT = re.compile(r"^Interface Courant Number (?:mean: \S+ )?max: (\S+)$", re.M)


@dataclass(frozen=True)
class _Pair:
    """One case on one decomposition, run by both solvers and reconstructed."""

    label: str
    nprocs: int
    neon: Path
    native: Path
    neon_log: str
    native_log: str


def _simple(nprocs: int, coeffs: dict[str, object]) -> Step:
    """A ``simple`` decomposeParDict into *nprocs* subdomains with *coeffs* (n, transform)."""
    dictionary = {"numberOfSubdomains": nprocs, "method": "simple", "coeffs": coeffs}
    return write("system/decomposeParDict", dictionary)


def _decomposed(pipeline: Pipeline, decomposition: Step, dest: Path) -> Path:
    case = (pipeline | decomposition).build_at(dest).path
    decompose(case)
    return case


def _run_parallel(command: list[str], case: Path, nprocs: int, timeout: int = 300) -> str:
    log = run_mpi(command, case, nprocs, timeout)
    reconstruct(case)
    return log


@pytest.fixture(scope="module")
def parallel_pair(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str, int, str], _Pair]:
    """Both solvers on a case and decomposition, once; interFoam once per case and rank count."""
    native: dict[tuple[str, int], tuple[Path, str]] = {}

    def pair(name: str, nprocs: int, executor: str) -> _Pair:
        pipeline, native_inputs, decompositions = _CASES[name]
        root = tmp_path_factory.mktemp(f"{name}_{nprocs}_{executor}")
        decomposition = _simple(nprocs, decompositions[nprocs])
        if (name, nprocs) not in native:
            case = _decomposed(pipeline | native_inputs, decomposition, root / "native")
            native[(name, nprocs)] = (case, _run_parallel(["interFoam", "-parallel"], case, nprocs))
        neon_pipeline = pipeline | patch("system/controlDict", executor=executor)
        neon = _decomposed(neon_pipeline, decomposition, root / "neon")
        timeout = _GPU_TIMEOUT if executor == "GPU" else 300
        neon_log = _run_parallel([sys.executable, str(_DRIVER)], neon, nprocs, timeout)
        native_case, native_log = native[(name, nprocs)]
        label = f"{name}/{nprocs} ranks/{executor}"
        return _Pair(label, nprocs, neon, native_case, neon_log, native_log)

    return functools.cache(pair)


def _rel_l2_per_write_time(pair: _Pair) -> dict[float, dict[str, float]]:
    neon_times = {float(d.name): d for d in get_time_directories(pair.neon)}
    native_times = {float(d.name): d for d in get_time_directories(pair.native)}
    assert sorted(neon_times) == sorted(native_times), f"{pair.label}: other write times"
    measured: dict[float, dict[str, float]] = {}
    for time in sorted(t for t in native_times if t > 0):
        ours = read_internal_fields(pair.neon, neon_times[time], _FIELDS)
        theirs = read_internal_fields(pair.native, native_times[time], _FIELDS)
        measured[time] = {name: relative_l2_error(ours[name], theirs[name]) for name in _FIELDS}
        print(f"{pair.label} t = {time}: {measured[time]}")
    return measured


@pytest.mark.parametrize("run", _RUNS, ids=lambda run: "/".join(map(str, run)))
def test_parallel_fields_match_interFoam_parallel(
    parallel_pair: Callable[[str, int, str], _Pair], run: tuple[str, int, str]
) -> None:
    pair = parallel_pair(*run)

    measured = _rel_l2_per_write_time(pair)

    ceilings = _CEILINGS[run[0]]
    exceeded = [
        f"{name} at t={time}: {values[name]:.3e} > {ceilings[name]:.1e}"
        for time, values in measured.items()
        for name in _FIELDS
        if not values[name] <= ceilings[name]
    ]
    assert measured and not exceeded, f"{pair.label}: " + "; ".join(exceeded)


def _logged(pattern: re.Pattern[str], log: str) -> np.ndarray:
    return np.array([float(value) for value in pattern.findall(log)])


@pytest.mark.parametrize(
    "run", [run for run in _RUNS if run[0] == "damBreak"], ids=lambda run: "/".join(map(str, run))
)
def test_parallel_time_steps_match_interFoam_parallel(
    parallel_pair: Callable[[str, int, str], _Pair], run: tuple[str, int, str]
) -> None:
    pair = parallel_pair(*run)

    delta_t = _logged(_DELTA_T, pair.neon_log)

    np.testing.assert_array_equal(
        delta_t, _logged(_DELTA_T, pair.native_log), err_msg=f"deltaT sequence, {pair.label}"
    )
    assert delta_t.size >= 20, f"only {delta_t.size} time steps logged by {pair.label}"
    for pattern in (_COURANT, _INTERFACE_COURANT):
        np.testing.assert_allclose(
            _logged(pattern, pair.neon_log),
            _logged(pattern, pair.native_log),
            rtol=_COURANT_RTOL,
            atol=0,
            err_msg=f"{pattern.pattern}, {pair.label}",
        )


def _interface_cells(case: Path, time: str) -> int:
    alpha = read_internal_fields(case, case / time, ["alpha.water"])["alpha.water"]
    return int(np.count_nonzero((alpha >= 0.01) & (alpha <= 0.99)))


@pytest.mark.parametrize("run", _RUNS, ids=lambda run: "/".join(map(str, run)))
def test_the_interface_crosses_processor_faces(
    parallel_pair: Callable[[str, int, str], _Pair], run: tuple[str, int, str], tmp_path: Path
) -> None:
    """At some write time after 0 every rank holds near-interface cells, written by itself."""
    pair = parallel_pair(*run)
    ranks = [rank_case(pair.neon, rank, tmp_path / f"rank{rank}") for rank in range(pair.nprocs)]
    times = [time.name for time in get_time_directories(pair.neon) if float(time.name) > 0]

    holding = max(sum(_interface_cells(case, time) > 0 for case in ranks) for time in times)

    assert holding == pair.nprocs, (
        f"{pair.label}: the interface lies on {holding} of {pair.nprocs} ranks at most"
    )
