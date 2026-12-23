# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupled blocks with one parallel loop around each region's whole time step.

``WHOLE_STEP``, the coupledBlocks tutorial's coupling without ``wraps``: the time-step
ops and ``start_step`` are ``first``, ``write_output`` ``final``, so the time advances and
the fields are written once per step however many iterations it takes. ``CONVERGED_START``
starts from the steady profile (``test_coupled_blocks``' ``STEADY_T`` to its ``T_TOL``),
where more iterations change nothing beyond the linear solver's round-off (1e-9 K):
``ROUND_OFF_TOL`` = 2.5e-12 of the peak (under 1e-9 K on every peak here, 323 to 391 K).
Each run is a process of its own (``_helpers.run``).
"""

from pathlib import Path

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import COUPLED_BLOCKS, coupled

from neofoam.tooling.casebuild import CaseDir, Pipeline, empty, field, patch
from solver.heatConductionNeoN._runs import Coupled, build_meshed, solve_coupled
from solver.heatConductionNeoN.test_coupled_blocks import STEADY_T, T_TOL

END_TIME, DELTA_T = 2.0e6, 1.0e6
#: A fraction of the peak (see the module docstring).
ROUND_OFF_TOL = 2.5e-12
# one parallel loop around each region's whole time step: no wraps
WHOLE_STEP = {
    "name": "coupling",
    "scheme": "parallel",
    "maxIterations": 3,
    "exchanges": [{"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.5}}],
    "convergence": [
        {"type": "relative", "data": "T", "limit": 1.0e-10},
        {"type": "relative", "data": "q", "limit": 1.0e-10},
    ],
}
# the steady profile at the mesh's cell centres: the discrete solution to round-off
CONVERGED_START = (
    empty()
    | field(
        "left/T",
        internal=np.array([390.625, 371.875, 353.125, 334.375] * 3),
        bc={"interface": coupled("coupledHeatFlux", 325.0)},
    )
    | field(
        "right/T",
        internal=np.array(
            [
                322.916666666625,
                318.75,
                314.583333333375,
                310.416666666625,
                306.25,
                302.083333333375,
            ]
            * 5
        ),
        bc={"interface": coupled("coupledTemperature", 325.0)},
    )
)


def _coupled_blocks(**coupling: object) -> Pipeline:
    """The coupledBlocks tutorial coupled by ``WHOLE_STEP`` with the entries *coupling*."""
    return COUPLED_BLOCKS | patch("system/coupling.yaml", couplings=[WHOLE_STEP | coupling])


def _meshed(pipeline: Pipeline, path: Path) -> CaseDir:
    """*pipeline* built at *path*, both regions meshed."""
    return build_meshed(pipeline, path, "left", "right")


@pytest.fixture(scope="module")
def whole_step(tmp_path_factory: pytest.TempPathFactory) -> tuple[CaseDir, Coupled]:
    """The ``WHOLE_STEP`` case after its run, and what the run computed."""
    case = _meshed(_coupled_blocks(), tmp_path_factory.mktemp("wholeStep") / "case")
    return case, run(case, solve_coupled)


def test_coupled_time_step_iterates_as_often_as_allowed(
    whole_step: tuple[CaseDir, Coupled],
) -> None:
    _case, computed = whole_step

    # right leads: maxIterations 3 iterations in each of the two time steps
    assert computed.iterations == {"right": [3, 3]}


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_time_step_advances_once_however_many_iterations(
    whole_step: tuple[CaseDir, Coupled], region: str
) -> None:
    _case, computed = whole_step

    assert computed.regions[region].time == (END_TIME, 2, DELTA_T)


def test_coupled_time_step_reports_once_per_step_however_many_iterations(
    whole_step: tuple[CaseDir, Coupled],
) -> None:
    case, _computed = whole_step

    # write_output reports the execution time each time it runs: per region and step
    logs = "".join((case.path / f"log.{region}").read_text() for region in ("left", "right"))
    assert logs.count("ExecutionTime =") == 2 * 2


@pytest.mark.parametrize("region", ["left", "right"])
def test_coupled_time_step_writes_once_however_many_iterations(
    whole_step: tuple[CaseDir, Coupled], region: str
) -> None:
    case, _computed = whole_step

    written = sorted(float(path.parent.name) for path in case.path.glob(f"[1-9]*/{region}"))
    assert written == [DELTA_T, END_TIME]
    assert (case.path / f"{END_TIME:g}" / region / "T").is_file()


def test_coupled_time_step_more_iterations_on_the_converged_state_change_nothing(
    tmp_path: Path,
) -> None:
    one = run(
        _meshed(_coupled_blocks(maxIterations=1) | CONVERGED_START, tmp_path / "one"), solve_coupled
    )
    three = run(_meshed(_coupled_blocks() | CONVERGED_START, tmp_path / "three"), solve_coupled)

    for region in ("left", "right"):
        one_T, three_T = one.regions[region].T, three.regions[region].T
        assert_close(one_T, STEADY_T[region], T_TOL, f"{region}: one iteration")
        assert_close(three_T, one_T, ROUND_OFF_TOL, f"{region}: three iterations against one")
        assert three.regions[region].time == one.regions[region].time, region


def test_coupled_time_step_held_by_a_serial_loop_raises(tmp_path: Path) -> None:
    case = _meshed(_coupled_blocks(scheme="serial"), tmp_path / "case")

    with pytest.raises(pytest.fail.Exception):
        run(case, solve_coupled)

    assert (
        "coupling 'coupling' is serial but holds the time step of its regions; make it "
        "parallel or place it around named operations (wraps."
    ) in (case.path / "log.solve_coupled").read_text()
