# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Cross-backend parity of interFoam's two-phase mixture terms.

pybFoam spells each term as interFoam's createFields.H and UEqn.H do (the mixture properties
from a real ``immiscibleIncompressibleTwoPhaseMixture``); neon calls the NeoFOAM bindings. The
``twoPhase`` case keeps these inputs apart from ``sharpSphere``, whose parity tests stay as
they are; its three operator meshes are the ``sharpSphere`` ones.

Setup (``system/setExprFieldsDict``, on disk for both backends): a smooth, tilted water/air
interface whose phase fraction over- and undershoots [0, 1] by 0.05 (and whose fixed-value
patches lie outside it), so the clamp of the mixture viscosity acts on cells and patches; a
solid-body rotation with drift for ``U`` and its ``phi``; a smooth positive ``rAU``. Besides
the three operator meshes (walls only, the sheared one non-orthogonal) the ``damBreak`` mesh
is a small graded 2-D damBreak with a fixed-value atmosphere and an empty direction.

The transport properties are read by a worker of their own on a copy of the staged case,
whose ``sigma`` entry each case rewrites.

Tolerances: the per-face and per-cell kernels (density, viscosity, products, interpolation)
follow OpenFOAM's operation order with OpenFOAM's weights, so Serial and CPU are exact
(``atol=0``); the GPU may fuse multiply-adds, a few ulps of the peak.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from neofoam.io import DictFile

from ._parity_backends import _Simulation
from ._two_phase_backends import _phases, _read_transport_properties, nb, pyb
from .conftest import EXECUTORS, MESH_NAMES

MESHES = [*MESH_NAMES, "damBreak"]

_SimulationFactory = Callable[[str, str], _Simulation]


def _exact_off_gpu(executor: str) -> tuple[float, float]:
    """(rtol, atol relative to the peak) of the kernels without sums."""
    return (1e-12, 1e-14) if executor == "GPU" else (0.0, 0.0)


def _assert_matches(
    result: np.ndarray, expected: np.ndarray, tol: tuple[float, float], msg: str
) -> None:
    rtol, atol = tol
    np.testing.assert_allclose(
        result, expected, rtol=rtol, atol=atol * np.abs(expected).max(), err_msg=msg
    )


@pytest.mark.parametrize(
    "sigma",
    [
        pytest.param(0.07, id="value"),
        # the constant surfaceTensionModel spelled out, as surfaceTensionModel::New reads it
        pytest.param({"type": "constant", "sigma": 0.07}, id="constantModel"),
    ],
)
def test_read_two_phase_transport_properties_reads_the_case(
    two_phase_simulation: _SimulationFactory, tmp_path: Path, sigma: Any
) -> None:
    """The values of cases/twoPhase/constant/transportProperties, with each sigma spelling."""
    sim = two_phase_simulation("cartesian_nx5", "Serial")
    case = shutil.copytree(
        sim.pool.case_dir(sim.case), tmp_path / "case", ignore=shutil.ignore_patterns("_results")
    )
    transport = DictFile(case / "constant" / "transportProperties")
    transport.remove("sigma")  # a value cannot become a sub-dictionary in place
    transport.set("sigma", sigma)
    transport.write()

    properties = _read_transport_properties(case)

    np.testing.assert_array_equal(
        properties,
        [1000.0, 1e-06, 1.0, 1.48e-05, 0.07],
        err_msg=f"cases/twoPhase transportProperties, sigma {sigma}",
    )


def test_read_two_phase_transport_properties_reads_the_phase_names(
    two_phase_simulation: _SimulationFactory,
) -> None:
    alpha = two_phase_simulation("cartesian_nx5", "Serial").field("alpha.water")

    phases = _phases(alpha)

    np.testing.assert_array_equal(phases, ["water", "air"], err_msg="cases/twoPhase phases")


@pytest.mark.parametrize("term", ["density", "viscosity", "rho_phi"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_mixture_term_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str, term: str
) -> None:
    sim = two_phase_simulation(mesh, executor)
    alpha = sim.field("alpha.water")

    expected = getattr(pyb, term)(alpha)
    result = getattr(nb, term)(alpha)

    _assert_matches(result, expected, _exact_off_gpu(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize("into", [False, True], ids=["new", "out"])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_linear_interpolate_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str, into: bool
) -> None:
    sim = two_phase_simulation(mesh, executor)
    rau = sim.field("rAU")

    expected = pyb.interpolate(rau)
    result = nb.interpolate(rau, into)

    _assert_matches(result, expected, _exact_off_gpu(executor), f"{mesh}/{executor}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESHES)
def test_multiply_matches_openfoam(
    two_phase_simulation: _SimulationFactory, mesh: str, executor: str
) -> None:
    sim = two_phase_simulation(mesh, executor)
    t, rau = sim.field("T"), sim.field("rAU")

    expected = pyb.multiply(t, rau)
    result = nb.multiply(t, rau)

    _assert_matches(result, expected, _exact_off_gpu(executor), f"{mesh}/{executor}")
