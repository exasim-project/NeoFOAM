# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Factory helpers that build Python-native pressure-velocity controls.

These factories turn the algorithm block of ``system/fvSolution``, as the
pressure-velocity runtime loaded it (:mod:`neofoam.foam.algorithm_configs`), into
:class:`PimpleControl` / :class:`SimpleControl` instances from
:mod:`neofoam.algorithms.solution_loop.control`. They replace direct use of
``pybFoam.pimpleControl`` so loop logic stays in Python.
"""

from typing import Any

from neofoam.algorithms.solution_loop.control import PimpleControl, SimpleControl
from neofoam.foam.algorithm_configs import (
    DynamicMeshControls,
    PimpleAlgorithmConfig,
    SimpleAlgorithmConfig,
)


def create_dynamic_mesh_controls(controls: DynamicMeshControls, mesh: Any) -> DynamicMeshControls:
    """The algorithm block's mesh-motion switches (``createDyMControls.H``).

    Native re-reads them every time step (``readDyMControls.H``); read once at
    load because no tutorial rewrites them mid-run. ``correctPhi`` defaults to
    ``mesh.dynamic()``, resolved here where the mesh is in hand.
    """
    return controls.resolved(mesh_dynamic=bool(mesh.dynamic()))


def create_pimple_control(config: PimpleAlgorithmConfig) -> PimpleControl:
    """Create a :class:`PimpleControl` from the PIMPLE (or PISO) block."""
    return PimpleControl(
        nOuterCorrectors=config.nOuterCorrectors,
        nCorrectors=config.nCorrectors,
        nNonOrthogonalCorrectors=config.nNonOrthogonalCorrectors,
        momentumPredictor=config.momentumPredictor,
        turbCorr=config.turbCorr,
        # pimpleControl::read() defaults: turbOnFinalIterOnly true,
        # finalOnLastPimpleIterOnly false.
        turbOnFinalIterOnly=config.turbOnFinalIterOnly,
        finalOnLastPimpleIterOnly=config.finalOnLastPimpleIterOnly,
    )


def create_simple_control(config: SimpleAlgorithmConfig) -> SimpleControl:
    """Create a :class:`SimpleControl` from the SIMPLE block."""
    return SimpleControl(
        nNonOrthogonalCorrectors=config.nNonOrthogonalCorrectors,
        momentumPredictor=config.momentumPredictor,
        consistent=config.consistent,
        useResidualConvergence=False,
    )
