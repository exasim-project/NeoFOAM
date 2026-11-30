# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Pressure-velocity coupling dispatcher.

Detects which algorithm to instantiate from ``system/fvSolution``.
PIMPLE and SIMPLE (steady state) are wired up; PISO falls back to
PIMPLE rather than producing a missing-algorithm error so existing
tutorial cases that specify it still run.
"""

from pathlib import Path
from typing import Any

import pybFoam as pyf

from neofoam.foam.algorithm_configs import PisoAlgorithmConfig, PisoDynamicMeshControls
from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.io import Dictionary

from .pimpleAlgorithm import pimple
from .simpleAlgorithm import simple


def _runtime(spec: ModelSpec, algorithm_type: str) -> ModelRuntime:
    """A runtime of *spec*: the case's declared configs plus this run's settings."""
    runtime = spec.instantiate(Path("."))
    if algorithm_type == "PISO":
        _read_the_piso_block(runtime.config)
    # The settings join the config namespace, not the spec that regions and runs
    # share; the boussinesq resolve sets ``use_boussinesq`` to dispatch the
    # buoyant variants, so a runtime belongs to one run.
    runtime.config.algorithm_type = algorithm_type
    runtime.config.use_boussinesq = False
    return runtime


def _read_the_piso_block(config: Any) -> None:
    """Replace the PIMPLE controls with the ``PISO`` block a pisoFoam case ships."""
    # PISO is a single-outer-loop PIMPLE: ``nOuterCorrectors`` is pinned, not read.
    # Only the PIMPLE classes are declared (a declared config is also written).
    controls = PisoAlgorithmConfig.load(validate=False)
    config.pimple_algorithm_config = controls.model_copy(update={"nOuterCorrectors": 1})
    config.dynamic_mesh_controls = PisoDynamicMeshControls.load(validate=False)


class PressureVelocityAlgorithm:
    """Dispatcher for pressure-velocity coupling algorithms."""

    @classmethod
    def all_specs(cls) -> list[Any]:
        """Every member spec of the family, case-free (no detection).

        Used to enumerate the family's config classes (per-spec
        ``fvSchemes`` / ``fvSolution`` slices) for the solver schema.
        PISO would join the list as it is ported.
        """
        return [pimple, simple]

    @classmethod
    def detect_and_create(cls) -> ModelRuntime:
        """Detect the algorithm from fvSolution: a fresh runtime of its spec."""
        fv_solution = Dictionary(pyf.dictionary.read("system/fvSolution"))

        if "PIMPLE" in fv_solution:
            algorithm_type = "PIMPLE"
        elif "SIMPLE" in fv_solution:
            algorithm_type = "SIMPLE"
        elif "PISO" in fv_solution:
            algorithm_type = "PISO"
        else:
            algorithm_type = "PIMPLE"

        return _runtime(simple if algorithm_type == "SIMPLE" else pimple, algorithm_type)

    @classmethod
    def create(cls, *, algorithm_type: str) -> ModelRuntime:
        """Programmatically create a pressure-velocity algorithm runtime."""
        if algorithm_type in {"Simple", "SIMPLE"}:
            return _runtime(simple, "SIMPLE")
        if algorithm_type not in {"Pimple", "PIMPLE"}:
            raise ValueError(
                f"Only the PIMPLE and SIMPLE algorithms are wired up; requested {algorithm_type!r}."
            )
        return _runtime(pimple, "PIMPLE")
