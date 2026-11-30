# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Pressure-velocity coupling dispatcher.

Detects which algorithm to instantiate from ``system/fvSolution``.
PIMPLE and SIMPLE (steady state) are wired up; PISO falls back to
PIMPLE rather than producing a missing-algorithm error so existing
tutorial cases that specify it still run.
"""

from dataclasses import dataclass
from typing import Any

import pybFoam as pyf

from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.io import Dictionary

from .pimpleAlgorithm import pimple
from .simpleAlgorithm import simple


@dataclass
class PressureVelocitySettings:
    """One run's settings, kept off the spec that regions and runs share.

    Use it as the ``config`` of a pressure-velocity runtime; obtain it through
    :meth:`PressureVelocityAlgorithm.create` or ``detect_and_create`` instead of
    building one. Belongs to one run and is not thread-safe: the boussinesq model's
    resolve sets ``use_boussinesq``, which dispatches the buoyant variants.

    Example::

        settings = PressureVelocityAlgorithm.create(algorithm_type="PIMPLE").config
    """

    algorithm_type: str
    use_boussinesq: bool = False


def _runtime(spec: ModelSpec, algorithm_type: str) -> ModelRuntime:
    return ModelRuntime(spec=spec, name=spec.name, config=PressureVelocitySettings(algorithm_type))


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
