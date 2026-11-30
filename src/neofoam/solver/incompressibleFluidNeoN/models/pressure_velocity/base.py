# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Pressure-velocity coupling dispatcher for the NeoN solver.

Detects which algorithm to instantiate from ``system/fvSolution``.
PIMPLE (transient) and SIMPLE (steady state) are wired up; PISO falls
back to PIMPLE rather than producing a missing-algorithm error, so
existing tutorial cases that specify it still run (the legacy
``neoPimpleFoam`` also reads its corrector counts from the ``PIMPLE``
subdict only).
"""

from dataclasses import dataclass

import pybFoam as pyf

from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.io import Dictionary

from .pimpleAlgorithm import pimple
from .simpleAlgorithm import simple


@dataclass(frozen=True)
class PressureVelocitySettings:
    """One run's settings, kept off the spec that regions and runs share.

    Use it as the ``config`` of a NeoN pressure-velocity runtime; obtain it through
    :meth:`PressureVelocityAlgorithm.create` or ``detect_and_create`` instead of
    building one. Frozen, so it is safe to read from any thread.

    Example::

        settings = PressureVelocityAlgorithm.create(algorithm_type="PIMPLE").config
    """

    algorithm_type: str
    #: Set by the boussinesq model's resolve: dispatch the PIMPLE ``p_rgh`` arms.
    use_boussinesq: bool = False


def _runtime(spec: ModelSpec, algorithm_type: str) -> ModelRuntime:
    return ModelRuntime(spec=spec, name=spec.name, config=PressureVelocitySettings(algorithm_type))


class PressureVelocityAlgorithm:
    """Dispatcher for NeoN pressure-velocity coupling algorithms."""

    @classmethod
    def all_specs(cls) -> list[ModelSpec]:
        """Every member spec of the family, case-free (no detection)."""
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
                f"incompressibleFluidNeoN only supports the PIMPLE and SIMPLE "
                f"algorithms; requested {algorithm_type!r}."
            )
        return _runtime(pimple, "PIMPLE")
