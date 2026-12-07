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
from pathlib import Path
from typing import Optional

from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.io import mentions, region_path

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
    #: The case and mesh region whose ``fvSolution`` the build reads.
    case_dir: Path = Path(".")
    mesh_region: str = "region0"


def _runtime(
    spec: ModelSpec, algorithm_type: str, case_dir: Path = Path("."), mesh_region: str = "region0"
) -> ModelRuntime:
    settings = PressureVelocitySettings(algorithm_type, case_dir=case_dir, mesh_region=mesh_region)
    return ModelRuntime(spec=spec, name=spec.name, config=settings)


class PressureVelocityAlgorithm:
    """Dispatcher for NeoN pressure-velocity coupling algorithms."""

    @classmethod
    def all_specs(cls) -> list[ModelSpec]:
        """Every member spec of the family, case-free (no detection)."""
        return [pimple, simple]

    @classmethod
    def detect_and_create(
        cls, case_dir: Optional[Path] = None, mesh_region: str = "region0"
    ) -> ModelRuntime:
        """Detect the algorithm from the region's fvSolution: a fresh runtime of its spec."""
        system = region_path(Path(case_dir or ".") / "system", mesh_region)
        fv_solution = system / "fvSolution"
        algorithm_type = next(
            (block for block in ("PIMPLE", "SIMPLE", "PISO") if mentions(fv_solution, {(block,)})),
            "PIMPLE",
        )

        spec = simple if algorithm_type == "SIMPLE" else pimple
        return _runtime(spec, algorithm_type, Path(case_dir or "."), mesh_region)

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
