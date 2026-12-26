# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Pressure-velocity coupling dispatcher.

Detects which algorithm to instantiate from ``system/fvSolution``.
PIMPLE and SIMPLE (steady state) are wired up; PISO falls back to
PIMPLE rather than producing a missing-algorithm error so existing
tutorial cases that specify it still run.
"""

from pathlib import Path
from typing import Any, Optional

from neofoam.foam.algorithm_configs import PisoAlgorithmConfig, PisoDynamicMeshControls
from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.io import mentions, region_path

from .pimpleAlgorithm import pimple
from .simpleAlgorithm import simple


def _runtime(
    spec: ModelSpec,
    algorithm_type: str,
    case_dir: Optional[Path] = None,
    mesh_region: str = "region0",
) -> ModelRuntime:
    """A runtime of *spec*: the case's declared configs plus this run's settings.

    The configs are read from ``case_dir`` on ``mesh_region``'s files
    (``system/<mesh_region>/fvSolution`` for a named region).
    """
    case = Path(case_dir or ".")
    runtime = spec.instantiate(case, mesh_region=mesh_region)
    if algorithm_type == "PISO":
        _read_the_piso_block(runtime.config, case, mesh_region)
    # The settings join the config namespace, not the spec that regions and runs
    # share; the boussinesq resolve sets ``use_boussinesq`` to dispatch the
    # buoyant variants, so a runtime belongs to one run.
    runtime.config.algorithm_type = algorithm_type
    runtime.config.use_boussinesq = False
    # Where the build reads the algorithm block's pressure reference from.
    runtime.config.case_dir = case
    runtime.config.mesh_region = mesh_region
    return runtime


def _read_the_piso_block(config: Any, case_dir: Path, mesh_region: str) -> None:
    """Replace the PIMPLE controls with the ``PISO`` block a pisoFoam case ships."""
    # PISO is a single-outer-loop PIMPLE: ``nOuterCorrectors`` is pinned, not read.
    # Only the PIMPLE classes are declared (a declared config is also written).
    controls = PisoAlgorithmConfig.load(case_dir=case_dir, validate=False, mesh_region=mesh_region)
    config.pimple_algorithm_config = controls.model_copy(update={"nOuterCorrectors": 1})
    config.dynamic_mesh_controls = PisoDynamicMeshControls.load(
        case_dir=case_dir, validate=False, mesh_region=mesh_region
    )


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
        return _runtime(spec, algorithm_type, case_dir, mesh_region)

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
