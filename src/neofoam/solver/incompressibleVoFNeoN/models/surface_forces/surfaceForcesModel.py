# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""interFoam's ``mixture.correct()`` interface update and the face forces of the step."""

from typing import Annotated, Any

from neofoam.foam import fvSchemes
from neofoam.framework.context import FieldUpdates
from neofoam.framework.initialization import model
from neofoam.framework.model import Model, ModelRuntime
from neofoam.framework.operations import Operation, Operations, SequentialOp
from neofoam.framework.types import OperationMetadata

from ..alpha_advection.mules import MixtureFields
from ..interface import gradAlphaInterface
from ..pressure_velocity.pimpleAlgorithm import PressureFields
from .forces import ForceState, create_surface_forces, surfaceForces

__all__ = ["SurfaceForcesVoFNeoN", "surfaceForcesNeoN"]

surfaceForcesNeoN = Model("SurfaceForcesNeoN")

# Surfaced through configurations(solver); the face-force kernels look the schemes up
# through the mesh and refuse the ones they do not implement.
SurfaceForcesFvSchemes = surfaceForcesNeoN.config(fvSchemes)


@surfaceForcesNeoN.build
def build(self: Any) -> list[Any]:
    """The interface model and the face forces of the case."""
    return [
        model(
            "interface",
            lambda ctx: gradAlphaInterface(ctx["fields.alpha1"], ctx["_neon_runtime"]),
            depends_on=["_neon_runtime", "fields.alpha1"],
        ),
        model(
            "surface_forces",
            lambda ctx: create_surface_forces(
                ctx["models.phase_properties"].sigma,
                ctx["fields.phi"],
                ctx["_neon_runtime"],
            ),
            depends_on=["_neon_runtime", "models.phase_properties", "fields.phi"],
        ),
    ]


@surfaceForcesNeoN.operation(operation_number="2.05", name="surface_forces")
@SurfaceForcesFvSchemes.add(
    # snGrad(rho) is declared with the pressure equation's phig. calculateK takes
    # grad(alpha1) under the nHat scheme (declared with MULES) and names it nHat, so its face
    # interpolate is interpolate(nHat); sigmaK() is sigma*K, named as OpenFOAM's product is.
    snGrad="snGrad(alpha.water)",
    grad="grad(rho)",
    interpolation=["interpolate(nHat)", "interpolate((sigma*interfaceProperties:K))"],
)
def surface_forces_update(
    mixture: Annotated[MixtureFields, "models"],
    pressure_fields: Annotated[PressureFields, "models"],
    interface: Annotated[gradAlphaInterface, "models"],
    surface_forces: Annotated[surfaceForces, "models"],
    neon_runtime: Annotated[Any, "models"],
) -> FieldUpdates:
    """mixture.correct()'s calculateK on the new alpha1, then the step's face force."""
    # rho and alpha1 stay fixed through the PIMPLE correctors, so interFoam evaluates this once.
    alpha1 = mixture.alpha1
    if surface_forces.uses_interface:
        interface.update(alpha1, neon_runtime)
    state = ForceState(alpha1, mixture.rho, pressure_fields.ghf, interface)
    surface_forces.update(state, neon_runtime)
    return FieldUpdates({})


@surfaceForcesNeoN.operation_collection
def collected_operations(self: Any) -> Operations:
    """Expose ``surface_forces``."""
    model_ops = Operations()
    model_ops.add(
        Operation(
            func=SequentialOp(surfaceForcesNeoN.wrap_operation(surface_forces_update, self)),
            metadata=OperationMetadata(
                op_name="surface_forces", depends_on=[], shape="box", color="lightyellow"
            ),
        )
    )
    return model_ops


class SurfaceForcesVoFNeoN:
    """Required model family whose single member updates the interface and the face forces.

    The solver registers it; use :func:`create_surface_forces` for the forces alone. The
    family holds no state.

    Example::

        runtime = SurfaceForcesVoFNeoN.detect_and_create()
    """

    @classmethod
    def all_specs(cls) -> list[Any]:
        """Every member spec of the family, case-free."""
        return [surfaceForcesNeoN]

    @classmethod
    def detect_and_create(cls) -> ModelRuntime:
        """A fresh runtime of the active member for the case in the working directory."""
        return ModelRuntime(spec=surfaceForcesNeoN, name=surfaceForcesNeoN.name, config=None)
