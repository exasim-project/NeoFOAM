# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""MULES alpha advection on NeoN: interFoam's alphaEqnSubCycle.H plus the mixture update."""

from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Optional

import neon._neon as nn

import neofoam.neofoam_bindings as nfb
from neofoam.algorithms.mules import (
    AlphaFields,
    MulesAlphaControls,
    MulesAlphaControlsConfig,
    VolumetricFlux,
    read_alpha_ddt_off_centring,
    read_mules_alpha_controls,
    sub_cycled_alpha_eqn,
)
from neofoam.algorithms.mules.neon import NeoNMulesOps
from neofoam.fields import (
    CyclicBC,
    EmptyBC,
    FixedValueBC,
    GenericBC,
    InletOutletBC,
    Scalar,
    SymmetryBC,
    SymmetryPlaneBC,
    ZeroGradientBC,
)
from neofoam.foam import fvSchemes, fvSolution
from neofoam.foam.schemes import GaussDiv, Linear, VanLeer
from neofoam.framework.context import FieldUpdates
from neofoam.framework.initialization import InitStep, field, model
from neofoam.framework.model import Model, ModelRuntime

__all__ = ["MixtureFields", "MulesNeoNState", "mulesNeoN"]

mulesNeoN = Model("MULESNeoN").labeled("MULES")


class _KernelFvSchemes(fvSchemes):
    """fvSchemes whose starter holds the alpha schemes the NeoN MULES kernels implement."""

    config_name: ClassVar[str] = "fvSchemes"

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        """The canonical starter with div(phi,alpha) Gauss vanLeer and div(phirb,alpha) linear."""
        defaults: dict[str, Any] = dict(super().form_defaults() or {})
        defaults["divSchemes"] = {
            **defaults.get("divSchemes", {}),
            "div(phi,alpha)": GaussDiv(interpolation=VanLeer()).model_dump(by_alias=True),
            "div(phirb,alpha)": GaussDiv(interpolation=Linear()).model_dump(by_alias=True),
        }
        return defaults


MulesFvSchemes = mulesNeoN.config(_KernelFvSchemes)
MulesFvSolution = mulesNeoN.config(fvSolution)
mulesNeoN.config(MulesAlphaControlsConfig)

mulesNeoN.field(
    "alpha.water",
    dimensions=[0, 0, 0, 0, 0, 0, 0],
    value_type=Scalar,
    allowed_bcs=[
        FixedValueBC,
        ZeroGradientBC,
        InletOutletBC,
        EmptyBC,
        SymmetryBC,
        SymmetryPlaneBC,
        CyclicBC,
        GenericBC,
    ],
    write=True,
)


@dataclass(frozen=True)
class MixtureFields:
    """The two-phase fields the alpha step updates in place and the PIMPLE step reads.

    Use it through the ``mixture`` model; the same field objects are in ``Context.fields``.

    Example::

        def operation(mixture: Annotated[MixtureFields, "models"]) -> None: ...
    """

    alpha1: nn.ScalarVolumeField
    phi: nn.ScalarSurfaceField
    rho: nn.ScalarVolumeField
    nu: nn.ScalarVolumeField
    rhoPhi: nn.ScalarSurfaceField


@dataclass(frozen=True)
class MulesNeoNState:
    """The alpha step's controls, ops and phase fluxes, built once for the run.

    Use it through the ``mules_state`` model. Unlike alphaEqn.H, a changed ``fvSolution`` is
    not picked up during the run.

    Example::

        def operation(mules_state: Annotated[MulesNeoNState, "models"]) -> None: ...
    """

    ops: NeoNMulesOps
    controls: MulesAlphaControls
    runtime: nfb.RunTime
    fields: AlphaFields
    properties: nfb.TwoPhaseTransportProperties


@mulesNeoN.build
def build(self: ModelRuntime) -> list[InitStep]:
    """alpha1, phi, rho, the mixture nu and rhoPhi of createFields.H, and the MULES state."""

    def create_alpha1(ctx: dict[str, Any]) -> nn.ScalarVolumeField:
        phase1 = ctx["models.phase_properties"].phase1
        return nfb.read_scalar_volume_field(ctx["_neon_runtime"], f"alpha.{phase1}")

    def create_rho(ctx: dict[str, Any]) -> nn.ScalarVolumeField:
        properties = ctx["models.phase_properties"]
        rho = nfb.create_registered_scalar_volume_field(ctx["_neon_runtime"], "rho", 0.0)
        nfb.update_mixture_density(ctx["fields.alpha1"], properties.rho1, properties.rho2, rho)
        return rho

    def create_nu(ctx: dict[str, Any]) -> nn.ScalarVolumeField:
        nu = nfb.create_uniform_volume_field(ctx["_neon_runtime"], "nu", 0.0)
        nfb.update_mixture_viscosity(ctx["fields.alpha1"], ctx["models.phase_properties"], nu)
        return nu

    def create_rho_phi(ctx: dict[str, Any]) -> nn.ScalarSurfaceField:
        # createFields.H: interpolate(rho)*phi of the flux as read, before any projection.
        rho_phi = nn.exp.interpolate(ctx["fields.rho"], nn.TokenList(["linear"]))
        rho_phi *= ctx["fields.phi"]
        # the div(rhoPhi,U) scheme key of the momentum equation
        rho_phi.name = "rhoPhi"
        return rho_phi

    def create_mixture(ctx: dict[str, Any]) -> MixtureFields:
        return MixtureFields(
            *(ctx[f"fields.{name}"] for name in ("alpha1", "phi", "rho", "nu", "rhoPhi"))
        )

    def create_state(ctx: dict[str, Any]) -> MulesNeoNState:
        runtime, alpha1, phi = ctx["_neon_runtime"], ctx["fields.alpha1"], ctx["fields.phi"]
        controls = read_mules_alpha_controls(alpha1.name)
        return MulesNeoNState(
            ops=NeoNMulesOps(ctx["_foam_time"], runtime, alpha1, phi, controls),
            controls=controls,
            runtime=runtime,
            fields=AlphaFields(alpha1, phi * 0.0, phi * 0.0),
            properties=ctx["models.phase_properties"],
        )

    return [
        model(
            "phase_properties",
            lambda ctx: nfb.read_two_phase_transport_properties(ctx["_neon_runtime"]),
            depends_on=["_neon_runtime"],
        ),
        field(
            "alpha1",
            create_alpha1,
            depends_on=["_neon_runtime", "models.phase_properties"],
            write=True,
        ),
        # Written as interFoam writes it, so a restart reads the flux rather than flux(U).
        field(
            "phi",
            lambda ctx: nfb.create_phi(ctx["_neon_runtime"], "U"),
            depends_on=["_neon_runtime", "fields.U"],
            write=True,
        ),
        field("rho", create_rho, depends_on=["fields.alpha1", "models.phase_properties"]),
        field("nu", create_nu, depends_on=["fields.alpha1", "models.phase_properties"]),
        field("rhoPhi", create_rho_phi, depends_on=["fields.rho", "fields.phi"]),
        model(
            "mixture",
            create_mixture,
            depends_on=["fields.alpha1", "fields.phi", "fields.rho", "fields.nu", "fields.rhoPhi"],
        ),
        model(
            "mules_state",
            create_state,
            depends_on=[
                "_foam_time",
                "fields.alpha1",
                "fields.phi",
                "models.phase_properties",
            ],
        ),
    ]


def _advance_alpha(state: MulesNeoNState, mixture: MixtureFields) -> None:
    """alphaEqnSubCycle.H without the final ``rho`` update: alpha1 and rhoPhi."""
    controls, properties, rho_phi = state.controls, state.properties, mixture.rhoPhi
    # alphaEqn.H: ocCoeff each step, 0 (Euler) on the first step of a CrankNicolson run.
    oc_coeff = read_alpha_ddt_off_centring(state.runtime.mesh, controls.nAlphaSubCycles)
    phi_cn = state.ops.crank_nicolson_flux(mixture.phi, oc_coeff)

    def add_rho_phi(fraction: float, alpha_phi10: nn.ScalarSurfaceField) -> None:
        # alphaEqn.H, Euler ddt(rho,U): rhoPhi = alphaPhi10*(rho1 - rho2) + phiCN*rho2
        delta_rho = properties.rho1 - properties.rho2
        nfb.linear_combination(1.0, rho_phi, fraction * delta_rho, alpha_phi10, rho_phi)
        nfb.linear_combination(1.0, rho_phi, fraction * properties.rho2, phi_cn, rho_phi)

    rho_phi *= 0.0
    flux = VolumetricFlux(mixture.phi, phi_cn)
    sub_cycled_alpha_eqn(state.ops, state.fields, flux, controls, add_rho_phi)


@mulesNeoN.operation()
@MulesFvSchemes.add(ddt="ddt(alpha)", div=["div(phi,alpha)", "div(phirb,alpha)"], grad="nHat")
@MulesFvSolution.add("alpha.water", backend="ginkgo")
def alpha_advection(
    mixture: Annotated[MixtureFields, "models"],
    mules_state: Annotated[MulesNeoNState, "models"],
) -> FieldUpdates:
    """Advance alpha1 by MULES, then rhoPhi, rho and the mixture nu (interFoam.C's alpha block)."""
    rho, properties = mixture.rho, mules_state.properties
    # ddt(rho, U) reads rho.oldTime(): the density at the start of this time step.
    nn.rotate_old_times(rho)
    _advance_alpha(mules_state, mixture)
    nfb.update_mixture_density(mixture.alpha1, properties.rho1, properties.rho2, rho)
    # mixture.correct() after alphaEqnSubCycle.H: calcNu on the new alpha1.
    nfb.update_mixture_viscosity(mixture.alpha1, properties, mixture.nu)
    return FieldUpdates(
        {"alpha1": mixture.alpha1, "rho": rho, "nu": mixture.nu, "rhoPhi": mixture.rhoPhi}
    )
