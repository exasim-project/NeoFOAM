# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""MULES alpha advection on NeoN: interFoam's alphaEqnSubCycle.H plus the mixture update."""

from contextlib import closing
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Optional

import neon._neon as nn

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.mules import (
    AlphaControls,
    AlphaFluxes,
    MulesAlphaControlsConfig,
    PhaseFractions,
    VolumetricFlux,
    read_alpha_ddt_off_centring,
    read_mules_alpha_controls,
    sub_cycled_alpha_eqn,
)
from neofoam.algorithms.mules.neon import NeoNMulesOps, read_neon_mules_controls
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
from neofoam.framework.initialization import field, model
from neofoam.framework.model import Model
from neofoam.framework.operations import Operation, Operations, SequentialOp
from neofoam.framework.types import OperationMetadata

from .._schemes import _check_linear_interpolation, _load_schemes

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


# Surfaced through configurations(solver); the build loads the schemes to refuse what is
# not implemented.
MulesFvSchemes = mulesNeoN.config(_KernelFvSchemes)
MulesFvSolution = mulesNeoN.config(fvSolution)
mulesNeoN.config(MulesAlphaControlsConfig)
# createFields.H's rhoPhi, which the build interpolates linearly.
MulesFvSchemes.add(interpolation="interpolate(rho)")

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

    Use it through the ``mixture`` model: alpha1, the volumetric flux ``phi``, the mixture
    density ``rho`` and viscosity ``nu``, and the mass flux ``rhoPhi``. The same field
    objects are in ``Context.fields``; every operation overwrites them in place, so the
    group is built once for the run. One time loop owns it.

    Example::

        def operation(mixture: Annotated[MixtureFields, "models"]) -> None: ...
    """

    alpha1: Any
    phi: Any
    rho: Any
    nu: Any
    rhoPhi: Any


@dataclass
class MulesNeoNState:
    """The alpha step's controls, ops and phase fluxes, built once for the run.

    Use it through the ``mules_state`` model of :data:`mulesNeoN`; the pybFoam solver keeps
    its own state. The controls are read once: unlike alphaEqn.H, a changed ``fvSolution`` is
    not picked up during the run. ``rho_phi_sum`` exists only when sub-cycling. Not
    thread-safe: one time loop owns it.

    Example::

        def operation(mules_state: Annotated[MulesNeoNState, "models"]) -> None: ...
    """

    ops: NeoNMulesOps
    controls: AlphaControls
    mesh: Any
    fluxes: AlphaFluxes
    # nfb.TwoPhaseTransportProperties of constant/transportProperties
    properties: Any
    rho_phi_sum: Optional[Any] = None


@mulesNeoN.build
def build(self: Any) -> list[Any]:
    """alpha1, phi, rho, the mixture nu and rhoPhi of createFields.H, and the MULES state."""

    def create_alpha1(ctx: dict[str, Any]) -> Any:
        phase1 = ctx["models.phase_properties"].phase1
        return nfb.read_scalar_volume_field(ctx["_neon_runtime"], f"alpha.{phase1}")

    def create_phi(ctx: dict[str, Any]) -> Any:
        return nfb.create_phi(ctx["_neon_runtime"], "U")

    def create_rho(ctx: dict[str, Any]) -> Any:
        properties = ctx["models.phase_properties"]
        rho = nfb.create_registered_scalar_volume_field(ctx["_neon_runtime"], "rho", 0.0)
        nfb.update_mixture_density(ctx["fields.alpha1"], properties.rho1, properties.rho2, rho)
        return rho

    def create_nu(ctx: dict[str, Any]) -> Any:
        properties = ctx["models.phase_properties"]
        nu = nfb.create_uniform_volume_field(ctx["_neon_runtime"], "nu", 0.0)
        nfb.update_mixture_viscosity(ctx["fields.alpha1"], properties, nu)
        return nu

    def create_rho_phi(ctx: dict[str, Any]) -> Any:
        # createFields.H: interpolate(rho)*phi of the flux as read, before any projection.
        _check_linear_interpolation(_load_schemes(MulesFvSchemes), ["interpolate(rho)"])
        # The name is the div(rhoPhi,U) scheme key of the momentum equation.
        rho_phi = nfb.linear_interpolate(ctx["_neon_runtime"], ctx["fields.rho"])
        nfb.multiply(rho_phi, ctx["fields.phi"], rho_phi)
        rho_phi.name = "rhoPhi"
        return rho_phi

    def create_mixture(ctx: dict[str, Any]) -> MixtureFields:
        return MixtureFields(
            *(ctx[f"fields.{name}"] for name in ("alpha1", "phi", "rho", "nu", "rhoPhi"))
        )

    def create_state(ctx: dict[str, Any]) -> MulesNeoNState:
        alpha1 = ctx["fields.alpha1"]
        phi = ctx["fields.phi"]
        runtime = ctx["_neon_runtime"]
        properties = ctx["models.phase_properties"]
        alpha_controls = read_mules_alpha_controls(alpha1.name)
        kernel_controls = read_neon_mules_controls(alpha1.name, alpha_controls)
        controls = alpha_controls.loop_controls()
        # The sub-cycle passes' rhoPhi sum, which a single pass does not need.
        sub_cycled = controls.n_alpha_sub_cycles > 1
        return MulesNeoNState(
            # The compression reads the ops' own nHatf; surface tension reads models.interface.
            ops=NeoNMulesOps(ctx["_foam_time"], runtime, alpha1, phi, kernel_controls),
            controls=controls,
            mesh=runtime.mesh,
            # createAlphaFluxes.H's persistent phase fluxes, overwritten every corrector.
            fluxes=AlphaFluxes(phi * 0.0, phi * 0.0),
            properties=properties,
            rho_phi_sum=ctx["fields.rhoPhi"] * 1.0 if sub_cycled else None,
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
        field("phi", create_phi, depends_on=["_neon_runtime", "fields.U"], write=True),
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
                "fields.rhoPhi",
                "models.phase_properties",
            ],
        ),
    ]


def _rho_phi_of_pass(state: MulesNeoNState, alpha_phi10: Any, phi_cn: Any, rho_phi: Any) -> None:
    """alphaEqn.H's ``rhoPhi = alphaPhi10*(rho1 - rho2) + phiCN*rho2`` (Euler ``ddt(rho,U)``)."""
    rho1, rho2 = state.properties.rho1, state.properties.rho2
    nfb.linear_combination(rho1 - rho2, alpha_phi10, rho2, phi_cn, rho_phi)


def _advance_alpha(state: MulesNeoNState, mixture: MixtureFields) -> None:
    """alphaEqnSubCycle.H without the final ``rho`` update: alpha1 and rhoPhi."""
    # alphaEqn.H: ocCoeff each step, 0 (Euler) on the first step of a CrankNicolson run.
    oc_coeff = read_alpha_ddt_off_centring(state.mesh, state.controls.n_alpha_sub_cycles)
    flux = VolumetricFlux(mixture.phi, state.ops.crank_nicolson_flux(oc_coeff))
    passes = sub_cycled_alpha_eqn(
        state.ops, PhaseFractions(mixture.alpha1), flux, state.controls, state.fluxes
    )
    with closing(passes):
        if state.rho_phi_sum is None:
            for _, alpha_phi10 in passes:
                _rho_phi_of_pass(state, alpha_phi10, flux.phi_cn, mixture.rhoPhi)
            return
        rho_phi_sum = state.rho_phi_sum
        for pass_index, (fraction, alpha_phi10) in enumerate(passes):
            _rho_phi_of_pass(state, alpha_phi10, flux.phi_cn, mixture.rhoPhi)
            # The first pass starts the sum, so the previous step's sum is never read.
            if pass_index == 0:
                nfb.linear_combination(fraction, mixture.rhoPhi, 0.0, mixture.rhoPhi, rho_phi_sum)
            else:
                nfb.linear_combination(1.0, rho_phi_sum, fraction, mixture.rhoPhi, rho_phi_sum)
    mixture.rhoPhi.assign(rho_phi_sum)


@mulesNeoN.operation(operation_number="2.0")
@MulesFvSchemes.add(ddt="ddt(alpha)", div=["div(phi,alpha)", "div(phirb,alpha)"], grad="nHat")
@MulesFvSolution.add("alpha.water", backend="ginkgo")
def alpha_advection(
    mixture: Annotated[MixtureFields, "models"],
    mules_state: Annotated[MulesNeoNState, "models"],
) -> FieldUpdates:
    """Advance alpha1 by MULES, then rhoPhi, rho and the mixture nu (interFoam.C's alpha block)."""
    state, rho = mules_state, mixture.rho
    # ddt(rho, U) reads rho.oldTime(): the density at the start of this time step.
    nn.rotate_old_times(rho)
    _advance_alpha(state, mixture)
    properties = state.properties
    nfb.update_mixture_density(mixture.alpha1, properties.rho1, properties.rho2, rho)
    # mixture.correct() after alphaEqnSubCycle.H: calcNu on the new alpha1.
    nfb.update_mixture_viscosity(mixture.alpha1, properties, mixture.nu)
    return FieldUpdates(
        {"alpha1": mixture.alpha1, "rho": rho, "nu": mixture.nu, "rhoPhi": mixture.rhoPhi}
    )


@mulesNeoN.operation_collection
def collected_operations(self: Any) -> Operations:
    """Expose ``alpha_advection`` (the collection path bypasses the default wrapping)."""
    model_ops = Operations()
    model_ops.add(
        Operation(
            func=SequentialOp(mulesNeoN.wrap_operation(alpha_advection, self)),
            metadata=OperationMetadata(
                op_name="alpha_advection", depends_on=[], shape="box", color="lightgreen"
            ),
        )
    )
    return model_ops
