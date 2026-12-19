# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""interFoam's UEqn.H and pEqn.H on NeoN, laminar, with gravity and surface tension."""

from dataclasses import dataclass
from typing import Annotated, Any, Optional

import neon._neon as nn

import neofoam.neofoam_bindings as nfb
from neofoam.algorithms.pressure_velocity.neon import (
    hydrostatic_pressure,
    p_rgh_equation,
    report_continuity_errors,
)
from neofoam.fields import (
    CalculatedBC,
    CyclicBC,
    EmptyBC,
    FixedFluxPressureBC,
    FixedValueBC,
    GenericBC,
    InletOutletBC,
    NoSlipBC,
    PressureInletOutletVelocityBC,
    Scalar,
    SlipBC,
    SymmetryBC,
    SymmetryPlaneBC,
    Vector,
    ZeroGradientBC,
)
from neofoam.foam import fvSchemes, fvSolution
from neofoam.foam.supported_schemes import require_scheme
from neofoam.framework.context import FieldUpdates
from neofoam.framework.initialization import InitStep, field, model
from neofoam.framework.model import Model, ModelRuntime
from neofoam.io import OF, IOStrategy
from neofoam.solver.incompressibleVoF.configs import TurbulencePropertiesConfig
from neofoam.solver.incompressibleVoF.models.pressure_velocity.control_factory import (
    VofPimpleAlgorithmConfig,
)

from ..alpha_advection.mules import MixtureFields
from ..surface_forces import SurfaceForces

__all__ = [
    "PimpleVoFState",
    "PressureFields",
    "VofNeoNPimpleAlgorithmConfig",
    "pimpleVoFNeoN",
]

pimpleVoFNeoN = Model("PimpleVoFNeoN")

PimpleFvSchemes = pimpleVoFNeoN.config(fvSchemes)
PimpleFvSolution = pimpleVoFNeoN.config(fvSolution)

_LINEAR = nn.TokenList(["linear"])

# What createFields.H (rhoPhi), interfaceProperties and pEqn.H interpolate, linear on NeoN.
_LINEAR_INTERPOLATIONS = (
    "interpolate(rho)",
    "interpolate(nHat)",
    "interpolate((sigma*interfaceProperties:K))",
    "interpolate(rAU)",
    "flux(HbyA)",
    "interpolate((rho*rAU))",
)


@IOStrategy(OF("system/fvSolution", subdict="PIMPLE"))
class VofNeoNPimpleAlgorithmConfig(VofPimpleAlgorithmConfig):
    """The ``PIMPLE`` block as incompressibleVoFNeoN reads it, with ``pimpleControl``'s defaults.

    ``nCorrectors`` defaults to OpenFOAM's 1; the shared config's 2 serves the single-phase
    solvers. The solver runs ``momentumPredictor no``, ``nOuterCorrectors 1`` and
    ``frozenFlow no`` only, and refuses the rest at build.

    Example::

        controls = VofNeoNPimpleAlgorithmConfig.load(validate=False)
        controls.nCorrectors
    """

    nCorrectors: int = 1

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        """The OpenFOAM defaults with ``momentumPredictor no``, the predictor not being ported."""
        defaults = cls.model_construct().model_dump(by_alias=True, exclude_none=True)
        return {**defaults, "momentumPredictor": False}


pimpleVoFNeoN.config(VofNeoNPimpleAlgorithmConfig)

pimpleVoFNeoN.field(
    "U",
    dimensions=[0, 1, -1, 0, 0, 0, 0],
    value_type=Vector,
    allowed_bcs=[
        NoSlipBC,
        FixedValueBC,
        ZeroGradientBC,
        SlipBC,
        InletOutletBC,
        PressureInletOutletVelocityBC,
        EmptyBC,
        SymmetryBC,
        SymmetryPlaneBC,
        CyclicBC,
        GenericBC,
    ],
    write=True,
)
pimpleVoFNeoN.field(
    "p_rgh",
    dimensions=[1, -1, -2, 0, 0, 0, 0],
    value_type=Scalar,
    allowed_bcs=[
        FixedFluxPressureBC,
        FixedValueBC,
        ZeroGradientBC,
        InletOutletBC,
        CalculatedBC,
        EmptyBC,
        SymmetryBC,
        SymmetryPlaneBC,
        CyclicBC,
        GenericBC,
    ],
    write=True,
)


@dataclass
class PimpleVoFState:
    """What the PIMPLE operations share for the run.

    Use it through the ``pimple_state`` model. ``nut`` is the laminar stress's turbulent
    viscosity, zero; ``cumulative_cont_err`` is the running continuity error.

    Example::

        def operation(pimple_state: Annotated[PimpleVoFState, "models"]) -> None: ...
    """

    controls: VofNeoNPimpleAlgorithmConfig
    p_rgh_relaxation_factor: float
    forces: SurfaceForces
    nut: nn.ScalarVolumeField
    grad_op: nfb.GradScheme
    runtime: nfb.RunTime
    mag_sf: nn.ScalarSurfaceField
    cumulative_cont_err: float = 0.0


@dataclass(frozen=True)
class PressureFields:
    """``p_rgh``, the static pressure ``p`` and the gravity heads ``gh``/``ghf``.

    Use it through the ``pressure_fields`` model; the same field objects are in
    ``Context.fields``.

    Example::

        def operation(pressure_fields: Annotated[PressureFields, "models"]) -> None: ...
    """

    p_rgh: nn.ScalarVolumeField
    p: nn.ScalarVolumeField
    gh: nn.ScalarVolumeField
    ghf: nn.ScalarSurfaceField


def _check_laminar() -> None:
    """Refuse a RAS or LES case: the stress is the laminar mixture's (nut = 0)."""
    simulation_type = TurbulencePropertiesConfig.load(validate=False).simulationType
    if simulation_type != "laminar":
        raise NotImplementedError(
            f"incompressibleVoFNeoN supports laminar only (simulationType {simulation_type}); "
            "turbulence is planned for 0.5"
        )


def _check_schemes() -> None:
    """Refuse a ddt(rho,U) other than Euler and a non-linear interpolation this port evaluates."""
    # NeoN would name an unknown scheme only in the time loop; the typed load does it here.
    PimpleFvSchemes.load()
    # rhoPhi is alphaEqn.H's Euler branch.
    require_scheme("ddtSchemes", "ddt(rho,U)", "Euler")
    for key in _LINEAR_INTERPOLATIONS:
        require_scheme("interpolationSchemes", key, "linear")


def _check_no_pressure_reference(runtime: nfb.RunTime) -> None:
    """A closed domain needs p_rgh levelling (pEqn.H's setReference), which is not ported."""
    _cell, _value, needs_reference = nfb.set_ref_cell(runtime, "p_rgh", "PIMPLE")
    if needs_reference:
        raise NotImplementedError(
            "incompressibleVoFNeoN: p_rgh needs a pressure reference (no fixed-value patch); "
            "closed domains are not implemented"
        )


def _read_controls() -> VofNeoNPimpleAlgorithmConfig:
    """The ``PIMPLE`` dict, after refusing the case settings this solver does not run."""
    _check_laminar()
    _check_schemes()
    controls = VofNeoNPimpleAlgorithmConfig.load(validate=False)
    if controls.momentumPredictor:
        raise NotImplementedError(
            "incompressibleVoFNeoN: momentumPredictor yes is not implemented; set it to no"
        )
    if controls.nOuterCorrectors != 1:
        raise NotImplementedError("incompressibleVoFNeoN: only nOuterCorrectors 1 is implemented")
    if controls.frozenFlow:
        raise NotImplementedError("incompressibleVoFNeoN: frozenFlow yes is not implemented")
    return controls


@pimpleVoFNeoN.build
def build(self: ModelRuntime) -> list[InitStep]:
    """U, p_rgh, gh/ghf, the static pressure p and the PIMPLE state."""

    def create_p_rgh(ctx: dict[str, Any]) -> nn.ScalarVolumeField:
        runtime = ctx["_neon_runtime"]
        p_rgh = nfb.read_scalar_volume_field(runtime, "p_rgh")
        _check_no_pressure_reference(runtime)
        return p_rgh

    def create_p(ctx: dict[str, Any]) -> nn.ScalarVolumeField:
        p = nfb.create_uniform_volume_field(ctx["_neon_runtime"], "p", 0.0)
        hydrostatic_pressure(p, ctx["fields.p_rgh"], ctx["fields.rho"], ctx["fields.gh"])
        return p

    def create_pressure_fields(ctx: dict[str, Any]) -> PressureFields:
        return PressureFields(*(ctx[f"fields.{name}"] for name in ("p_rgh", "p", "gh", "ghf")))

    def create_state(ctx: dict[str, Any]) -> PimpleVoFState:
        runtime = ctx["_neon_runtime"]
        # nOuterCorrectors 1 makes the only pass final: p_rgh.relax() takes p_rghFinal alone,
        # no relaxation without it.
        relaxation = PimpleFvSolution.load_relaxation_factors()
        return PimpleVoFState(
            controls=_read_controls(),
            p_rgh_relaxation_factor=relaxation.field_factor("p_rgh", True),
            forces=SurfaceForces(ctx["models.phase_properties"].sigma, ctx["fields.phi"], runtime),
            nut=nfb.create_uniform_volume_field(runtime, "nut", 0.0),
            grad_op=nfb.GradScheme(runtime, "U"),
            runtime=runtime,
            mag_sf=nfb.mag_sf(runtime),
        )

    return [
        field(
            "U",
            lambda ctx: nfb.read_vector_volume_field(ctx["_neon_runtime"], "U"),
            depends_on=["_neon_runtime"],
            write=True,
        ),
        field("p_rgh", create_p_rgh, depends_on=["_neon_runtime"], write=True),
        field("gh", lambda ctx: nfb.create_gh(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]),
        field(
            "ghf", lambda ctx: nfb.create_ghf(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]
        ),
        field("p", create_p, depends_on=["fields.p_rgh", "fields.rho", "fields.gh"], write=True),
        model(
            "pressure_fields",
            create_pressure_fields,
            depends_on=["fields.p_rgh", "fields.p", "fields.gh", "fields.ghf"],
        ),
        model(
            "pimple_state",
            create_state,
            depends_on=["_neon_runtime", "models.phase_properties", "fields.phi"],
        ),
    ]


@pimpleVoFNeoN.operation()
def rotate_old_times(
    U: nn.VectorVolumeField, mixture: Annotated[MixtureFields, "models"]
) -> FieldUpdates:
    """Store U and phi as their old times, the values ddt(rho, U) and ddtCorr read.

    Step it once per time step, after ``increment_time`` and before ``continuity`` writes them.

    Example::

        time_builder.step(loop_ops["increment_time"])
        time_builder.step(pimple_ops["rotate_old_times"])
    """
    nn.rotate_old_times(U)
    nn.rotate_old_times(mixture.phi)
    return FieldUpdates({})


@pimpleVoFNeoN.operation()
@PimpleFvSchemes.add(
    ddt="ddt(rho,U)",
    div=["div(rhoPhi,U)", "div(((rho*nuEff)*dev2(T(grad(U)))))"],
    grad="grad(U)",
    laplacian="laplacian((rho*nuEff),U)",
)
# U is assembled, never solved (momentumPredictor no): no UFinal is needed.
@PimpleFvSolution.add("U", backend="ginkgo", final_required=False)
@PimpleFvSolution.relax("U", kind="equations")
def momentum(
    U: nn.VectorVolumeField,
    mixture: Annotated[MixtureFields, "models"],
    pimple_state: Annotated[PimpleVoFState, "models"],
) -> FieldUpdates:
    """Assemble interFoam's UEqn (no predictor solve: momentumPredictor no)."""
    # divDevRhoReff of the laminar model: nuEff = nu (calcNu), the coefficient rho*nu.
    rho_nu = mixture.rho * mixture.nu
    rho_nu_f = nn.exp.interpolate(rho_nu, _LINEAR)
    # NeoN looks the laplacian scheme up by its coefficient's name: interFoam's key.
    rho_nu_f.name = "(rho*nuEff)"
    grad_u = pimple_state.grad_op.grad_tensor(U)

    UEqn = nfb.PDESolverVec3(
        nn.imp.ddt(mixture.rho, U)
        + nn.imp.div(mixture.rhoPhi, U)
        - nn.imp.laplacian(rho_nu_f, U)
        + nfb.viscous_stress(rho_nu, pimple_state.nut, grad_u),
        U,
        pimple_state.runtime,
    )
    UEqn.set_final_iter(True)
    UEqn.relax()
    UEqn.assemble_and_relax()
    return FieldUpdates({"UEqn": UEqn, "U": U})


@pimpleVoFNeoN.operation(depends_on=["momentum"])
@PimpleFvSchemes.add(
    laplacian="laplacian(rAUf,p_rgh)",
    grad="grad(rho)",
    interpolation=["flux(U)", *_LINEAR_INTERPOLATIONS],
    snGrad=["snGrad(p_rgh)", "snGrad(rho)", "snGrad(alpha.water)"],
)
@PimpleFvSolution.add("p_rgh", backend="ginkgo")
@PimpleFvSolution.relax("p_rgh", kind="fields")
def continuity(
    U: nn.VectorVolumeField,
    UEqn: nfb.PDESolverVec3,
    mixture: Annotated[MixtureFields, "models"],
    pressure_fields: Annotated[PressureFields, "models"],
    pimple_state: Annotated[PimpleVoFState, "models"],
) -> FieldUpdates:
    """The p_rgh correctors of pEqn.H, then ``p = p_rgh + rho*gh``."""
    state, runtime = pimple_state, pimple_state.runtime
    rho, phi, p_rgh = mixture.rho, mixture.phi, pressure_fields.p_rgh
    n_correctors = state.controls.nCorrectors
    n_non_orthogonal = state.controls.nNonOrthogonalCorrectors
    prev_p_rgh = nfb.field_relaxation_snapshot(p_rgh)
    # alpha1 and rho stay fixed through the correctors, and so does the force.
    state.forces.update(mixture.alpha1, rho, pressure_fields.ghf)

    for corrector in range(n_correctors):
        rAU, hByA = nfb.compute_rau_and_hbya(UEqn)
        rAUf = nn.exp.interpolate(rAU, _LINEAR)
        nfb.constrain_hbya(U, p_rgh, hByA)
        phig = state.forces.face_force * rAUf * state.mag_sf
        # The ddtCorr weight is interpolate(rho*rAU); phig and the laplacian take plain rAUf.
        phiHbyA = (
            nfb.exp.flux(hByA)
            + nn.exp.interpolate(rho * rAU, _LINEAR)
            * nfb.ddt_flux_corr(U, phi, runtime.dt, UEqn.ddt_scheme())
            + phig
        )
        # After phig: the fixedFluxPressure gradient balances the face-force flux at the walls.
        nfb.constrain_pressure(p_rgh, U, phiHbyA, rAUf)
        for non_orthogonal in range(n_non_orthogonal + 1):
            p_rghEqn = p_rgh_equation(p_rgh, rAUf, phiHbyA, runtime)
            final_non_orthogonal = non_orthogonal == n_non_orthogonal
            # p_rgh.select(pimple.finalInnerIter()): p_rghFinal on the very last solve only.
            p_rghEqn.set_final_iter(corrector == n_correctors - 1 and final_non_orthogonal)
            p_rghEqn.solve()
            p_rgh.correct_boundary_conditions()
            if final_non_orthogonal:
                phi[:] = phiHbyA - nfb.flux(p_rghEqn)
                nfb.relax(p_rgh, prev_p_rgh, state.p_rgh_relaxation_factor)
                # as pEqn.H: the momentum corrector takes the flux of the relaxed p_rgh
                nfb.update_velocity_buoyant(hByA, rAU, phig - nfb.flux(p_rghEqn), rAUf, U)
                U.correct_boundary_conditions()
        state.cumulative_cont_err = report_continuity_errors(
            phi, runtime, state.cumulative_cont_err
        )
    hydrostatic_pressure(pressure_fields.p, p_rgh, rho, pressure_fields.gh)
    return FieldUpdates({"U": U, "phi": phi, "p_rgh": p_rgh, "p": pressure_fields.p})
