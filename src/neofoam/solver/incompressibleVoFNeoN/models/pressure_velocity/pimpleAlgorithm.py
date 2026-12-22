# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""interFoam's UEqn.H and pEqn.H on NeoN, laminar, with gravity and surface tension."""

from dataclasses import dataclass
from typing import Annotated, Any, Optional

import neon._neon as nn
import pybFoam as pyf

import neofoam.neofoam_bindings as nfb
from neofoam.algorithms import correct_phi
from neofoam.algorithms.pressure_velocity.neon import (
    hydrostatic_pressure,
    p_rgh_equation,
    report_continuity_errors,
)
from neofoam.fields import Scalar, Vector
from neofoam.foam import fvSchemes, fvSolution
from neofoam.foam.supported_schemes import require_scheme
from neofoam.framework.context import FieldUpdates
from neofoam.framework.initialization import InitStep, field, model
from neofoam.framework.model import Model, ModelRuntime
from neofoam.io import OF, IOStrategy
from neofoam.linear_solvers.ginkgo.preconditioners import Ic
from neofoam.solver.incompressibleVoF.configs import (
    P_RGH_BCS,
    VELOCITY_BCS,
    TurbulencePropertiesConfig,
)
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

_P_RGH_SOLVERS = ("p_rgh", "p_rghFinal")


class _PressureFvSolution(fvSolution):
    """``fvSolution`` whose starter preconditions ``p_rgh`` with what this solver accepts."""

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        defaults: dict[str, Any] = dict(super().form_defaults() or {})
        for name in _P_RGH_SOLVERS:
            defaults["solvers"][name]["preconditioner"] = "diagonal"
        return defaults


PimpleFvSolution = pimpleVoFNeoN.config(_PressureFvSolution)
# Solved by the start-up flux projection, in OpenFOAM.
PimpleFvSolution.add("pcorr")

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
    allowed_bcs=VELOCITY_BCS,
    write=True,
)
pimpleVoFNeoN.field(
    "p_rgh",
    dimensions=[1, -1, -2, 0, 0, 0, 0],
    value_type=Scalar,
    allowed_bcs=P_RGH_BCS,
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


def _check_p_rgh_preconditioner() -> None:
    """Refuse Ginkgo's Ic, which DIC runs as: it takes roots of p_rgh's negative diagonal."""
    solvers = PimpleFvSolution.load().solvers or {}
    for name in _P_RGH_SOLVERS:
        preconditioner = getattr(solvers[name], "preconditioner", None)
        # DIC loads as the Ic plugin, a bare Ginkgo name as written.
        if preconditioner == "Ic" or isinstance(preconditioner, Ic):
            raise NotImplementedError(
                f"incompressibleVoFNeoN: solvers/{name}/preconditioner DIC (Ginkgo's Ic) needs a "
                "positive definite matrix, which the p_rgh equation is not; use diagonal"
            )


def _check_no_pressure_reference(runtime: nfb.RunTime) -> None:
    """A closed domain needs p_rgh levelling (pEqn.H's setReference), which is not ported."""
    _cell, _value, needs_reference = nfb.set_ref_cell(runtime, "p_rgh", "PIMPLE")
    if needs_reference:
        raise NotImplementedError(
            "incompressibleVoFNeoN: p_rgh needs a pressure reference (no fixed-value patch); "
            "closed domains are not implemented"
        )


def _check_case_and_read_controls() -> VofNeoNPimpleAlgorithmConfig:
    """The ``PIMPLE`` dict, after refusing the case settings this solver does not run."""
    _check_laminar()
    _check_schemes()
    _check_p_rgh_preconditioner()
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


def _project_initial_flux(
    runtime: nfb.RunTime, phi: nn.ScalarSurfaceField, n_non_orthogonal: int
) -> float:
    """initCorrectPhi.H: make the ``phi`` built from ``U`` divergence-free; its continuity error.

    One solve before the time loop, so it runs in OpenFOAM on the fields as read. Unlike
    interFoam, a ``phi`` file is taken as written: projecting it again would move a restart
    off the run it continues, by the solver tolerance.
    """

    def projected_flux() -> pyf.surfaceScalarField:
        U = pyf.volVectorField.read_field(runtime.mesh, "U", register=False)
        p_rgh = pyf.volScalarField.read_field(runtime.mesh, "p_rgh", register=False)
        rAUf = pyf.dimensionedScalar(pyf.Word("rAUf"), pyf.dimTime / pyf.dimDensity, 1.0)
        flux = pyf.surfaceScalarField(pyf.fvc.flux(U))
        correct_phi(U, flux, p_rgh, rAUf, n_non_orthogonal)
        return flux

    foam_phi = pyf.surfaceScalarField.read_field(runtime.mesh, "phi", default=projected_flux)
    phi.assign(nfb.surface_scalar_field_from_foam(runtime, foam_phi))
    return report_continuity_errors(phi, runtime, 0.0)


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
        controls = _check_case_and_read_controls()
        cumulative_cont_err = _project_initial_flux(
            runtime, ctx["fields.phi"], controls.nNonOrthogonalCorrectors
        )
        return PimpleVoFState(
            controls=controls,
            p_rgh_relaxation_factor=relaxation.field_factor("p_rgh", True),
            forces=SurfaceForces(ctx["models.phase_properties"].sigma, ctx["fields.phi"], runtime),
            nut=nfb.create_uniform_volume_field(runtime, "nut", 0.0),
            grad_op=nfb.GradScheme(runtime, "U"),
            runtime=runtime,
            mag_sf=nfb.mag_sf(runtime),
            cumulative_cont_err=cumulative_cont_err,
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
            # createFields.H builds rhoPhi from phi before its projection; a closed domain is
            # refused with p_rgh.
            depends_on=[
                "_neon_runtime",
                "models.phase_properties",
                "fields.phi",
                "fields.rhoPhi",
                "fields.p_rgh",
            ],
        ),
    ]


@pimpleVoFNeoN.operation()
def rotate_old_times(
    U: nn.VectorVolumeField, mixture: Annotated[MixtureFields, "models"]
) -> FieldUpdates:
    """Store U, rho and phi as their old times, the values ddt(rho, U) and ddtCorr read.

    Step it once per time step, after ``increment_time`` and before ``alpha_advection``.

    Example::

        time_builder.step(loop_ops["increment_time"])
        time_builder.step(pimple_ops["rotate_old_times"])
    """
    nn.rotate_old_times(U)
    nn.rotate_old_times(mixture.rho)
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
    # alpha1 and rho stay fixed through the correctors, and so does the force; a ported
    # momentum predictor would need it before ``momentum``.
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
