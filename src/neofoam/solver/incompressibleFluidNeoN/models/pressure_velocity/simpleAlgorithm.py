# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``param.annotation is Context`` / ``Annotated[..., "models"]`` live.

"""SIMPLE (steady state) pressure-velocity coupling backed by NeoN.

Port of ``simpleFoam``'s loop body (``UEqn.H`` / ``pEqn.H``) mirroring
the pybFoam ``incompressibleFluid`` SIMPLE spec: one solver "time step"
is one SIMPLE outer iteration. The momentum equation carries no ddt
operator (the case's ``ddtSchemes`` is ``steadyState``; the C++
turbulence transports read the same scheme and no-op their ddt via
``DdtScheme::SteadyState``), the momentum matrix opts into the
``relaxationFactors.equations`` under-relaxation via ``UEqn.relax()``, and
the pressure field is explicitly relaxed after the corrector
(``relaxationFactors.fields``), exactly as in simpleFoam.

Differences from the pybFoam SIMPLE spec, both no-ops for the supported
case class (an open domain whose outlet fixes the pressure level):

* no ``adjustPhi`` — the NeoN stack has no equivalent; a closed domain
  (all-Neumann pressure) would need it for a consistent pressure RHS;
* no ``constrainPressure`` — relevant only for ``fixedFluxPressure``-type
  BCs, which the NeoN pressure field does not carry here.

SIMPLEC (``consistent yes``) builds the pressure equation on the
consistent reciprocal diagonal ``rAtU = 1/(1/rAU - UEqn.H1())`` with the
matching ``phiHbyA`` / ``HbyA`` corrections, mirroring the ``consistent``
branch of ``pEqn.H``. Such a case normally omits
``relaxationFactors.fields.p``, which leaves the explicit pressure
relaxation a no-op (factor 1), as ``p.relax()`` is in OpenFOAM.
"""

from pathlib import Path
from typing import Annotated, Callable, cast

import neon._neon as nn  # NeoN Python bindings

import neofoam.neofoam_bindings as nfb  # NeoFOAM Python bindings
from neofoam.algorithms import PressureReference
from neofoam.fields import (
    CalculatedBC,
    CyclicBC,
    EmptyBC,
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
from neofoam.foam.algorithm_configs import SimpleAlgorithmConfig
from neofoam.foam.fv_configs import RelaxationFactors
from neofoam.framework.annotations import Model
from neofoam.framework.context import Context, FieldUpdates
from neofoam.framework.initialization import InitStep, field, model
from neofoam.framework.model import BoundExtension, ModelRuntime
from neofoam.framework.operations import (
    IterativeOp,
    Operation,
    Operations,
    SequentialOp,
)
from neofoam.framework.types import OperationMetadata
from neofoam.io import Label
from neofoam.solver.pisoControl import PisoControl
from neofoam.turbulence.native import NeoNHandle

from ..incompressibleFluidNeoNModel import ModelSpec
from .extension import momentum_extension, pressure_extension

# simpleFoam's laplacian(rAtU, p) interpolates rAtU with the laplacian's own linear scheme.
_LINEAR = nn.TokenList(["linear"])

simple = ModelSpec("Simple")

# Per-spec fvSchemes / fvSolution slices — schema-only (see pimpleAlgorithm:
# at run time the NeoN runtime maps the on-disk dicts instead).
SimpleFvSchemes = simple.config(fvSchemes)
SimpleFvSolution = simple.config(fvSolution)

# Optional SIMPLE control keys: the corrector count, and those ``set_ref_cell`` reads.
SimpleFvSolution.add_controls(
    "SIMPLE", nNonOrthogonalCorrectors=Label, pRefCell=Label, pRefValue=float
)

# 0/<name> field declarations (same arm sets as the PIMPLE spec; the actual
# NeoN reads are emitted by ``@simple.build`` below).
simple.field(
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
simple.field(
    "p",
    dimensions=[0, 2, -2, 0, 0, 0, 0],
    value_type=Scalar,
    allowed_bcs=[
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


def _reduce_u(stats: nn.SolverStats) -> tuple[float, float]:
    """Max-component reduction: Ux/Uy/Uz entries -> one {init, final} pair."""
    mi = 0.0
    mf = 0.0
    for e in stats.entries:
        mi = max(mi, e.initial_residual)
        mf = max(mf, e.final_residual)
    return (mi, mf)


class SimpleState:
    """Per-run SIMPLE loop state shared across the solver operations.

    ``piso`` supplies the self-resetting non-orthogonal corrector loop and
    the momentumPredictor flag (SIMPLE has exactly one pressure correction,
    so its PISO-corrector count is never used). ``consistent`` selects the
    SIMPLEC pressure correction. ``residuals`` is reported per step;
    ``outer_open`` gates the one-pass inner loop.
    """

    def __init__(self, piso: PisoControl, consistent: bool) -> None:
        self.piso = piso
        self.consistent = consistent
        self.residuals: dict[str, tuple[float, float]] = {}
        self.cumulative_cont_err: float = 0.0
        self.outer_open: bool = True


def _build_simple_state(controls: SimpleAlgorithmConfig) -> SimpleState:
    """The SIMPLE loop state of the case's ``SIMPLE`` control block."""
    piso = PisoControl(
        n_correctors=1,
        n_non_orthogonal_correctors=controls.nNonOrthogonalCorrectors,
        momentum_predictor=controls.momentumPredictor,
    )
    return SimpleState(piso, controls.consistent)


def _fv_solution_of(owner: ModelRuntime | ModelSpec) -> tuple[Path, str]:
    """The case and mesh region whose ``fvSolution`` the run of ``owner`` reads."""
    # owner is the run's runtime, or the spec itself (build_steps): the cwd's case then
    if isinstance(owner, ModelRuntime):
        return owner.config.case_dir, owner.config.mesh_region
    return Path("."), "region0"


@simple.build
def build(self: ModelRuntime | ModelSpec) -> list[InitStep]:
    """Lazy initializers for the NeoN SIMPLE state (see pimpleAlgorithm)."""

    def create_p(context: dict[str, object]) -> nn.ScalarVolumeField:
        return cast(
            nn.ScalarVolumeField, nfb.read_scalar_volume_field(context["_neon_runtime"], "p")
        )

    def create_u(context: dict[str, object]) -> nn.VectorVolumeField:
        return cast(
            nn.VectorVolumeField, nfb.read_vector_volume_field(context["_neon_runtime"], "U")
        )

    def create_phi(context: dict[str, object]) -> nn.ScalarSurfaceField:
        return cast(nn.ScalarSurfaceField, nfb.create_phi(context["_neon_runtime"], "U"))

    case_dir, mesh_region = _fv_solution_of(self)

    def create_field_relaxation(context: dict[str, object]) -> RelaxationFactors:
        return SimpleFvSolution.load_relaxation_factors(case_dir, mesh_region)

    def create_simple_state(context: dict[str, object]) -> SimpleState:
        config = SimpleAlgorithmConfig.load(case_dir=case_dir, mesh_region=mesh_region)
        return _build_simple_state(config)

    def create_pressure_reference(context: dict[str, object]) -> PressureReference:
        rt = context["_neon_runtime"]
        cell, value, needs_ref = nfb.set_ref_cell(rt, "p", "SIMPLE")
        return PressureReference(cell=cell, value=value, needs_ref=needs_ref)

    return [
        field("p", create_p, depends_on=["_neon_runtime"], write=True),
        field("U", create_u, depends_on=["_neon_runtime"], write=True),
        field("phi", create_phi, depends_on=["_neon_runtime", "fields.U"]),
        model("simple_state", create_simple_state, depends_on=["_neon_runtime"]),
        model("field_relaxation", create_field_relaxation),
        model(
            "pressure_reference",
            create_pressure_reference,
            depends_on=["_neon_runtime", "fields.p"],
        ),
    ]


def inner_loop(ctx: Context) -> bool:
    """One momentum+continuity pass per solver step (mirrors SimpleControl)."""
    state = ctx.models["simple_state"]
    if state.outer_open:
        state.outer_open = False
        return True
    state.outer_open = True
    return False


@simple.operation(operation_number="2.0")
def rotate_and_report(
    simple_state: Model[SimpleState],
    turbulence: Model[NeoNHandle],
) -> None:
    """Start-of-step bookkeeping: reset the per-step residual report.

    Steady state — no ddt operator reads an oldTime and simpleFoam prints no Courant
    number; the turbulence model rotates its transported fields as each iteration did
    before it moved the rotation out of its ``correct``.
    """
    simple_state.residuals = {}
    turbulence.rotate_old_times()


@simple.operation(operation_number="2.1")
@SimpleFvSchemes.add(
    div=["div(phi,U)", "div((nuEff*dev2(T(grad(U)))))"],
    grad="grad(U)",
    laplacian="laplacian(nuEff,U)",
)
@SimpleFvSolution.add("U", backend="ginkgo", final_required=False)
@SimpleFvSolution.relax("U", kind="equations")
def momentum(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    p: nn.ScalarVolumeField,
    simple_state: Model[SimpleState],
    turbulence: Model[NeoNHandle],
    schemes: Model[nn.Dictionary],
    nu_vol: Model[nn.ScalarVolumeField],
    neon_runtime: Model[nfb.RunTime],
    ext: Annotated[BoundExtension, momentum_extension],
) -> FieldUpdates:
    """Assemble (and optionally solve) the steady momentum equation.

    No ddt operator; ``UEqn.relax()`` opts this matrix into the
    ``relaxationFactors.equations`` under-relaxation applied during assembly.
    """
    state = simple_state

    # Snapshot p for the explicit field under-relaxation after the pressure
    # solve (consumed by continuity).
    prev_p = nfb.field_relaxation_snapshot(p)

    # as in UEqn.H: constrain the velocity before assembly — it feeds the
    # boundary coefficients of ``div(phi,U)``.
    ext.constrain(U)

    # grad(U) for the explicit dev2 viscous stress; kept alive via FieldUpdates.
    grad_u = nfb.exp.grad(U, schemes)

    UEqn = nfb.PDESolverVec3(
        nn.imp.div(phi, U)
        - nn.imp.laplacian(turbulence.nu_eff(), U)
        + nfb.viscous_stress(nu_vol, turbulence.nut(), grad_u)
        + ext.terms(U),
        U,
        neon_runtime,
    )
    # simpleFoam/UEqn.H: UEqn.relax() — the momentum matrix is the one SIMPLE
    # under-relaxes; the pressure equation below is deliberately left unrelaxed.
    UEqn.relax()

    if state.piso.momentum_predictor():
        stats_u = UEqn.solve_with_source(-1.0 * nn.exp.grad(p))
        state.residuals["U"] = _reduce_u(stats_u)
    else:
        # Relax unconditionally so computeRAUandHByA reads the relaxed diagonal.
        UEqn.assemble_and_relax()

    return FieldUpdates({"UEqn": UEqn, "prev_p": prev_p, "grad_u": grad_u, "U": U})


@simple.operation(operation_number="2.2", depends_on=["momentum"])
@SimpleFvSchemes.add(
    grad="grad(p)",
    laplacian="laplacian(rAUf,p)",
    interpolation=["flux(HbyA)", "interpolate(rAU)"],
    snGrad="snGrad(p)",
)
@SimpleFvSolution.add("p", backend="ginkgo", final_required=False)
@SimpleFvSolution.relax("p", kind="fields")
def continuity(
    U: nn.VectorVolumeField,
    p: nn.ScalarVolumeField,
    phi: nn.ScalarSurfaceField,
    UEqn: nfb.PDESolverVec3,
    prev_p: nfb.ScalarFieldRelaxationSnapshot,
    field_relaxation: Model[RelaxationFactors],
    simple_state: Model[SimpleState],
    schemes: Model[nn.Dictionary],
    pressure_reference: Model[PressureReference],
    neon_runtime: Model[nfb.RunTime],
    ext: Annotated[BoundExtension, pressure_extension],
) -> FieldUpdates:
    """The SIMPLE pressure correction: solve, flux + velocity update, p relax.

    Verbatim port of ``simpleFoam``'s ``pEqn.H`` (minus adjustPhi /
    constrainPressure — see the module docstring): plain ``flux(HbyA)``
    with no ddt flux correction, one pressure correction, explicit p
    field relaxation before the velocity update, and the ``consistent``
    (SIMPLEC) branch on ``rAtU``.
    """
    state = simple_state
    rt = neon_runtime
    p_ref_cell = pressure_reference.cell
    p_ref_value = pressure_reference.value
    needs_ref = pressure_reference.needs_ref

    rAU, hByA = nfb.compute_rau_and_hbya(UEqn)
    nfb.constrain_hbya(U, p, hByA)

    # SIMPLEC (``consistent yes``): rAtU absorbs the off-diagonal neighbour
    # coupling into the diagonal. For plain SIMPLE rAtU *is* rAU.
    rAtU = nfb.compute_ratu(UEqn, rAU) if state.consistent else rAU

    rAUf = nn.exp.interpolate(rAtU, _LINEAR)
    rAUf.name = "rAUf"

    phiHbyA = nfb.exp.flux(hByA)

    # pEqn.H transforms the predicted flux here, before the SIMPLEC correction.
    phiHbyA = ext.predicted_flux(phiHbyA)

    if state.consistent:
        nfb.add_consistent_flux_correction(phiHbyA, rAU, rAtU, p, schemes)
        nfb.subtract_consistent_hbya(hByA, rAU, rAtU, p)

    have_p_res = False
    while state.piso.correct_non_orthogonal():
        pEqn = nfb.PDESolverScalar(
            nn.imp.laplacian(rAUf, p) - nn.exp.div(phiHbyA),
            p,
            rt,
        )
        # nfb.flux adds back the stored non-orthogonal correction
        pEqn.keep_face_flux_correction()
        if needs_ref:
            pEqn.set_reference(p_ref_cell, p_ref_value)

        stats_p = pEqn.solve()
        if not have_p_res:
            entry = stats_p.entries[0]
            state.residuals["p"] = (entry.initial_residual, entry.final_residual)
            have_p_res = True
        p.correct_boundary_conditions()

        if state.piso.final_non_orthogonal_iter():
            phi[:] = phiHbyA - nfb.flux(pEqn)

    sum_local, global_err = nfb.compute_continuity_error(phi, rt)
    state.cumulative_cont_err += global_err
    print(
        f"time step continuity errors : sum local = {sum_local}, "
        f"global = {global_err}, cumulative = {state.cumulative_cont_err}"
    )

    # Explicit pressure under-relaxation (relaxationFactors.fields), then the
    # velocity correction — the simpleFoam ordering.
    nfb.relax(
        p,
        prev_p,
        field_relaxation.field_factor(p.name, False),
    )

    U[:] = hByA - rAtU * nfb.exp.grad(p, schemes)
    U.correct_boundary_conditions()
    ext.constrain_corrected_velocity(U)

    return FieldUpdates({"U": U, "p": p, "phi": phi})


@simple.operation(operation_number="2.3")
def turbulence_correct(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    turbulence: Model[NeoNHandle],
    neon_runtime: Model[nfb.RunTime],
) -> None:
    """Update the turbulence model once per SIMPLE iteration.

    ``final_iter`` stays false: simpleFoam has no final outer iteration, so the
    transport solves use the plain ``<field>`` settings throughout.
    """
    turbulence.correct(U, phi, neon_runtime)


def _alias_operation(
    op_func: Callable[[Context], object],
    *,
    operation_name: str,
    depends_on: list[str],
) -> Operation:
    return Operation(
        func=SequentialOp(op_func),
        metadata=OperationMetadata(
            op_name=operation_name,
            depends_on=depends_on,
            shape="box",
            color="lightblue",
        ),
    )


@simple.operation_collection
def collected_operations(self: ModelRuntime) -> Operations:
    """Expose the same op-name surface as the PIMPLE spec.

    The solver's execution graph consumes ``inner_loop`` / ``rotate_and_report``
    / ``momentum`` / ``continuity`` / ``turbulence_correct`` by name, so the
    SIMPLE spec slots in without solver changes.
    """
    model_ops = Operations()
    model_ops.add(
        Operation(
            func=IterativeOp(inner_loop),
            metadata=OperationMetadata(op_name="inner_loop"),
        )
    )

    wrapped_rotate = simple.wrap_operation(rotate_and_report, self)
    wrapped_momentum = simple.wrap_operation(momentum, self)
    wrapped_continuity = simple.wrap_operation(continuity, self)
    wrapped_turbulence = simple.wrap_operation(turbulence_correct, self)

    model_ops.add(
        _alias_operation(wrapped_rotate, operation_name="rotate_and_report", depends_on=[])
    )
    model_ops.add(_alias_operation(wrapped_momentum, operation_name="momentum", depends_on=[]))
    model_ops.add(
        _alias_operation(
            wrapped_continuity,
            operation_name="continuity",
            depends_on=["momentum"],
        )
    )
    model_ops.add(
        _alias_operation(wrapped_turbulence, operation_name="turbulence_correct", depends_on=[])
    )
    return model_ops
