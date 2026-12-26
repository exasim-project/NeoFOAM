# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``param.annotation is Context`` / ``Annotated[..., "models"]`` live.

"""PIMPLE pressure-velocity coupling backed by NeoN.

Framework port of the loop body of
:mod:`neofoam.solver.neoPimpleFoam` (itself a port of
NeoFOAM-solver's ``examples/neoPimpleFoam/neoPimpleFoam.cpp``): a PISO inner corrector nested
inside an outer, residual-driven PIMPLE loop, assembled through the NeoN
bindings (``neon._neon`` / ``neofoam.neofoam_bindings``).

The momentum stress follows ``pimpleFoam``'s ``divDevReff(U)`` decomposition,
``-laplacian(nuEff,U) - div(nuEff*dev2(T(grad(U))))``: the implicit laplacian
plus the explicit dev2 viscous-stress term. ``nuEff``/``nut`` come from the
runtime-selected turbulence model (created in ``create_fields``), fixed
across the PIMPLE loop and corrected once per time step (the solver's
``turbulence_correct`` op), as in OpenFOAM.

Cross-op state (the outer-loop control, the PISO corrector counters, the
residual map the outer loop converges on, and the running continuity error)
lives on :class:`PimpleState` (``ctx.models["pimple_state"]``);
``UEqn`` / ``prev_p`` / ``grad_u`` are handed from ``momentum`` to
``continuity`` through ``FieldUpdates`` (never write-flagged).
"""

from pathlib import Path
from typing import Annotated, Any, Callable, Optional, cast

import neon._neon as nn  # NeoN Python bindings
from pydantic import create_model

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
from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig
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
from neofoam.io import Label, mentions, region_file
from neofoam.io.strategies.openfoam_strategy import DeclaredEntries
from neofoam.solver.pisoControl import PisoControl
from neofoam.turbulence.native import NeoNHandle

from ..boussinesq import BoussinesqFvSchemes, BoussinesqFvSolution
from ..incompressibleFluidNeoNModel import ModelSpec
from .extension import momentum_extension, pressure_extension

pimple = ModelSpec("Pimple")

# Per-spec fvSchemes / fvSolution slices — schema-only (mirrors the pybFoam
# pimple spec so ``configurations(solver)`` surfaces the same case scaffold;
# at run time the NeoN runtime maps the on-disk dicts via ``map_fv_schemes`` /
# ``map_fv_solution`` instead of loading these classes).
PimpleFvSchemes = pimple.config(fvSchemes)
PimpleFvSolution = pimple.config(fvSolution)

# The residuals ``nfb.PimpleControl`` converges on; declared so a regex key
# (``"(p|U)"``) resolves to them by name when the NeoN fvSolution is filled.
_ResidualControl = create_model(
    "ResidualControl",
    U=(Optional[Any], None),
    p=(Optional[Any], None),
    # with Boussinesq buoyancy
    T=(Optional[Any], None),
    p_rgh=(Optional[Any], None),
)

# Optional PIMPLE control keys: the corrector counts the loop reads, the
# residuals the outer loop converges on, and the pressure reference
# ``set_ref_cell`` reads: a closed domain (no fixed-pressure BC) needs one; an
# open domain doesn't.
PimpleFvSolution.add_controls(
    "PIMPLE",
    nOuterCorrectors=Label,
    nCorrectors=Label,
    nNonOrthogonalCorrectors=Label,
    residualControl=Annotated[dict[str, Any], DeclaredEntries(_ResidualControl)],
    pRefCell=Label,
    pRefValue=float,
)

# 0/<name> field declarations PIMPLE owns — schema-only here: the framework's
# read-field synthesis is pybFoam-backed, so the actual NeoN reads are emitted
# by ``@pimple.build`` below (``nfb.read_*_volume_field``) instead of
# ``synthesize_init_step``.
pimple.field(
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
pimple.field(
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


def _control_block_name(fv_solution: Path) -> str:
    """Pick the fvSolution block the pressure-velocity control is read from.

    Mirrors the pybFoam control factory: a pisoFoam case ships ``PISO`` (a
    single-outer-loop PIMPLE) instead of ``PIMPLE``. Corrector counts and
    ``pRefCell``/``pRefValue`` come from the same block, so both readers share
    this selection.
    """
    for name in ("PIMPLE", "PISO"):
        if mentions(fv_solution, {(name,)}):
            return name
    raise ValueError(
        "incompressibleFluidNeoN: system/fvSolution has neither a PIMPLE "
        "nor a PISO block to build the pressure-velocity control from."
    )


def _reduce_u(stats: nn.SolverStats) -> tuple[float, float]:
    """Max-component reduction: Ux/Uy/Uz entries -> one {init, final} pair."""
    mi = 0.0
    mf = 0.0
    for e in stats.entries:
        mi = max(mi, e.initial_residual)
        mf = max(mf, e.final_residual)
    return (mi, mf)


class PimpleState:
    """Per-run PIMPLE loop state shared across the solver operations.

    ``control`` is the C++ residual-driven outer loop (``nfb.PimpleControl``),
    ``piso`` the pure-Python PISO corrector counters. ``residuals`` is the map
    the outer loop converges on — reset once per time step, written by the
    momentum/continuity operations, read by ``control.loop`` (nanobind copies
    the dict per call, so the Python dict stays authoritative).
    """

    def __init__(
        self,
        control: nfb.PimpleControl,
        piso: PisoControl,
        final_on_last_pimple_iter_only: bool = False,
    ) -> None:
        self.control = control
        self.piso = piso
        self.final_on_last_pimple_iter_only = final_on_last_pimple_iter_only
        self.residuals: dict[str, tuple[float, float]] = {}
        self.cumulative_cont_err: float = 0.0


def _uses_boussinesq(owner: ModelRuntime | ModelSpec) -> bool:
    """Whether the run of ``owner`` has the boussinesq model (its resolve set the flag)."""
    # owner is the run's runtime, or the spec itself (build_steps), which has no run
    return isinstance(owner, ModelRuntime) and bool(owner.config.use_boussinesq)


def _pressure_reference(
    runtime: nfb.RunTime, algorithm: str, boussinesq: bool
) -> PressureReference:
    """The reference cell and value of ``p`` from the ``algorithm`` block of fvSolution."""
    # A Boussinesq case solves p_rgh but keeps the pRefCell/pRefValue entries of p.
    if boussinesq:
        cell, value, needs_ref = nfb.set_ref_cell(
            runtime, "p", algorithm, solved_field_name="p_rgh"
        )
    else:
        cell, value, needs_ref = nfb.set_ref_cell(runtime, "p", algorithm)
    return PressureReference(cell=cell, value=value, needs_ref=needs_ref)


def _fv_solution_of(owner: ModelRuntime | ModelSpec) -> tuple[Path, str]:
    """The case and mesh region whose ``fvSolution`` the run of ``owner`` reads."""
    # owner is the run's runtime, or the spec itself (build_steps): the cwd's case then
    if isinstance(owner, ModelRuntime):
        return owner.config.case_dir, owner.config.mesh_region
    return Path("."), "region0"


@pimple.build
def build(self: ModelRuntime | ModelSpec) -> list[InitStep]:
    """Lazy initializers for the NeoN PIMPLE state.

    Unlike the pybFoam pimple spec, the ``U`` / ``p`` reads are emitted here
    (not synthesized from the field declarations): they go through the NeoN
    field factories and need the ``_neon_runtime`` adapter, an init-only
    resource built in ``create_fields``.
    """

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
    fv_solution = case_dir / region_file("system/fvSolution", mesh_region)

    def create_field_relaxation(context: dict[str, object]) -> RelaxationFactors:
        return PimpleFvSolution.load_relaxation_factors(case_dir, mesh_region)

    def create_pimple_state(context: dict[str, object]) -> PimpleState:
        rt = cast(nfb.RunTime, context["_neon_runtime"])
        # The outer loop count comes from nfb.PimpleControl, 1 without a PIMPLE block.
        block = _control_block_name(fv_solution)
        controls = PimpleAlgorithmConfig.load(
            case_dir=case_dir, subdict=(block,), mesh_region=mesh_region
        )
        piso = PisoControl(
            n_correctors=controls.nCorrectors,
            n_non_orthogonal_correctors=controls.nNonOrthogonalCorrectors,
            momentum_predictor=controls.momentumPredictor,
        )
        return PimpleState(
            nfb.PimpleControl(rt.fv_solution_dict),
            piso,
            controls.finalOnLastPimpleIterOnly,
        )

    def create_pressure_reference(context: dict[str, object]) -> PressureReference:
        rt = cast(nfb.RunTime, context["_neon_runtime"])
        # Same block as the corrector counts: a pisoFoam case would otherwise
        # abort with *Entry 'PIMPLE' not found in fvSolution*.
        algorithm = _control_block_name(fv_solution)
        return _pressure_reference(rt, algorithm, _uses_boussinesq(self))

    return [
        field("p", create_p, depends_on=["_neon_runtime"], write=True),
        field("U", create_u, depends_on=["_neon_runtime"], write=True),
        field("phi", create_phi, depends_on=["_neon_runtime", "fields.U"]),
        model("pimple_state", create_pimple_state, depends_on=["_neon_runtime"]),
        model("field_relaxation", create_field_relaxation),
        model(
            "pressure_reference",
            create_pressure_reference,
            depends_on=["_neon_runtime", "fields.p"],
        ),
    ]


def inner_loop(ctx: Context) -> bool:
    """Outer PIMPLE predicate — ``nfb.PimpleControl.loop`` on the live residuals."""
    state = ctx.models["pimple_state"]
    return bool(state.control.loop(state.residuals))


@pimple.operation(operation_number="2.0")
def rotate_and_report(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    turbulence: Model[NeoNHandle],
    pimple_state: Model[PimpleState],
    neon_runtime: Model[nfb.RunTime],
) -> None:
    """Start-of-step bookkeeping: rotate old times, report the Courant number.

    Maps the top of the legacy time-loop body (``nn.rotate_old_times`` +
    ``compute_co_num`` print). Also resets the residual map the outer PIMPLE
    loop converges on — a fresh dict per time step, as in the legacy port.
    """
    nn.rotate_old_times(U)
    nn.rotate_old_times(phi)
    turbulence.rotate_old_times()

    max_co, mean_co = nn.compute_co_num(phi, neon_runtime.dt)
    print(f"Courant Number mean: {mean_co:.6f} max: {max_co:.6f}")

    pimple_state.residuals = {}


@pimple.operation(operation_number="2.1")
@PimpleFvSchemes.add(
    ddt="ddt(U)",
    # ``div(phi,U)`` (convection) + the viscous-stress divergence emitted by
    # ``divDevReff(U)`` — both required for the momentum predictor.
    div=["div(phi,U)", "div((nuEff*dev2(T(grad(U)))))"],
    grad="grad(U)",
    laplacian="laplacian(nuEff,U)",
    # ``flux(U)`` builds the initial face flux phi (``nfb.create_phi``); the NeoN
    # runtime looks it up in interpolationSchemes, so it must be declared or the
    # case aborts with *Entry 'flux(U)' not found*.
    interpolation="flux(U)",
)
@PimpleFvSolution.add("U", backend="ginkgo")
@PimpleFvSolution.relax("U", kind="equations")
def momentum(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    p: nn.ScalarVolumeField,
    pimple_state: Model[PimpleState],
    turbulence: Model[NeoNHandle],
    schemes: Model[nn.Dictionary],
    nu_vol: Model[nn.ScalarVolumeField],
    neon_runtime: Model[nfb.RunTime],
    ext: Annotated[BoundExtension, momentum_extension],
) -> FieldUpdates:
    """Assemble (and optionally solve) the momentum equation — one outer pass.

    ``final_iter`` is queried live from the outer control: its counter was
    advanced by the ``inner_loop`` predicate call that admitted this pass, so
    it matches the legacy top-of-outer-corrector snapshot.
    """
    final_iter = bool(pimple_state.control.final_iter())

    # Snapshot p at the top of each outer corrector to blend against after the
    # pressure solve (explicit field under-relaxation, consumed by continuity).
    prev_p = nfb.field_relaxation_snapshot(p)

    ext.constrain(U)

    # grad(U) for the explicit dev2 viscous stress. Keep ``grad_u`` alive for
    # the whole outer pass (the operator holds a reference) — it rides to
    # ctx.fields via the FieldUpdates below.
    grad_u = nfb.exp.grad(U, schemes)

    UEqn = nfb.PDESolverVec3(
        nn.imp.ddt(U)
        + nn.imp.div(phi, U)
        - nn.imp.laplacian(turbulence.nu_eff(), U)
        + nfb.viscous_stress(nu_vol, turbulence.nut(), grad_u)
        + ext.terms(U),
        U,
        neon_runtime,
    )

    if UEqn.ddt_scheme() not in (nfb.DdtScheme.BDF1, nfb.DdtScheme.BDF2):
        raise RuntimeError("incompressibleFluidNeoN: steadyState ddt unsupported (BDF1/BDF2 only)")

    UEqn.set_final_iter(final_iter)
    # pimpleFoam/UEqn.H: UEqn.relax() — the momentum matrix is the one PIMPLE
    # under-relaxes; the pressure equation in ``continuity`` is left unrelaxed.
    UEqn.relax()

    if pimple_state.piso.momentum_predictor():
        stats_u = UEqn.solve_with_source(-1.0 * nn.exp.grad(p))
        pimple_state.residuals["U"] = _reduce_u(stats_u)
    else:
        # Relax unconditionally so computeRAUandHByA reads the relaxed
        # diagonal even when the momentum predictor is disabled.
        UEqn.assemble_and_relax()

    return FieldUpdates({"UEqn": UEqn, "prev_p": prev_p, "grad_u": grad_u, "U": U})


@pimple.operation(operation_number="2.2", depends_on=["momentum"])
@PimpleFvSchemes.add(
    grad="grad(p)",
    laplacian="laplacian(rAUf,p)",
    interpolation=["flux(HbyA)", "interpolate(rAU)", "dotInterpolate(S,U_0)"],
    snGrad="snGrad(p)",
)
@PimpleFvSolution.add("p", backend="ginkgo")
@PimpleFvSolution.relax("p", kind="fields")
def continuity(
    U: nn.VectorVolumeField,
    p: nn.ScalarVolumeField,
    phi: nn.ScalarSurfaceField,
    UEqn: nfb.PDESolverVec3,
    prev_p: nfb.ScalarFieldRelaxationSnapshot,
    field_relaxation: Model[RelaxationFactors],
    pimple_state: Model[PimpleState],
    schemes: Model[nn.Dictionary],
    pressure_reference: Model[PressureReference],
    neon_runtime: Model[nfb.RunTime],
    ext: Annotated[BoundExtension, pressure_extension],
) -> FieldUpdates:
    """The PISO corrector: pressure solve, flux + velocity update.

    Verbatim port of the legacy ``while piso.correct():`` block; ``UEqn`` and
    ``prev_p`` were parked in ``ctx.fields`` by ``momentum`` this outer pass. The
    ``pFinal`` settings apply on the final pass of the final PISO corrector, as
    pimpleFoam's ``p.select(pimple.finalInnerIter())``.
    """
    state = pimple_state
    rt = neon_runtime
    final_iter = bool(state.control.final_iter())
    final_outer = final_iter or not state.final_on_last_pimple_iter_only
    p_ref_cell = pressure_reference.cell
    p_ref_value = pressure_reference.value
    needs_ref = pressure_reference.needs_ref

    p_res: tuple[float, float] = (0.0, 0.0)
    have_p_res = False

    while state.piso.correct():
        rAU, hByA = nfb.compute_rau_and_hbya(UEqn)
        nfb.constrain_hbya(U, p, hByA)

        rAUf = nn.exp.interpolate(rAU, schemes)
        rAUf.name = "rAUf"

        phiHbyA = nfb.exp.flux(hByA) + rAUf * nfb.exp.ddt_corr(U, phi, rt.dt, schemes)
        phiHbyA = ext.predicted_flux(phiHbyA)

        while state.piso.correct_non_orthogonal():
            pEqn = nfb.PDESolverScalar(
                nn.imp.laplacian(rAUf, p) - nn.exp.div(phiHbyA),
                p,
                rt,
            )
            # nfb.flux adds back the stored non-orthogonal correction
            pEqn.keep_face_flux_correction()
            pEqn.set_final_iter(final_outer and state.piso.final_inner_iter())

            if needs_ref:
                pEqn.set_reference(p_ref_cell, p_ref_value)

            stats_p = pEqn.solve()
            if not have_p_res:
                entry = stats_p.entries[0]
                p_res = (entry.initial_residual, entry.final_residual)
                have_p_res = True
            p.correct_boundary_conditions()

            if state.piso.final_non_orthogonal_iter():
                phi[:] = phiHbyA - nfb.flux(pEqn)

        nfb.relax(
            p,
            prev_p,
            field_relaxation.field_factor(p.name, final_iter),
        )

        sum_local, global_err = nfb.compute_continuity_error(phi, rt)
        state.cumulative_cont_err += global_err
        print(
            f"time step continuity errors : sum local = {sum_local}, "
            f"global = {global_err}, cumulative = {state.cumulative_cont_err}"
        )

        U[:] = hByA - rAU * nfb.exp.grad(p, schemes)
        U.correct_boundary_conditions()
        ext.constrain_corrected_velocity(U)

    if have_p_res:
        state.residuals["p"] = p_res

    return FieldUpdates({"U": U, "p": p, "phi": phi})


@pimple.operation(operation_number="2.3")
def turbulence_correct(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    turbulence: Model[NeoNHandle],
    neon_runtime: Model[nfb.RunTime],
) -> None:
    """Update the turbulence model once per time step (after the PIMPLE loop).

    Solves the nuTilda transport PDE and refreshes nut/gradU for SA-DDES; a
    no-op recompute for laminar.

    This is pimpleFoam's ``turbOnFinalIterOnly true`` position — the correction
    runs on the final outer pass, where OpenFOAM has ``isFinalIteration()`` set,
    so the transport solves take their ``<field>Final`` solver settings and
    equation relaxation. The control cannot be queried for it here: ``loop()``
    zeroes its corrector count on the pass that ends the loop.
    """
    turbulence.correct(U, phi, neon_runtime, final_iter=True)


@pimple.operation(operation_number="2.0")
def rotate_and_report_boussinesq(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    T: nn.ScalarVolumeField,
    turbulence: Model[NeoNHandle],
    pimple_state: Model[PimpleState],
    neon_runtime: Model[nfb.RunTime],
) -> None:
    """:func:`rotate_and_report`, also making ``T`` the old time of the energy equation."""
    nn.rotate_old_times(T)
    rotate_and_report(U, phi, turbulence, pimple_state, neon_runtime)


@pimple.operation(operation_number="2.1")
@PimpleFvSchemes.add(
    ddt="ddt(U)",
    div=["div(phi,U)", "div((nuEff*dev2(T(grad(U)))))"],
    grad="grad(U)",
    laplacian="laplacian(nuEff,U)",
    interpolation="flux(U)",
)
@PimpleFvSolution.add("U")
def momentum_boussinesq(
    U: nn.VectorVolumeField,
    phi: nn.ScalarSurfaceField,
    p_rgh: nn.ScalarVolumeField,
    rhok: nn.ScalarVolumeField,
    ghf: nn.ScalarSurfaceField,
    pimple_state: Model[PimpleState],
    turbulence: Model[NeoNHandle],
    schemes: Model[nn.Dictionary],
    nu_vol: Model[nn.ScalarVolumeField],
    mag_sf: Model[nn.ScalarSurfaceField],
    neon_runtime: Model[nfb.RunTime],
) -> FieldUpdates:
    """UEqn.H of buoyantBoussinesqPimpleFoam: the predictor with the buoyancy face force.

    ``UEqn == reconstruct((-ghf*snGrad(rhok) - snGrad(p_rgh))*magSf)``, both ``snGrad``
    with the case's snGrad scheme.
    """
    final_iter = bool(pimple_state.control.final_iter())
    prev_p_rgh = nfb.field_relaxation_snapshot(p_rgh)
    grad_u = nfb.exp.grad(U, schemes)

    UEqn = nfb.PDESolverVec3(
        nn.imp.ddt(U)
        + nn.imp.div(phi, U)
        - nn.imp.laplacian(turbulence.nu_eff(), U)
        + nfb.viscous_stress(nu_vol, turbulence.nut(), grad_u),
        U,
        neon_runtime,
    )
    if UEqn.ddt_scheme() not in (nfb.DdtScheme.BDF1, nfb.DdtScheme.BDF2):
        raise RuntimeError("incompressibleFluidNeoN: steadyState ddt unsupported (BDF1/BDF2 only)")
    UEqn.set_final_iter(final_iter)
    UEqn.relax()

    if pimple_state.piso.momentum_predictor():
        face_force = (
            (-1.0 * ghf) * nfb.exp.sn_grad(rhok, schemes) - nfb.exp.sn_grad(p_rgh, schemes)
        ) * mag_sf
        stats_u = UEqn.solve_with_source(nn.exp.source(nn.exp.reconstruct(face_force)))
        pimple_state.residuals["U"] = _reduce_u(stats_u)
    else:
        UEqn.assemble_and_relax()

    return FieldUpdates({"UEqn": UEqn, "prev_p_rgh": prev_p_rgh, "grad_u": grad_u, "U": U})


@pimple.operation(operation_number="2.2", depends_on=["momentum_boussinesq"])
@BoussinesqFvSchemes.add(
    grad="grad(rhok)",
    laplacian="laplacian(rAUf,p_rgh)",
    interpolation=["flux(HbyA)", "interpolate(rAU)", "dotInterpolate(S,U_0)"],
    snGrad=["snGrad(rhok)", "snGrad(p_rgh)"],
)
@BoussinesqFvSolution.add("p_rgh")
@PimpleFvSolution.relax("p_rgh", kind="fields")
def continuity_boussinesq(
    U: nn.VectorVolumeField,
    p: nn.ScalarVolumeField,
    p_rgh: nn.ScalarVolumeField,
    phi: nn.ScalarSurfaceField,
    rhok: nn.ScalarVolumeField,
    gh: nn.ScalarVolumeField,
    ghf: nn.ScalarSurfaceField,
    UEqn: nfb.PDESolverVec3,
    prev_p_rgh: nfb.ScalarFieldRelaxationSnapshot,
    field_relaxation: Model[RelaxationFactors],
    pimple_state: Model[PimpleState],
    schemes: Model[nn.Dictionary],
    mag_sf: Model[nn.ScalarSurfaceField],
    pressure_reference: Annotated[PressureReference, "models"],
    neon_runtime: Model[nfb.RunTime],
) -> FieldUpdates:
    """pEqn.H of buoyantBoussinesqPimpleFoam: the p_rgh corrector with the buoyancy flux.

    ``phig = -rAUf*ghf*snGrad(rhok)*magSf`` joins the predicted flux; constrainPressure
    sets the fixedFluxPressure gradient so the walls stay closed; the velocity is
    reconstructed from ``(phig - p_rghEqn.flux())/rAUf``; ``p = p_rgh + rhok*gh``. The
    ``p_rghFinal`` settings apply on the final pass of the final PISO corrector of every
    outer corrector (``finalOnLastPimpleIterOnly`` restricts it to the final one).
    """
    state = pimple_state
    rt = neon_runtime
    final_iter = bool(state.control.final_iter())
    final_outer = final_iter or not state.final_on_last_pimple_iter_only
    reference = pressure_reference
    p_res: Optional[tuple[float, float]] = None

    while state.piso.correct():
        rAU, hByA = nfb.compute_rau_and_hbya(UEqn)
        nfb.constrain_hbya(U, p_rgh, hByA)
        rAUf = nn.exp.interpolate(rAU, schemes)
        rAUf.name = "rAUf"

        phig = (-1.0 * rAUf) * ghf * nfb.exp.sn_grad(rhok, schemes) * mag_sf
        phiHbyA = nfb.exp.flux(hByA) + rAUf * nfb.exp.ddt_corr(U, phi, rt.dt, schemes) + phig
        nfb.constrain_pressure(p_rgh, U, phiHbyA, rAUf)

        while state.piso.correct_non_orthogonal():
            pEqn = _p_rgh_equation(p_rgh, rAUf, phiHbyA, reference, rt)
            pEqn.set_final_iter(final_outer and state.piso.final_inner_iter())
            stats = pEqn.solve()
            p_res = p_res or (stats.entries[0].initial_residual, stats.entries[0].final_residual)
            p_rgh.correct_boundary_conditions()

            if state.piso.final_non_orthogonal_iter():
                phi[:] = phiHbyA - nfb.flux(pEqn)
                nfb.relax(
                    p_rgh,
                    prev_p_rgh,
                    field_relaxation.field_factor(p_rgh.name, final_iter),
                )
                # as pEqn.H: the momentum corrector takes the flux of the relaxed p_rgh
                nfb.update_velocity_buoyant(hByA, rAU, phig - nfb.flux(pEqn), rAUf, U)
                U.correct_boundary_conditions()

        _report_continuity_errors(phi, state, rt)
        _hydrostatic_pressure(p, p_rgh, rhok, gh, reference)

    if p_res is not None:
        state.residuals["p_rgh"] = p_res

    return FieldUpdates({"U": U, "p": p, "p_rgh": p_rgh, "phi": phi})


def _p_rgh_equation(
    p_rgh: nn.ScalarVolumeField,
    rAUf: nn.ScalarSurfaceField,
    phiHbyA: nn.ScalarSurfaceField,
    reference: PressureReference,
    runtime: nfb.RunTime,
) -> nfb.PDESolverScalar:
    """The p_rgh equation of pEqn.H, pinned in the reference cell when p needs a reference."""
    pEqn = nfb.PDESolverScalar(nn.imp.laplacian(rAUf, p_rgh) - nn.exp.div(phiHbyA), p_rgh, runtime)
    # nfb.flux adds back the stored non-orthogonal correction
    pEqn.keep_face_flux_correction()
    if reference.needs_ref:
        # as pEqn.H: the reference value is p_rgh's own current value there
        pEqn.set_reference(reference.cell, nfb.cell_value(p_rgh, reference.cell))
    return pEqn


def _report_continuity_errors(
    phi: nn.ScalarSurfaceField, state: PimpleState, runtime: nfb.RunTime
) -> None:
    """continuityErrs.H."""
    sum_local, global_err = nfb.compute_continuity_error(phi, runtime)
    state.cumulative_cont_err += global_err
    print(
        f"time step continuity errors : sum local = {sum_local}, "
        f"global = {global_err}, cumulative = {state.cumulative_cont_err}"
    )


def _hydrostatic_pressure(
    p: nn.ScalarVolumeField,
    p_rgh: nn.ScalarVolumeField,
    rhok: nn.ScalarVolumeField,
    gh: nn.ScalarVolumeField,
    reference: PressureReference,
) -> None:
    """``p = p_rgh + rhok*gh``, shifted to ``pRefValue`` (and ``p_rgh`` with it) when referenced."""
    p[:] = p_rgh + rhok * gh
    if reference.needs_ref:
        p += reference.value - nfb.cell_value(p, reference.cell)
        p_rgh[:] = p - rhok * gh


def _alias_operation(
    op_func: Callable[[Context], object],
    *,
    operation_name: str,
    depends_on: list[str],
    first: bool = False,
) -> Operation:
    return Operation(
        func=SequentialOp(op_func),
        metadata=OperationMetadata(
            op_name=operation_name,
            depends_on=depends_on,
            shape="box",
            color="lightblue",
            first=first,
        ),
    )


@pimple.operation_collection
def collected_operations(self: ModelRuntime) -> Operations:
    """Wrap momentum/continuity inside the PIMPLE inner loop.

    Dispatches to the ``*_boussinesq`` arms when ``self.config.use_boussinesq`` is set (the
    boussinesq model flips it in its resolve stage).

    Also exposes the once-per-step ``rotate_and_report`` (before the inner
    loop) and ``turbulence_correct`` (after it) the solver's execution graph
    steps explicitly.
    """
    model_ops = Operations()
    model_ops.add(
        Operation(
            func=IterativeOp(inner_loop),
            metadata=OperationMetadata(op_name="inner_loop"),
        )
    )

    buoyant = _uses_boussinesq(self)
    rotate_op = rotate_and_report_boussinesq if buoyant else rotate_and_report
    momentum_op = momentum_boussinesq if buoyant else momentum
    continuity_op = continuity_boussinesq if buoyant else continuity

    wrapped_rotate = pimple.wrap_operation(rotate_op, self)
    wrapped_momentum = pimple.wrap_operation(momentum_op, self)
    wrapped_continuity = pimple.wrap_operation(continuity_op, self)
    wrapped_turbulence = pimple.wrap_operation(turbulence_correct, self)

    # first: a coupling loop around the time step rotates the old times once per step
    model_ops.add(
        _alias_operation(
            wrapped_rotate, operation_name="rotate_and_report", depends_on=[], first=True
        )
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
