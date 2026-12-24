# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""PIMPLE pressure-velocity coupling (minimal port).

Adapted from ``feat/python_solvers`` to the SolverSpec/ModelSpec API in
``stack/python_arch``. Includes the boussinesq momentum/continuity
variants so the buoyancy plugin can swap them in via the run's
``use_boussinesq`` setting (``runtime.config``).

Each operation declares the ``system/fvSchemes`` entries it discretises
and the ``system/fvSolution`` solvers it needs via
``@PimpleFvSchemes.add(...)`` / ``@PimpleFvSolution.add(...)``. The
per-spec slices are obtained from ``pimple.config(fvSchemes)`` /
``pimple.config(fvSolution)`` so the declarations are scoped to this
model rather than mutating the shared base classes.
"""

from pathlib import Path
from typing import Annotated, Any, Callable, Optional, Protocol

import pybFoam as pyf
from pybFoam import (
    fvc,
    fvm,
    fvScalarMatrix,
    fvVectorMatrix,
    surfaceScalarField,
    surfaceVectorField,
    volScalarField,
    volVectorField,
)

from neofoam import telemetry
from neofoam.algorithms import PressureReference, correct_phi
from neofoam.algorithms.pressure_reference import PressureReferenceConfig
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
from neofoam.fields.mixed import (
    needs_reference,
    prepare_boundaries,
    steps_without_dependencies,
    update_boundaries,
)
from neofoam.fields.pressure_equation import adjust_phi, constrain_hbya, ddt_corr
from neofoam.foam import fvSchemes, fvSolution
from neofoam.foam.algorithm_configs import (
    DynamicMeshControls,
    PimpleAlgorithmConfig,
)
from neofoam.framework.context import Context, FieldUpdates
from neofoam.framework.initialization import field, model
from neofoam.framework.model import BoundExtension
from neofoam.framework.operations import (
    IterativeOp,
    Operation,
    Operations,
    SequentialOp,
)
from neofoam.framework.types import OperationMetadata
from neofoam.io import Label

from ..boussinesq import BoussinesqFvSchemes, BoussinesqFvSolution
from ..incompressibleFluidModel import Model
from .control_factory import create_dynamic_mesh_controls, create_pimple_control
from .extension import (
    mesh_update_extension,
    momentum_extension,
    pressure_extension,
)

pimple = Model("Pimple")

# Per-spec fvSchemes / fvSolution slices. Operations extend these via
# ``@PimpleFvSchemes.add(...)`` / ``@PimpleFvSolution.add(...)`` below.
PimpleFvSchemes = pimple.config(fvSchemes)
PimpleFvSolution = pimple.config(fvSolution)

# Optional PIMPLE control keys read straight from ``system/fvSolution`` by
# ``setRefCell`` (see ``create_pressure_reference``). A closed domain (no
# fixed-pressure BC) needs a pressure reference; an open domain doesn't, so
# these stay optional and only serialise when the case author sets them.
PimpleFvSolution.add_controls("PIMPLE", pRefCell=Label, pRefValue=float)

# Only the ``PIMPLE`` spelling is declared: a declared config is also written.
# The runtime loads them with the spec's other configs; for a pisoFoam case
# ``PressureVelocityAlgorithm`` reads the ``PISO`` block through the undeclared
# Piso classes into the same slots.
pimple.config(PimpleAlgorithmConfig)
pimple.config(DynamicMeshControls)

# 0/<name> field declarations PIMPLE owns. The framework auto-synthesises
# the matching read_field InitStep (see
# :func:`neofoam.fields.synthesis.synthesize_init_step`) and surfaces
# the schemas through ``configurations(solver).fields`` so the agent /
# case author fills the BCs without copying a source case. ``GenericBC``
# keeps unknown BC types (e.g. ``codedFixedValue``) parsing through the
# smart-union fallback.
pimple.field(
    "U",
    dimensions=[0, 1, -1, 0, 0, 0, 0],
    value_type=Vector,
    # Velocity-side arm set picked from the upstream-tutorial frequency
    # survey: noSlip / fixedValue dominate; pressureInletOutletVelocity,
    # slip, inletOutlet, and the topology arms (empty / symmetry* /
    # cyclic) round out >90% of all volVectorField patches.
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
    # Pressure: fixedValue / zeroGradient / inletOutlet / calculated
    # dominate the upstream survey; topology arms cover thin / periodic
    # cases. ``GenericBC`` keeps the wall-functions (``totalPressure``,
    # adjoint pressure arms, …) parsing through the smart-union.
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


class ViscousStress(Protocol):
    def update(self, ctx: Context) -> None: ...
    def divDevReff(self, U: volVectorField) -> Any: ...


def _report_continuity_errors(phi: surfaceScalarField, cumulativeContErr: list[float]) -> None:
    """Print the ``continuityErrs.H`` line and accumulate the global error."""
    sum_local, global_err = pyf.computeContinuityErrors(phi)
    cumulativeContErr[0] += global_err
    pyf.Info(
        f"time step continuity errors : sum local = {sum_local}, "
        f"global = {global_err}, cumulative = {cumulativeContErr[0]}"
    )


@pimple.build
def build(
    self: Any, controls: PimpleAlgorithmConfig, mesh_controls: DynamicMeshControls
) -> list[Any]:
    """Lazy initializers for PIMPLE state (non-field bits only).

    ``U`` and ``p`` are auto-synthesized from the ``pimple.field(...)``
    declarations at the top of this module — the framework's
    :meth:`ModelRuntime.run_build` emits the matching read_field
    InitStep with ``depends_on`` and ``write`` flowing from the
    declaration. ``@build`` only carries what the framework cannot
    synthesize: ``phi`` (surfaceScalarField; computed from U), the
    pimpleControl object, the running continuity-error accumulator,
    and the pressure-reference cell logic. When ``use_boussinesq`` has
    been flipped (by the boussinesq plugin during resolve), the
    pressure-reference dependency list adds ``p_rgh`` and the
    reference cell logic adapts to use the modified-pressure field.
    ``self`` is the run's runtime; its ``config`` holds those settings.
    ``controls`` / ``mesh_controls`` are the algorithm block it loaded.
    """
    settings = self.config

    def create_phi(context: dict[str, Any]) -> surfaceScalarField:
        return pyf.createPhi(context["fields.U"])

    def create_cumulative_cont_err(_context: dict[str, Any]) -> list[float]:
        return [0.0]

    def create_Uf(context: dict[str, Any]) -> Optional[surfaceVectorField]:
        """Face velocity ``Uf`` (createUfIfPresent.H); ``None`` selects the static ``ddtCorr``."""
        # pybFoam has no READ_IF_PRESENT overload, so a restart cannot read
        # ``<time>/Uf`` and always starts from ``fvc::interpolate(U)``.
        if not context["mesh"].dynamic():
            return None
        pyf.Info("Constructing face velocity Uf")
        return surfaceVectorField(pyf.Word("Uf"), fvc.interpolate(context["fields.U"]))

    def create_pressure_reference(context: dict[str, Any]) -> PressureReference:
        p = context["fields.p"]
        mesh = context["mesh"]
        p_rgh = context.get("fields.p_rgh") if settings.use_boussinesq else None

        reference = PressureReferenceConfig.load(subdict=(settings.algorithm_type,))
        pressure_field = p_rgh if p_rgh is not None else p
        needs_ref = needs_reference(mesh, Path("0") / pressure_field.name())

        if p_rgh is not None and not reference.has("p_rgh") and reference.has("p"):
            pRefCell, pRefValue = pyf.setRefCell(p, reference.as_foam_dict(), True)
        else:
            pRefCell, pRefValue = pyf.setRefCell(
                pressure_field, reference.as_foam_dict(), needs_ref
            )

        mesh.setFluxRequired(pyf.Word("p"))
        if p_rgh is not None:
            mesh.setFluxRequired(pyf.Word("p_rgh"))

        return PressureReference(
            cell=pRefCell,
            value=pRefValue,
            needs_ref=needs_ref,
        )

    init_steps = [
        # ``phi`` is a surfaceScalarField (no per-cell internalField /
        # boundaryField the way ``U`` / ``p`` carry, and no ``0/phi``
        # disk file in the standard sense) so it stays on the legacy
        # ``field()`` helper until a surface-field schema lands.
        field(
            "phi",
            create_phi,
            depends_on=["fields.U", *steps_without_dependencies(Path("0/U"))],
            write=True,
        ),
        model("pimple_control", lambda _ctx: create_pimple_control(controls), depends_on=["mesh"]),
        model(
            "dynamic_mesh_controls",
            lambda ctx: create_dynamic_mesh_controls(mesh_controls, ctx["mesh"]),
            depends_on=["mesh"],
        ),
        model(
            "Uf",
            create_Uf,
            depends_on=["mesh", "fields.U", *steps_without_dependencies(Path("0/U"))],
        ),
        model("cumulativeContErr", create_cumulative_cont_err),
    ]

    pressure_ref_deps = ["fields.p", "mesh"]
    if settings.use_boussinesq:
        pressure_ref_deps.append("fields.p_rgh")
    init_steps.append(
        model(
            "pressure_reference",
            create_pressure_reference,
            depends_on=pressure_ref_deps,
        )
    )

    return init_steps


def inner_loop(ctx: Context) -> bool:
    pimple = ctx.models["pimple_control"]
    looping = bool(pimple.loop())
    if looping:
        # Mirror pimpleControl::loop(): on the final outer iteration flag the
        # mesh so fvMatrix::solve picks the <field>Final solver settings (in
        # PISO mode, nOuterCorrectors 1, that is every iteration). The momentum
        # and pressure equations pass this flag explicitly (U.select / p.select
        # below), so the mesh flag is only needed for solves buried inside
        # OpenFOAM library code — the turbulence model's k/epsilon/nuTilda
        # solves in ``turbulence.correct()``, which take no argument, and
        # ``p.relax()``'s pFinal lookup. Unlike native it stays raised on exit;
        # only the write phase's function objects see it, and they match native.
        ctx.mesh.setFinalIteration(pimple.finalIter())
    return looping


@pimple.operation()
def mesh_update(
    ctx: Context,
    U: volVectorField,
    phi: surfaceScalarField,
    p: volScalarField,
    pimple_control: Annotated[Any, "models"],
    dynamic_mesh_controls: Annotated[DynamicMeshControls, "models"],
    cumulativeContErr: Annotated[list[float], "models"],
    ext: Annotated[BoundExtension, mesh_update_extension],
    Uf: Annotated[Optional[surfaceVectorField], "models"] = None,
) -> FieldUpdates:
    """Move the mesh at the head of the outer corrector (pimpleFoam's ``mesh.update()``).

    A static mesh returns immediately, so this operation cannot perturb a static case.
    """
    mesh = ctx.mesh
    if not mesh.dynamic():
        return FieldUpdates({})

    if not (pimple_control.firstIter() or dynamic_mesh_controls.moveMeshOuterCorrectors):
        return FieldUpdates({})

    # controlledUpdate(), not update(): dynamicMeshDict may set updateControl/updateInterval.
    mesh.controlledUpdateMesh()
    if not mesh.changing():
        return FieldUpdates({})

    ext.on_mesh_change()
    if not dynamic_mesh_controls.correctPhi:
        return FieldUpdates({})

    assert Uf is not None  # createUfIfPresent.H gives every dynamic mesh a Uf
    # as in correctPhi.H: rebuild phi from the mapped Uf, project, then make it
    # relative. pimpleFoam projects with a uniform rAUf of 1 (interFoam re-uses rAU).
    phi.assign(mesh.Sf() & Uf)
    correct_phi(
        ctx,
        U,
        phi,
        p,
        pyf.dimensionedScalar(pyf.Word("rAUf"), pyf.dimTime, 1.0),
        pimple_control.nNonOrthogonalCorrectors,
    )
    _report_continuity_errors(phi, cumulativeContErr)
    fvc.makeRelative(phi, U)
    return FieldUpdates({"phi": phi})


@pimple.operation(operation_number="2.1")
@PimpleFvSchemes.add(
    ddt="ddt(U)",
    # ``div(phi,U)`` (convection) + the viscous-stress divergence emitted by
    # ``divDevReff(U)`` — both required for the momentum predictor.
    div=["div(phi,U)", "div((nuEff*dev2(T(grad(U)))))"],
    grad="grad(U)",
    laplacian="laplacian(nuEff,U)",
    # ``flux(U)`` builds the initial face flux phi (``createPhi``) in every case,
    # buoyant or not.
    interpolation="flux(U)",
)
@PimpleFvSolution.add("U", backend="openfoam")
@PimpleFvSolution.relax("U", kind="equations")
def momentum(
    U: volVectorField,
    phi: surfaceScalarField,
    p: volScalarField,
    viscousStress: Annotated[ViscousStress, "models"],
    pimple_control: Annotated[Any, "models"],
    ctx: Context,
    ext: Annotated[BoundExtension, momentum_extension],
) -> FieldUpdates:
    # ``pimpleControl::loop()`` stores prev-iter fields so the corrector's
    # ``p.relax()`` has a state to blend against; p is untouched until then.
    p.storePrevIter()

    # Refresh the effective viscosity right where it is consumed: the momentum
    # transport model owns nuEff (nu + nut); ``update`` reads the current nu/nut
    # from the Context (a laminar model has no nut, the OpenFOAM fallback owns its
    # own and no-ops here). nut is fixed across the PIMPLE outer iterations, so this
    # matches OpenFOAM's once-per-step eddy viscosity.
    with telemetry.span("momentum.assemble"):
        viscousStress.update(ctx)
        # as in UEqn.H: correctBoundaryVelocity before assembly — it feeds
        # the boundary coefficients of ``div(phi,U)``.
        prepare_boundaries(ctx, "U")
        ext.correct_boundary_velocity(U)
        UEqn = fvVectorMatrix(
            fvm.ddt(U) + fvm.div(phi, U) + viscousStress.divDevReff(U) + ext.terms(U)
        )
        # as in UEqn.H, the call order is the physics: source before relax(),
        # constrain() after, correct() after the solve.
        UEqn.relax()
        ext.constrain(UEqn)

    if pimple_control.momentumPredictor():
        with telemetry.span("momentum.solve"):
            # Pass the final-iteration flag explicitly via ``U.select`` (so the
            # solve picks the UFinal settings) instead of relying on the mesh
            # finalIteration state. ``UEqn`` keeps its coefficients for the
            # pressure loop; the predictor system ``UEqn + grad(p)`` is a
            # separate matrix whose solve updates U.
            fvVectorMatrix(UEqn + fvc.grad(p)).solve(U.select(pimple_control.finalIter()))
        ext.correct(U)

    return FieldUpdates({"UEqn": UEqn, "U": U})


@pimple.operation(operation_number="2.2", depends_on=["momentum"])
@PimpleFvSchemes.add(
    grad="grad(p)",
    laplacian="laplacian(rAU,p)",
    interpolation=["flux(HbyA)", "interpolate(rAU)", "dotInterpolate(S,U_0)"],
    snGrad="snGrad(p)",
)
@PimpleFvSolution.add("p", backend="openfoam")
@PimpleFvSolution.relax("p", kind="fields")
def continuity(
    ctx: Context,
    U: volVectorField,
    p: volScalarField,
    phi: surfaceScalarField,
    UEqn: fvVectorMatrix,
    pimple_control: Annotated[Any, "models"],
    cumulativeContErr: Annotated[list[float], "models"],
    pressure_reference: Annotated[PressureReference, "models"],
    ext: Annotated[BoundExtension, pressure_extension],
    Uf: Annotated[Optional[surfaceVectorField], "models"] = None,
) -> FieldUpdates:
    """Pressure-velocity coupling.

    ``Uf`` is the moving-mesh face velocity — ``None`` on a static mesh, where
    every mesh-motion term below reduces to the static form it always had.
    """
    pRefCell = pressure_reference.cell
    pRefValue = pressure_reference.value

    while pimple_control.correct():
        with telemetry.span("pressure.flux"):
            rAU = volScalarField(pyf.Word("rAU"), 1.0 / UEqn.A())
            HbyA = constrain_hbya(ctx, rAU * UEqn.H(), U, p)

            # on a moving mesh the correction is built from Uf, not phi — what
            # native's fvc::ddtCorr(U, phi, Uf) dispatches to when mesh.dynamic().
            correction = ddt_corr(ctx, U, phi if Uf is None else Uf)
            # as in pEqn.H: the ddt correction is zeroed inside the MRF cells
            # (it belongs to the absolute frame) before the flux is made relative.
            corr = ext.filter_ddt_corr(fvc.interpolate(rAU) * correction)
            phiHbyA = surfaceScalarField(
                pyf.Word("phiHbyA"),
                fvc.flux(HbyA) + corr,
            )
            ext.make_relative(phiHbyA)

            # adjustPhi balances the global flux, which only means anything relative
            # to the mesh motion — hence the bracket. It stays behind the same
            # needReference() guard native uses: the pair restores phiHbyA only to round-off.
            if pressure_reference.needs_ref:
                fvc.makeRelative(phiHbyA, U)
                adjust_phi(ctx, phiHbyA, U, p)
                fvc.makeAbsolute(phiHbyA, U)
            if not ext.constrain_pressure(p, U, phiHbyA, rAU):
                pyf.constrainPressure(p, U, phiHbyA, rAU)

        while pimple_control.correctNonOrthogonal():
            with telemetry.span("pressure.assemble"):
                prepare_boundaries(ctx, "p")
                pEqn = fvScalarMatrix(fvm.laplacian(rAU, p) - fvc.div(phiHbyA))
                pEqn.setReference(pRefCell, pRefValue, pressure_reference.needs_ref)
            with telemetry.span("pressure.solve", final=pimple_control.finalInnerIter()):
                pEqn.solve(p.select(pimple_control.finalInnerIter()))
            update_boundaries(ctx, "p")

            if pimple_control.finalNonOrthogonalIter():
                phi.assign(phiHbyA - pEqn.flux())

        # as in pEqn.H: under-relax p before the momentum corrector, not after.
        p.relax()
        U.assign(HbyA - rAU * fvc.grad(p))
        update_boundaries(ctx, "U")
        U.correctBoundaryConditions()
        # as in pEqn.H: a second fvOptions.correct(U) closes the corrector,
        # which has just overwritten the predictor's correction.
        ext.correct(U)

        _report_continuity_errors(phi, cumulativeContErr)

        if Uf is not None:
            # as in pEqn.H, after the continuity report: native reports on the
            # *absolute* flux, and this pair is what turns it relative.
            fvc.correctUf(Uf, U, phi)
            fvc.makeRelative(phi, U)

    return FieldUpdates({"U": U, "p": p, "phi": phi})


@pimple.operation(operation_number="2.1")
@PimpleFvSchemes.add(
    ddt="ddt(U)",
    div=["div(phi,U)", "div((nuEff*dev2(T(grad(U)))))"],
    grad="grad(U)",
    laplacian="laplacian(nuEff,U)",
)
# The buoyancy-only entries go on the Boussinesq slices, so a case without the
# model is neither asked for them nor written with them.
@BoussinesqFvSchemes.add(
    # ``grad(rhok)`` is needed by the ``corrected`` ``snGrad(rhok)`` below: the
    # non-orthogonal correction of ``fvc::snGrad(rhok)`` looks up the cell gradient.
    grad="grad(rhok)",
    snGrad="snGrad(rhok)",
)
@PimpleFvSolution.add("U", backend="openfoam")
@PimpleFvSolution.relax("U", kind="equations")
def momentum_boussinesq(
    U: volVectorField,
    phi: surfaceScalarField,
    p: volScalarField,
    viscousStress: Annotated[ViscousStress, "models"],
    pimple_control: Annotated[Any, "models"],
    p_rgh: volScalarField,
    rhok: volScalarField,
    ghf: surfaceScalarField,
    ctx: Context,
) -> FieldUpdates:
    mesh = U.mesh()

    # Refresh nuEff where it is consumed (see ``momentum``).
    with telemetry.span("momentum.assemble"):
        viscousStress.update(ctx)
        prepare_boundaries(ctx, "U")
        UEqn = fvVectorMatrix(fvm.ddt(U) + fvm.div(phi, U) + viscousStress.divDevReff(U))
        UEqn.relax()

    if pimple_control.momentumPredictor():
        with telemetry.span("momentum.solve"):
            # Explicit final-iteration flag (see ``momentum``): pick UFinal via
            # U.select rather than the mesh finalIteration state.
            fvVectorMatrix(
                UEqn - fvc.reconstruct((-ghf * fvc.snGrad(rhok) - fvc.snGrad(p_rgh)) * mesh.magSf())
            ).solve(U.select(pimple_control.finalIter()))

    return FieldUpdates({"UEqn": UEqn, "U": U})


@pimple.operation(operation_number="2.2", depends_on=["momentum_boussinesq"])
@BoussinesqFvSchemes.add(
    grad="grad(p_rgh)",
    laplacian="laplacian(rAUf,p_rgh)",
    snGrad="snGrad(p_rgh)",
)
@BoussinesqFvSolution.add("p_rgh", backend="openfoam")
def continuity_boussinesq(
    ctx: Context,
    U: volVectorField,
    p: volScalarField,
    phi: surfaceScalarField,
    UEqn: fvVectorMatrix,
    pimple_control: Annotated[Any, "models"],
    cumulativeContErr: Annotated[list[float], "models"],
    pressure_reference: Annotated[PressureReference, "models"],
    p_rgh: volScalarField,
    rhok: volScalarField,
    gh: volScalarField,
    ghf: surfaceScalarField,
) -> FieldUpdates:
    pRefCell = pressure_reference.cell
    pRefValue = pressure_reference.value
    mesh = U.mesh()

    while pimple_control.correct():
        with telemetry.span("pressure.flux"):
            rAU = volScalarField(pyf.Word("rAU"), 1.0 / UEqn.A())
            rAUf = surfaceScalarField(pyf.Word("rAUf"), fvc.interpolate(rAU))
            HbyA = constrain_hbya(ctx, rAU * UEqn.H(), U, p_rgh)

            phig = surfaceScalarField(
                pyf.Word("phig"), -rAUf * ghf * fvc.snGrad(rhok) * mesh.magSf()
            )
            phiHbyA = surfaceScalarField(
                pyf.Word("phiHbyA"),
                fvc.flux(HbyA) + rAUf * ddt_corr(ctx, U, phi) + phig,
            )

            pyf.constrainPressure(p_rgh, U, phiHbyA, rAUf)

        while pimple_control.correctNonOrthogonal():
            with telemetry.span("pressure.assemble"):
                prepare_boundaries(ctx, "p_rgh")
                pEqn = fvScalarMatrix(fvm.laplacian(rAUf, p_rgh) - fvc.div(phiHbyA))
                pEqn.setReference(pRefCell, pRefValue, pressure_reference.needs_ref)
            with telemetry.span("pressure.solve", final=pimple_control.finalInnerIter()):
                pEqn.solve(p_rgh.select(pimple_control.finalInnerIter()))
            update_boundaries(ctx, "p_rgh")

            if pimple_control.finalNonOrthogonalIter():
                phi.assign(phiHbyA - pEqn.flux())

        U.assign(HbyA + rAU * fvc.reconstruct((phig - pEqn.flux()) / rAUf))
        update_boundaries(ctx, "U")
        U.correctBoundaryConditions()
        p.assign(p_rgh + rhok * gh)

        sum_local, global_err = pyf.computeContinuityErrors(phi)
        cumulativeContErr[0] += global_err
        pyf.Info(
            f"time step continuity errors : sum local = {sum_local}, "
            f"global = {global_err}, cumulative = {cumulativeContErr[0]}"
        )

    return FieldUpdates({"U": U, "p": p, "phi": phi, "p_rgh": p_rgh})


def _alias_operation(
    op_func: Callable[..., Any],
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


@pimple.operation_collection
def collected_operations(self: Any) -> Operations:
    """Wrap momentum/continuity inside the PIMPLE inner loop.

    Dispatches to boussinesq variants when the run's ``use_boussinesq`` is set
    (the boussinesq plugin flips that flag during its resolve stage).
    """
    model_ops = Operations()
    model_ops.add(
        Operation(
            func=IterativeOp(inner_loop),
            metadata=OperationMetadata(op_name="inner_loop"),
        )
    )

    if self.config.use_boussinesq:
        momentum_op = momentum_boussinesq
        continuity_op = continuity_boussinesq
    else:
        momentum_op = momentum
        continuity_op = continuity
        # Plain PIMPLE arm only: the boussinesq arm's gh/ghf are tied to the cell
        # centres, which a mesh move would silently invalidate.
        model_ops.add(
            _alias_operation(
                pimple.wrap_operation(mesh_update, self),
                operation_name="mesh_update",
                depends_on=[],
            )
        )

    wrapped_momentum = pimple.wrap_operation(momentum_op, self)
    wrapped_continuity = pimple.wrap_operation(continuity_op, self)

    model_ops.add(_alias_operation(wrapped_momentum, operation_name="momentum", depends_on=[]))
    model_ops.add(
        _alias_operation(
            wrapped_continuity,
            operation_name="continuity",
            depends_on=["momentum"],
        )
    )
    return model_ops
