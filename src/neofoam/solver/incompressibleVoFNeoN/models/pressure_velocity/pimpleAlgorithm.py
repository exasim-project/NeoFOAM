# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""interFoam's UEqn.H and pEqn.H on NeoN, laminar, with the summed face forces."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Optional

import neon._neon as nn
from pydantic import field_validator

import neofoam.neofoam_bindings as nfb
from neofoam.algorithms import PressureReference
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
from neofoam.foam.schemes import Euler
from neofoam.framework.context import FieldUpdates
from neofoam.framework.initialization import field, model
from neofoam.framework.model import Model
from neofoam.framework.operations import Operation, Operations, SequentialOp
from neofoam.framework.types import OperationMetadata
from neofoam.io import OF, IOStrategy
from neofoam.io.dictread import Leaf, read_section
from neofoam.solver.incompressibleVoF.configs import TurbulencePropertiesConfig
from neofoam.solver.incompressibleVoF.models.pressure_velocity.control_factory import (
    VofPimpleAlgorithmConfig,
)

from .._schemes import _check_linear_interpolation, _declared_schemes, _load_schemes
from ..alpha_advection.mules import MixtureFields

__all__ = [
    "PimpleVoFControls",
    "PimpleVoFState",
    "PressureFields",
    "VofNeoNPimpleAlgorithmConfig",
    "pimpleVoFNeoN",
]

pimpleVoFNeoN = Model("PimpleVoFNeoN")

# Surfaced through configurations(solver); the build loads the schemes to refuse what is
# not implemented.
PimpleFvSchemes = pimpleVoFNeoN.config(fvSchemes)
PimpleFvSolution = pimpleVoFNeoN.config(fvSolution)

# The interpolationSchemes entries of pEqn.H that nfb.linear_interpolate / nfb.flux evaluate
# linearly; flux(U) is OpenFOAM's own createPhi.
_LINEAR_INTERPOLATIONS = ("interpolate(rAU)", "flux(HbyA)", "interpolate((rho*rAU))")
# U patch types that carry no flux, so adjustPhi has nothing to balance on a closed domain;
# a coupled patch (cyclic) is skipped by adjustPhi itself.
_NO_FLUX_U_TYPES = frozenset(
    {"noSlip", "slip", "empty", "symmetry", "symmetryPlane", "wedge", "cyclic"}
)


@IOStrategy(OF("system/fvSolution", subdict="PIMPLE"))
class VofNeoNPimpleAlgorithmConfig(VofPimpleAlgorithmConfig):
    """The ``PIMPLE`` block as incompressibleVoFNeoN reads it, with ``pimpleControl``'s defaults.

    ``nCorrectors`` defaults to OpenFOAM's 1; the shared config's 2 serves the single-phase
    solvers. The solver runs ``momentumPredictor no``, ``nOuterCorrectors 1`` and
    ``frozenFlow no`` only, and refuses the rest at build; the starter block is such a block.
    The pressure reference of a closed domain, ``pRefCell`` or ``pRefPoint`` with ``pRefValue``,
    has no default, as in OpenFOAM's ``setRefCell``: an open domain leaves it unset. Load it
    with ``VofNeoNPimpleAlgorithmConfig.load(validate=False)``; plain data.

    Example::

        controls = VofNeoNPimpleAlgorithmConfig.load(validate=False)
        controls.nCorrectors
    """

    nCorrectors: int = 1
    pRefCell: Optional[int] = None
    pRefPoint: Optional[tuple[float, float, float]] = None
    pRefValue: Optional[float] = None

    @field_validator("pRefPoint", mode="before")
    @classmethod
    def _parse_point(cls, value: Any) -> Any:
        """An OpenFOAM vector ``(x y z)`` as the reader returns it, a string."""
        if isinstance(value, str):
            return tuple(float(part) for part in value.strip().strip("()").split())
        return value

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
class PimpleVoFControls:
    """The ``PIMPLE`` corrector counts and the running continuity error.

    Read once at build; the continuity step updates the error, so one time loop owns it.

    Example::

        PimpleVoFControls(n_correctors=2, n_non_orthogonal_correctors=0)
    """

    n_correctors: int
    n_non_orthogonal_correctors: int
    cumulative_continuity_error: float = 0.0


@dataclass(frozen=True)
class PimpleVoFState:
    """What the PIMPLE operations share for the run: controls, nut, face force, grad(U), runtime.

    Use it through the ``pimple_state`` model; built once, after the fields. Not
    thread-safe: the continuity step updates ``controls``. ``nut`` is the laminar
    stress's turbulent viscosity, zero and never written. ``face_force`` is
    ``surfaceForces.face_force``, which the surface_forces operation writes before
    continuity reads it. ``p_rgh_relaxation_factor`` is 1 when p_rgh is not relaxed.

    Example::

        def operation(pimple_state: Annotated[PimpleVoFState, "models"]) -> None: ...
    """

    controls: PimpleVoFControls
    nut: Any
    face_force: Any
    grad_op: Any
    runtime: Any
    p_rgh_relaxation_factor: float


@dataclass(frozen=True)
class PressureFields:
    """``p_rgh``, the static pressure ``p``, the gravity heads ``gh``/``ghf`` and their levels.

    Use it through the ``pressure_fields`` model; the same field objects are in
    ``Context.fields`` and the continuity step overwrites ``p_rgh`` and ``p`` in place.
    ``reference`` levels them on a closed domain; ``frame_gravity`` moves ``gh``/``ghf``
    with the frame acceleration, a no-op without ``constant/frameAcceleration``.

    Example::

        def operation(pressure_fields: Annotated[PressureFields, "models"]) -> None: ...
    """

    p_rgh: Any
    p: Any
    gh: Any
    ghf: Any
    reference: PressureReference
    frame_gravity: nfb.FrameGravity


def _read_pimple_controls() -> PimpleVoFControls:
    """The ``PIMPLE`` dict of ``system/fvSolution``, refusing what this solver does not run."""
    pimple = VofNeoNPimpleAlgorithmConfig.load(validate=False)
    if pimple.momentumPredictor:
        raise NotImplementedError(
            "incompressibleVoFNeoN: momentumPredictor yes is not implemented; set it to no"
        )
    if pimple.nOuterCorrectors != 1:
        raise NotImplementedError("incompressibleVoFNeoN: only nOuterCorrectors 1 is implemented")
    if pimple.frozenFlow:
        raise NotImplementedError("incompressibleVoFNeoN: frozenFlow yes is not implemented")
    return PimpleVoFControls(
        n_correctors=pimple.nCorrectors,
        n_non_orthogonal_correctors=pimple.nNonOrthogonalCorrectors,
    )


def _check_laminar() -> None:
    """Refuse a RAS or LES case: the stress is the laminar mixture's (nut = 0)."""
    simulation_type = TurbulencePropertiesConfig.load(validate=False).simulationType
    if simulation_type != "laminar":
        raise NotImplementedError(
            f"incompressibleVoFNeoN supports laminar only (simulationType {simulation_type}); "
            "turbulence is planned for 0.5"
        )


def _check_schemes() -> None:
    """Refuse a ddt(rho,U) other than Euler and a non-linear interpolation this port evaluates.

    rhoPhi is alphaEqn.H's Euler branch. The schemes are the declared entries of the case,
    a regex key or the section ``default`` filling one the case does not spell.
    """
    schemes = _load_schemes(PimpleFvSchemes)
    ddt = _declared_schemes(schemes, "ddtSchemes")["ddt(rho,U)"]
    if not isinstance(ddt, Euler):
        raise NotImplementedError(
            f"incompressibleVoFNeoN: ddtSchemes/ddt(rho,U) (else ddtSchemes/default) is "
            f"{ddt.openfoam_str()!r}; only Euler is implemented"
        )
    _check_linear_interpolation(schemes, _LINEAR_INTERPOLATIONS)


def _is_no_flux_patch(patch: dict[str, Leaf]) -> bool:
    """Whether a U patch carries no flux: a no-flux type or ``fixedValue uniform (0 0 0)``."""
    patch_type = getattr(patch.get("type"), "text", None)
    if patch_type in _NO_FLUX_U_TYPES:
        return True
    tokens = getattr(patch.get("value"), "text", "").replace("(", " ").replace(")", " ").split()
    # Only plain zeros ("0", "-0", "0.0") count; anything else may be a nonzero velocity.
    return (
        patch_type == "fixedValue"
        and tokens[:1] == ["uniform"]
        and len(tokens) == 4
        and all(token.strip("+-0.") == "" for token in tokens[1:])
    )


def _check_no_boundary_flux(u_file: Path) -> None:
    """Refuse a U patch that may carry flux into a closed domain: adjustPhi is not ported.

    interFoam balances such a flux with ``adjustPhi`` before the p_rgh solve; without it the
    pressure equation of a closed domain has an inconsistent source. Conservatively only
    the no-flux types and a zero ``fixedValue`` pass, whatever the flux would sum to.
    """
    open_patches = {
        name: getattr(patch.get("type"), "text", None)
        for name, patch in read_section(u_file, "boundaryField").items()
        if not _is_no_flux_patch(patch)
    }
    if open_patches:
        raise NotImplementedError(
            f"incompressibleVoFNeoN: p_rgh needs a pressure reference (no patch fixes it), and "
            f"{u_file} has patches that may carry flux {open_patches}; interFoam's adjustPhi, "
            "which balances that flux, is not implemented. A closed domain runs with U patches "
            "noSlip, slip, symmetry, symmetryPlane, empty, wedge, cyclic or fixedValue "
            "uniform (0 0 0) only"
        )


def _read_pressure_reference(runtime: Any) -> PressureReference:
    """interFoam's ``setRefCell(p, p_rgh, pimple.dict(), pRefCell, pRefValue)``.

    A closed domain (no patch fixes p_rgh) pins each p_rgh solve in ``pRefCell`` (or the
    cell of ``pRefPoint``) and levels p to ``pRefValue`` there; its U patches must carry no
    flux.
    """
    cell, value, needs_ref = nfb.set_ref_cell(runtime, "p", "PIMPLE", solved_field_name="p_rgh")
    if needs_ref:
        _check_no_boundary_flux(Path(str(runtime.mesh.time().timeName())) / "U")
    return PressureReference(cell=cell, value=value, needs_ref=needs_ref)


def _static_pressure(p_rgh: Any, p: Any, rho: Any, gh: Any, reference: PressureReference) -> None:
    """pEqn.H's ``p == p_rgh + rho*gh``, then on a closed domain p at pRefValue in pRefCell."""
    nfb.update_static_pressure(p_rgh, rho, gh, p)
    if reference.needs_ref:
        p += reference.value - nfb.cell_value(p, reference.cell)
        p_rgh[:] = p - rho * gh


def _read_controls() -> PimpleVoFControls:
    """The corrector counts, after refusing the case settings this solver does not run."""
    _check_laminar()
    _check_schemes()
    return _read_pimple_controls()


@pimpleVoFNeoN.build
def build(self: Any) -> list[Any]:
    """U, p_rgh, gh/ghf, the static pressure p and the PIMPLE state."""

    def create_frame_gravity(ctx: dict[str, Any]) -> Any:
        """gh/ghf at the start time: g - a(t) when constant/frameAcceleration exists."""
        runtime = ctx["_neon_runtime"]
        frame_gravity = nfb.FrameGravity(runtime)
        frame_gravity.update(runtime.t, ctx["fields.gh"], ctx["fields.ghf"])
        return frame_gravity

    def create_p(ctx: dict[str, Any]) -> Any:
        # createFields.H levels p and p_rgh at once on a closed domain.
        p = nfb.create_uniform_volume_field(ctx["_neon_runtime"], "p", 0.0)
        _static_pressure(
            ctx["fields.p_rgh"],
            p,
            ctx["fields.rho"],
            ctx["fields.gh"],
            ctx["models.pressure_reference"],
        )
        return p

    def create_pressure_fields(ctx: dict[str, Any]) -> PressureFields:
        return PressureFields(
            p_rgh=ctx["fields.p_rgh"],
            p=ctx["fields.p"],
            gh=ctx["fields.gh"],
            ghf=ctx["fields.ghf"],
            reference=ctx["models.pressure_reference"],
            frame_gravity=ctx["models.frame_gravity"],
        )

    def create_state(ctx: dict[str, Any]) -> PimpleVoFState:
        runtime = ctx["_neon_runtime"]
        return PimpleVoFState(
            controls=_read_controls(),
            nut=nfb.create_uniform_volume_field(runtime, "nut", 0.0),
            face_force=ctx["models.surface_forces"].face_force,
            # gradSchemes/grad(U) as the case writes it (default when absent).
            grad_op=nfb.GradScheme(runtime, "U"),
            runtime=runtime,
            # nOuterCorrectors 1 makes the only pass final: p_rgh.relax() takes p_rghFinal
            # alone, no relaxation without it.
            p_rgh_relaxation_factor=PimpleFvSolution.load_relaxation_factors().field_factor(
                "p_rgh", True
            ),
        )

    return [
        field(
            "U",
            lambda ctx: nfb.read_vector_volume_field(ctx["_neon_runtime"], "U"),
            depends_on=["_neon_runtime"],
            write=True,
        ),
        field(
            "p_rgh",
            lambda ctx: nfb.read_scalar_volume_field(ctx["_neon_runtime"], "p_rgh"),
            depends_on=["_neon_runtime"],
            write=True,
        ),
        field("gh", lambda ctx: nfb.create_gh(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]),
        field(
            "ghf", lambda ctx: nfb.create_ghf(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]
        ),
        model(
            "frame_gravity",
            create_frame_gravity,
            depends_on=["_neon_runtime", "fields.gh", "fields.ghf"],
        ),
        model(
            "pressure_reference",
            lambda ctx: _read_pressure_reference(ctx["_neon_runtime"]),
            depends_on=["_neon_runtime", "fields.p_rgh"],
        ),
        field(
            "p",
            create_p,
            depends_on=[
                "fields.p_rgh",
                "fields.rho",
                "models.frame_gravity",
                "models.pressure_reference",
            ],
            write=True,
        ),
        model(
            "pressure_fields",
            create_pressure_fields,
            depends_on=[
                "fields.p_rgh",
                "fields.p",
                "fields.gh",
                "fields.ghf",
                "models.pressure_reference",
                "models.frame_gravity",
            ],
        ),
        model(
            "pimple_state",
            create_state,
            depends_on=["_neon_runtime", "models.surface_forces"],
        ),
    ]


@pimpleVoFNeoN.operation(operation_number="1.8")
def rotate_old_times(
    U: Any,
    mixture: Annotated[MixtureFields, "models"],
) -> FieldUpdates:
    """Store U and phi as their old times, the values ddt(rho, U) and ddtCorr read.

    Step it once per time step, after ``increment_time`` and before any operation that
    reads U or phi (alpha_advection is the first): a call after continuity wrote them
    would make the old times this step's new values.

    Example::

        time_builder.step(loop_ops["increment_time"])
        time_builder.step(pimple_ops["rotate_old_times"])
    """
    nn.rotate_old_times(U)
    nn.rotate_old_times(mixture.phi)
    return FieldUpdates({})


@pimpleVoFNeoN.operation(operation_number="2.1")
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
    U: Any,
    mixture: Annotated[MixtureFields, "models"],
    pimple_state: Annotated[PimpleVoFState, "models"],
) -> FieldUpdates:
    """Assemble interFoam's UEqn (no predictor solve: momentumPredictor no)."""
    runtime, rho = pimple_state.runtime, mixture.rho
    # divDevRhoReff of the laminar model: nuEff = nu (calcNu), the coefficient rho*nu.
    rho_nu = rho * mixture.nu
    rho_nu_f = nfb.linear_interpolate(runtime, rho_nu)
    # NeoN looks the laplacian scheme up by its coefficient's name: interFoam's key.
    rho_nu_f.name = "(rho*nuEff)"
    # The keep_alive chain (PDESolverVec3 -> expression -> operators) keeps the fields the
    # operators reference, grad_u among them, alive as long as UEqn lives.
    grad_u = pimple_state.grad_op.grad_tensor(U)

    # ddt(rho,U) is Euler (checked at build), the branch alphaEqn.H forms rhoPhi for.
    UEqn = nfb.PDESolverVec3(
        nn.imp.ddt(rho, U)
        + nn.imp.div(mixture.rhoPhi, U)
        - nn.imp.laplacian(rho_nu_f, U)
        + nfb.viscous_stress(rho_nu, pimple_state.nut, grad_u),
        U,
        runtime,
    )
    UEqn.set_final_iter(True)
    UEqn.relax()
    UEqn.assemble_and_relax()
    return FieldUpdates({"UEqn": UEqn, "grad_u": grad_u, "U": U})


def _p_rgh_equation(
    p_rgh: Any, rAUf: Any, phiHbyA: Any, reference: PressureReference, runtime: Any
) -> Any:
    """The p_rgh equation of pEqn.H, pinned in the reference cell on a closed domain."""
    p_rghEqn = nfb.PDESolverScalar(
        nn.imp.laplacian(rAUf, p_rgh) - nn.exp.div(phiHbyA), p_rgh, runtime
    )
    # nfb.flux adds back the stored non-orthogonal correction.
    p_rghEqn.keep_face_flux_correction()
    if reference.needs_ref:
        # pEqn.H's setReference: pinned at p_rgh's current value, pRefValue levels p later.
        p_rghEqn.set_reference(reference.cell, nfb.cell_value(p_rgh, reference.cell))
    return p_rghEqn


def _store_prev_iter(p_rgh: Any, factor: float) -> Optional[nfb.ScalarFieldRelaxationSnapshot]:
    """pimple.loop()'s storePrevIter: a snapshot of p_rgh only when it is relaxed."""
    return nfb.field_relaxation_snapshot(p_rgh) if factor != 1 else None


def _relax(
    p_rgh: Any, prev_p_rgh: Optional[nfb.ScalarFieldRelaxationSnapshot], factor: float
) -> None:
    """pEqn.H's ``p_rgh.relax()``: internal and boundary values, without re-evaluating them."""
    if prev_p_rgh is not None:
        nfb.relax(p_rgh, prev_p_rgh, factor)


def _report_continuity_errors(phi: Any, pimple_state: PimpleVoFState) -> None:
    """continuityErrs.H."""
    controls = pimple_state.controls
    sum_local, global_err = nfb.compute_continuity_error(phi, pimple_state.runtime)
    controls.cumulative_continuity_error += global_err
    print(
        f"time step continuity errors : sum local = {sum_local}, "
        f"global = {global_err}, cumulative = {controls.cumulative_continuity_error}"
    )


@pimpleVoFNeoN.operation(operation_number="2.2", depends_on=["momentum"])
@PimpleFvSchemes.add(
    laplacian="laplacian(rAUf,p_rgh)",
    interpolation=["flux(U)", *_LINEAR_INTERPOLATIONS],
    snGrad=["snGrad(p_rgh)", "snGrad(rho)"],
)
@PimpleFvSolution.add("p_rgh", backend="ginkgo")
@PimpleFvSolution.relax("p_rgh", kind="fields")
def continuity(
    U: Any,
    UEqn: Any,
    mixture: Annotated[MixtureFields, "models"],
    pressure_fields: Annotated[PressureFields, "models"],
    pimple_state: Annotated[PimpleVoFState, "models"],
) -> FieldUpdates:
    """The p_rgh correctors of pEqn.H, then ``p = p_rgh + rho*gh``, levelled if closed."""
    runtime, rho, phi = pimple_state.runtime, mixture.rho, mixture.phi
    p_rgh, reference = pressure_fields.p_rgh, pressure_fields.reference
    n_correctors = pimple_state.controls.n_correctors
    n_non_orthogonal = pimple_state.controls.n_non_orthogonal_correctors
    relaxation_factor = pimple_state.p_rgh_relaxation_factor
    # p_rgh is unchanged since the outer pass began.
    prev_p_rgh = _store_prev_iter(p_rgh, relaxation_factor)
    for corrector in range(n_correctors):
        rAU, hByA = nfb.compute_rau_and_hbya(UEqn)
        rAUf = nfb.linear_interpolate(runtime, rAU)
        nfb.constrain_hbya(U, p_rgh, hByA)
        phig = nfb.buoyancy_flux(pimple_state.face_force, rAUf)
        # The ddtCorr weight is interpolate(rho*rAU); phig and the laplacian take plain rAUf.
        phiHbyA = (
            nfb.exp.flux(hByA)
            + nfb.linear_interpolate(runtime, rho * rAU)
            * nfb.ddt_flux_corr(U, phi, runtime.dt, UEqn.ddt_scheme())
            + phig
        )
        # After phig: the fixedFluxPressure gradient balances the face-force flux at the walls.
        nfb.constrain_pressure(p_rgh, U, phiHbyA, rAUf)
        for non_orthogonal in range(n_non_orthogonal + 1):
            p_rghEqn = _p_rgh_equation(p_rgh, rAUf, phiHbyA, reference, runtime)
            final_non_orthogonal = non_orthogonal == n_non_orthogonal
            # p_rgh.select(pimple.finalInnerIter()): p_rghFinal on the very last solve only.
            p_rghEqn.set_final_iter(corrector == n_correctors - 1 and final_non_orthogonal)
            p_rghEqn.solve()
            p_rgh.correct_boundary_conditions()
            if final_non_orthogonal:
                # pEqn.H: phi = phiHbyA - p_rghEqn.flux(), p_rgh.relax(), then U from
                # phig - p_rghEqn.flux() of the relaxed p_rgh.
                phi[:] = phiHbyA - nfb.flux(p_rghEqn)
                _relax(p_rgh, prev_p_rgh, relaxation_factor)
                nfb.update_velocity_buoyant_split(hByA, rAU, phig - nfb.flux(p_rghEqn), rAUf, U)
                U.correct_boundary_conditions()
        _report_continuity_errors(phi, pimple_state)
        # Per corrector as pEqn.H on a closed domain: the next solve starts from the levelled
        # p_rgh. An open domain needs p only once, after the last corrector.
        if reference.needs_ref or corrector == n_correctors - 1:
            _static_pressure(p_rgh, pressure_fields.p, rho, pressure_fields.gh, reference)
    return FieldUpdates({"U": U, "phi": phi, "p_rgh": p_rgh, "p": pressure_fields.p})


@pimpleVoFNeoN.operation(operation_number="1.9")
def frame_gravity(
    pressure_fields: Annotated[PressureFields, "models"],
    pimple_state: Annotated[PimpleVoFState, "models"],
) -> FieldUpdates:
    """gh/ghf for g - a(t) at the new time; a no-op without ``constant/frameAcceleration``."""
    pressure_fields.frame_gravity.update(
        pimple_state.runtime.t, pressure_fields.gh, pressure_fields.ghf
    )
    return FieldUpdates({})


def _sequential(func: Callable[..., Any], name: str, depends_on: list[str]) -> Operation:
    return Operation(
        func=SequentialOp(func),
        metadata=OperationMetadata(
            op_name=name, depends_on=depends_on, shape="box", color="lightblue"
        ),
    )


@pimpleVoFNeoN.operation_collection
def collected_operations(self: Any) -> Operations:
    """Expose ``frame_gravity``, ``rotate_old_times``, ``momentum`` and ``continuity``."""
    model_ops = Operations()
    model_ops.add(
        _sequential(pimpleVoFNeoN.wrap_operation(frame_gravity, self), "frame_gravity", [])
    )
    model_ops.add(
        _sequential(pimpleVoFNeoN.wrap_operation(rotate_old_times, self), "rotate_old_times", [])
    )
    model_ops.add(_sequential(pimpleVoFNeoN.wrap_operation(momentum, self), "momentum", []))
    model_ops.add(
        _sequential(pimpleVoFNeoN.wrap_operation(continuity, self), "continuity", ["momentum"])
    )
    return model_ops
