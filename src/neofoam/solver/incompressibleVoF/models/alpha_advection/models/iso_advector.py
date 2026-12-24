# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""isoAdvector alpha-advection scheme (interIsoFoam-based).

Geometric VoF advection, a member of the ``advectionModel`` family. The
interface is reconstructed (``reconstructionScheme``, e.g. isoAlpha) and
``alpha1`` is advected geometrically by the C++ ``Foam::isoAdvection`` object
(bound as ``pybFoam.multiphase.isoAdvection``), which reads its controls from the case's
``system/fvSolution`` ``solvers."alpha.water"`` sub-dict at construction.

Unlike MULES there is no ``nAlphaCorr``/``MULESCorr``/interface-compression loop:
the advector is constructed **once** (mirroring interIsoFoam's createFields.H) and
its ``advect`` is called each outer corrector. This model owns the shared VoF
fields (via ``shared_field_build_steps``) plus an ``advector`` model, and exposes
the same ``alpha_advection`` operation contract (updates ``alpha1``/``alpha2`` and
``rho``/``rhoPhi``).

Per-pass sequence (transcription of interIsoFoam ``alphaEqn.H``): make ``U``
relative to the mesh motion → ``advect`` → make ``U`` absolute again →
``rhoPhi = getRhoPhi(rho1, rho2)`` → ``alpha2 = 1 - alpha1`` →
``mixture.correct()``. ``alphaEqnSubCycle.H`` then runs that pass
``nAlphaSubCycles`` times over a sub-cycled ``Foam::Time``, sums ``rhoPhi`` over
the sub-steps, and closes the step with ``rho = alpha1*rho1 + alpha2*rho2``.
"""

from pathlib import Path
from typing import Annotated, Any

import pybFoam as pyf
import pybFoam.multiphase as multiphase
from pybFoam import (
    fvc,
    surfaceScalarField,
    volScalarField,
    volVectorField,
)

from neofoam.fields.mixed import update_boundaries
from neofoam.foam.initialization import read_vol_field
from neofoam.framework.context import Context, FieldUpdates
from neofoam.framework.initialization import model
from neofoam.framework.operations import (
    Operation,
    Operations,
    SequentialOp,
)
from neofoam.framework.types import OperationMetadata
from neofoam.io import OF, BaseConfig, IOStrategy, Label, mentions

from ..advectionModel import Model, advectionModel
from ..shared import MixtureProtocol, alpha_sub_cycle, shared_field_build_steps

__all__ = ["AlphaSubCyclesConfig", "PorosityPropertiesConfig", "iso_advector"]

iso_advector = Model("isoAdvector").register_with(advectionModel).labeled("isoAdvector")


@IOStrategy(OF("system/fvSolution", subdict="solvers"))
class AlphaSubCyclesConfig(BaseConfig):
    """The one ``alphaControls.H`` entry interIsoFoam reads from a ``solvers`` "alpha.*" block.

    Load it per alpha field with ``subdict=("solvers", alpha_name)``: the block is named
    after the phase and usually matched by a regex key (``"alpha.water.*"``). Carries
    none of MULES' controls (``AlphaControlsConfig``), which isoAdvector does not read.
    Not declared on a model: the per-spec ``fvSolution`` slice round-trips the block.
    """

    nAlphaSubCycles: Label = 1


@IOStrategy(OF("constant/porosityProperties"))
class PorosityPropertiesConfig(BaseConfig):
    """``constant/porosityProperties`` — isoAdvector's porosity switch.

    When it is on, ``isoAdvection``'s constructor looks a ``porosity`` field up
    in the object registry, so the field read has to be ordered ahead of the
    advector. Most cases ship no such file; the runtime then loads the default.
    """

    porosityEnabled: bool = False


# Declared so the switch is part of this model's exported schema set; the runtime
# loads it, with the defaults when the case ships no such file.
iso_advector.config(PorosityPropertiesConfig)


# ---------------------------------------------------------------------------
# Build: the shared VoF fields + the isoAdvection advector (constructed once)
# ---------------------------------------------------------------------------


@iso_advector.build
def build(self: object, porosity: PorosityPropertiesConfig) -> list[object]:
    """Register the shared VoF fields plus the persistent isoAdvection advector.

    The advector holds references to alpha1/phi/U and is reused each step, so it
    is created as a model in the init graph (interIsoFoam createFields.H).
    """

    def create_advector(context: dict[str, Any]) -> Any:
        return multiphase.isoAdvection(
            context["fields.alpha1"],
            context["fields.phi"],
            context["fields.U"],
        )

    steps = shared_field_build_steps()
    advector_depends_on = ["fields.alpha1", "fields.phi", "fields.U"]
    if porosity.porosityEnabled:
        # createPorosity.H: isoAdvection's constructor looks "porosity" up in the
        # object registry and aborts when the switch is on but the field is absent,
        # so the read has to be ordered ahead of the advector.
        steps.append(read_vol_field(volScalarField, "porosity"))
        advector_depends_on.append("fields.porosity")
    steps.append(model("advector", create_advector, depends_on=advector_depends_on))
    return steps


# ---------------------------------------------------------------------------
# Operation
# ---------------------------------------------------------------------------


def read_n_alpha_sub_cycles(alpha_name: str) -> int:
    """``nAlphaSubCycles`` for *alpha_name*, read from ``system/fvSolution``.

    Re-read on every alpha solve, as ``alphaControls.H`` does, so a
    ``runTimeModifiable`` case can change it mid-run.
    """
    if not mentions(Path("system/fvSolution"), {("solvers", alpha_name)}):
        return AlphaSubCyclesConfig().nAlphaSubCycles
    return AlphaSubCyclesConfig.load(subdict=("solvers", alpha_name)).nAlphaSubCycles


def advect_alpha(
    ctx: Context,
    alpha1: volScalarField,
    alpha2: volScalarField,
    rhoPhi: surfaceScalarField,
    U: volVectorField,
    mixture: MixtureProtocol,
    advector: Any,
) -> None:
    """One pass of interIsoFoam's ``alphaEqn.H``: advect ``alpha1``, update ``rhoPhi``.

    On a moving mesh the pass is bracketed by native's
    ``U -= fvc::reconstruct(mesh.phi())`` / ``U += …``: isoAdvection interpolates
    ``U`` onto the iso-face centres, so — unlike the already-relative ``phi`` — it
    must be handed the velocity relative to the mesh motion.
    """
    mesh = alpha1.mesh()
    # Held across the advect call rather than rebuilt after it (advect() changes
    # neither the geometry nor the motion flux); materialised because
    # fvc.reconstruct hands back a single-use ``tmp``.
    mesh_velocity = (
        volVectorField(pyf.Word("meshU"), fvc.reconstruct(mesh.phi())) if mesh.moving() else None
    )

    if mesh_velocity is not None:
        U.assign(U - mesh_velocity)

    advector.advect()
    update_boundaries(ctx, alpha1.name())

    if mesh_velocity is not None:
        U.assign(U + mesh_velocity)

    rhoPhi.assign(advector.get_rho_phi(mixture.rho1(), mixture.rho2()))
    alpha2.assign(-alpha1 + 1.0)
    mixture.correct()


@iso_advector.operation(operation_number="2.0")
def alpha_advection(
    alpha1: volScalarField,
    alpha2: volScalarField,
    phi: surfaceScalarField,
    rhoPhi: surfaceScalarField,
    rho: volScalarField,
    U: volVectorField,
    mixture: Annotated[MixtureProtocol, "models"],
    advector: Annotated[Any, "models"],
    # Without a context, as in a direct call, there are no Python boundary conditions
    ctx: Context = Context(fields={}, models={}),
) -> FieldUpdates:
    """Advect alpha geometrically (isoAdvector) and update rho / rhoPhi.

    Transcribes interIsoFoam's ``alphaEqnSubCycle.H``: ``nAlphaSubCycles`` passes
    of :func:`advect_alpha` over a sub-cycled ``Foam::Time``, with ``rhoPhi``
    accumulated as the sub-step-length-weighted mean. ``rho`` is rebuilt once
    after the sub-cycle: writing it rolls its old-time value, which the momentum
    ``fvm::ddt(rho, U)`` needs from the start of the real time step.
    """
    n_alpha_sub_cycles = read_n_alpha_sub_cycles(alpha1.name())

    if n_alpha_sub_cycles > 1:
        total_delta_t = alpha1.mesh().time().deltaTValue()
        rho_phi_sum = surfaceScalarField(pyf.Word("rhoPhiSum"), 0.0 * rhoPhi)
        with alpha_sub_cycle(alpha1, n_alpha_sub_cycles) as runtime:
            for _ in range(n_alpha_sub_cycles):
                runtime.increment()
                advect_alpha(ctx, alpha1, alpha2, rhoPhi, U, mixture, advector)
                rho_phi_sum.assign(rho_phi_sum + (runtime.deltaTValue() / total_delta_t) * rhoPhi)
        rhoPhi.assign(rho_phi_sum)
    else:
        advect_alpha(ctx, alpha1, alpha2, rhoPhi, U, mixture, advector)

    rho.assign(alpha1 * mixture.rho1() + alpha2 * mixture.rho2())
    # interIsoFoam.C:166 — one more correct() after the whole alpha block; an
    # alphaContactAngle patch rewrites alpha1's gradient on every call.
    mixture.correct()
    return FieldUpdates({"alpha1": alpha1, "alpha2": alpha2, "rho": rho, "rhoPhi": rhoPhi, "U": U})


# ---------------------------------------------------------------------------
# Operation collection: expose alpha_advection
# ---------------------------------------------------------------------------


@iso_advector.operation_collection
def collected_operations(self: object) -> Operations:
    # The collection path bypasses the spec's default operation wrapping, so
    # wrap alpha_advection with dependency resolution here (``self`` is the
    # bound runtime).
    wrapped_alpha_advection = iso_advector.wrap_operation(alpha_advection, self)
    model_ops = Operations()
    model_ops.add(
        Operation(
            func=SequentialOp(wrapped_alpha_advection),
            metadata=OperationMetadata(
                op_name="alpha_advection",
                depends_on=[],
                before=[],
                shape="box",
                color="lightgreen",
            ),
        )
    )
    return model_ops
