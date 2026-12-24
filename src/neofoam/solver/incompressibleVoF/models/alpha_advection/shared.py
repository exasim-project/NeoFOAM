# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Shared build + types for the alpha-advection family.

Every advection scheme (MULES, isoAdvector, …) owns the *same* set of fields —
``phi``, ``mixture``, ``alpha1``, ``alpha2``, ``rho``, ``rhoPhi`` — and only its
per-step ``alpha_advection`` operation differs. That common initialisation lives
here so each family member's ``@build`` is a one-liner returning these steps
(isoAdvector appends its own ``advector`` model on top). The ``nAlphaSubCycles``
machinery of ``alphaEqnSubCycle.H`` is shared for the same reason: interFoam and
interIsoFoam sub-cycle the alpha equation identically.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import pybFoam as pyf
import pybFoam.multiphase as multiphase
from pybFoam import fvc, surfaceScalarField, volScalarField

from neofoam.fields.mixed import boundary_steps, steps_without_dependencies
from neofoam.framework.initialization import field, lazy, model
from neofoam.io import OF, BaseConfig, IOStrategy, Label, Switch

from ...configs import TransportPropertiesConfig


class MixtureProtocol(Protocol):
    """Static-analysis view of ``immiscibleIncompressibleTwoPhaseMixture``.

    The single protocol for every consumer of the mixture model: the
    alpha-advection schemes use ``cAlpha``/``nHatf``, the PIMPLE momentum and
    continuity operations use ``surfaceTensionForce``.
    """

    def alpha1(self) -> volScalarField: ...
    def alpha2(self) -> volScalarField: ...
    def rho1(self) -> Any: ...
    def rho2(self) -> Any: ...
    def cAlpha(self) -> float: ...
    def nHatf(self) -> surfaceScalarField: ...
    def surfaceTensionForce(self) -> surfaceScalarField: ...
    def correct(self) -> None: ...


@IOStrategy(OF("system/fvSolution", subdict="solvers"))
class AlphaControlsConfig(BaseConfig):
    """The alpha-equation controls of a ``solvers`` "alpha.*" block, with interFoam's defaults.

    Read per alpha field (``AlphaControlsConfig.load(subdict=("solvers", alpha_name))``)
    rather than from a fixed sub-dict, because the block is named after the phase and
    usually matched by a regex key (``"alpha.water.*"``). Not declared on a model:
    the per-spec ``fvSolution`` slice already round-trips the block.
    """

    nAlphaCorr: Label = 1
    nAlphaSubCycles: Label = 1
    MULESCorr: Switch = False
    alphaApplyPrevCorr: Switch = False


@contextmanager
def alpha_sub_cycle(alpha1: volScalarField, n_alpha_sub_cycles: int) -> Iterator[Any]:
    """``subCycle<volScalarField>`` for the alpha equation; yields the sub-cycled ``Time``.

    Wrap the ``nAlphaSubCycles > 1`` loop of ``alphaEqnSubCycle.H`` in this —
    MULES and isoAdvector sub-cycle identically, only the pass inside differs.
    Call ``increment()`` on the yielded ``Foam::Time`` once per sub-step; on exit
    the real time state and ``alpha1``'s real old-time value are back, so read
    anything that refers to the *whole* step (the total ``deltaT``) before
    entering. ``Time`` is advanced rather than ``phi`` scaled by ``1/n`` so that
    time-dependent BCs (``waveAlpha``/``waveVelocity``) re-evaluate once per
    sub-step at the sub-step's own time.

    Example::

        with alpha_sub_cycle(alpha1, 3) as runtime:
            for _ in range(3):
                runtime.increment()
                ...  # one alpha pass over deltaT/3
    """
    runtime = alpha1.mesh().time()

    # First access rolls alpha1 into its old-time slot for this time step; take
    # the copy subCycleField keeps so the real old time can be restored after.
    alpha1_0 = volScalarField(pyf.Word("alpha1_0_"), 1.0 * alpha1.oldTime())

    runtime.subCycle(n_alpha_sub_cycles)
    # subCycleField::updateTimeIndex(): one ahead of the sub-cycle clock, so the
    # first sub-step keeps the real old-time value and every later one rolls.
    alpha1.setTimeIndex(runtime.timeIndex() + 1)
    alpha1.oldTime().setTimeIndex(runtime.timeIndex() + 1)
    try:
        yield runtime
    finally:
        runtime.endSubCycle()
        # subCycleField's destructor: real old time back, time index back on the
        # global clock so the next real step rolls alpha1 exactly once.
        alpha1.oldTime().assign(alpha1_0)
        alpha1.setTimeIndex(runtime.timeIndex())
        alpha1.oldTime().setTimeIndex(runtime.timeIndex())


def _first_phase() -> str:
    """The phase whose fraction is solved for; the default without a case."""
    if not Path("constant/transportProperties").is_file():
        return TransportPropertiesConfig().phases[0]
    return TransportPropertiesConfig.load().phases[0]


def shared_field_build_steps() -> list[Any]:
    """InitSteps for the fields every advection scheme owns.

    phi (face flux from U) → mixture → alpha1/alpha2 → rho → rhoPhi.
    """

    def create_phi(context: dict[str, Any]) -> surfaceScalarField:
        """Create face flux phi from U."""
        return pyf.createPhi(context["fields.U"])

    def create_mixture(context: dict[str, Any]) -> Any:
        """Create immiscibleIncompressibleTwoPhaseMixture and register alpha flux."""
        U = context["fields.U"]
        phi = context["fields.phi"]
        mesh = context["mesh"]
        mixture = multiphase.immiscibleIncompressibleTwoPhaseMixture(U, phi)
        # alpha.water face flux required for the alpha solve.
        mesh.setFluxRequired(mixture.alpha1().name())
        return mixture

    def create_alpha1(context: dict[str, Any]) -> volScalarField:
        return context["models.mixture"].alpha1()  # type: ignore[no-any-return]

    def create_alpha2(context: dict[str, Any]) -> volScalarField:
        return context["models.mixture"].alpha2()  # type: ignore[no-any-return]

    def create_rho(context: dict[str, Any]) -> volScalarField:
        mixture = context["models.mixture"]
        alpha1 = context["fields.alpha1"]
        alpha2 = context["fields.alpha2"]
        rho1 = mixture.rho1()
        rho2 = mixture.rho2()
        rho = volScalarField(pyf.Word("rho"), alpha1 * rho1 + alpha2 * rho2)
        # Store old-time so that fvm.ddt(rho, U) in momentum has a valid old value.
        rho.oldTime()
        return rho

    def create_rho_phi(context: dict[str, Any]) -> surfaceScalarField:
        rho = context["fields.rho"]
        phi = context["fields.phi"]
        return surfaceScalarField(pyf.Word("rhoPhi"), fvc.interpolate(rho) * phi)

    def create_alpha_phi_un(context: dict[str, Any]) -> surfaceScalarField:
        """Zero-init the MULES compressed flux (``createAlphaFluxes.H``).

        Registered under its final name up front so it stays lookup-able for the
        whole run; the alpha solve assigns into it in place.
        """
        phi = context["fields.phi"]
        return surfaceScalarField(pyf.Word("alphaPhiUn"), 0.0 * phi)

    def create_alpha_phi10(context: dict[str, Any]) -> surfaceScalarField:
        """Seed the MULES phase flux (``createAlphaFluxes.H``).

        Created once for the whole run because the Crank-Nicolson tail of
        ``alphaEqn.H`` needs ``alphaPhi10.oldTime()``, which a per-solve field
        would not have. Native's ``alphaPhi0.<phase>`` restart path is not ported.
        """
        phi = context["fields.phi"]
        alpha1 = context["fields.alpha1"]
        return surfaceScalarField(pyf.Word("alphaPhi10"), phi * fvc.interpolate(alpha1))

    def correct_mixture(context: dict[str, Any]) -> None:
        """Repeat for the evaluated conditions what the mixture's constructor did."""
        alpha2 = context["fields.alpha2"]
        alpha2.assign(-context["fields.alpha1"] + 1.0)
        context["models.mixture"].correct()

    alpha_name = f"alpha.{_first_phase()}"
    alpha_steps = boundary_steps(Path("0") / alpha_name)
    corrected = []
    if alpha_steps:
        corrected = ["corrected_mixture"]
        alpha_steps += [
            # The conditions look the field up by the name of its file
            field(alpha_name, create_alpha1, depends_on=["models.mixture"]),
            lazy(
                "corrected_mixture",
                correct_mixture,
                depends_on=["fields.alpha1", "fields.alpha2", *(s.name for s in alpha_steps)],
            ),
        ]

    return [
        *alpha_steps,
        field(
            "phi",
            create_phi,
            depends_on=["fields.U", *steps_without_dependencies(Path("0/U"))],
        ),
        model("mixture", create_mixture, depends_on=["fields.U", "fields.phi", "mesh"]),
        field("alpha1", create_alpha1, depends_on=["models.mixture"]),
        field("alpha2", create_alpha2, depends_on=["models.mixture"]),
        field(
            "rho",
            create_rho,
            depends_on=["models.mixture", "fields.alpha1", "fields.alpha2", *corrected],
        ),
        field("rhoPhi", create_rho_phi, depends_on=["fields.rho", "fields.phi"]),
        field("alphaPhiUn", create_alpha_phi_un, depends_on=["fields.phi"]),
        field(
            "alphaPhi10",
            create_alpha_phi10,
            depends_on=["fields.phi", "fields.alpha1", *corrected],
        ),
    ]
