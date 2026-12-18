# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MULES on pybFoam fields: :class:`OpenFOAMMulesOps` and the alpha sub-cycle."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any, Protocol

import pybFoam as pyf
import pybFoam.fvm as fvm
from pybFoam import Info, fvc, surfaceScalarField, volScalarField
from pybFoam import mules as mules_lib

from .equation import AlphaFields

__all__ = ["InterfaceProtocol", "OpenFOAMMulesOps", "alpha_sub_cycle"]

_ALPHA_SCHEME = "div(phi,alpha)"
_ALPHAR_SCHEME = "div(phirb,alpha)"


class InterfaceProtocol(Protocol):
    """The slice of the mixture the MULES alpha equation reads.

    ``immiscibleIncompressibleTwoPhaseMixture`` satisfies it; advection-only VoF
    (:mod:`neofoam.algorithms.vof`) passes a stand-in with no mixture behind it.

    Example::

        ops = OpenFOAMMulesOps(alpha1, interface)
    """

    def cAlpha(self) -> float: ...
    def nHatf(self) -> surfaceScalarField: ...
    def correct(self) -> None: ...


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

    # First access rolls alpha1 into its old-time slot for this time step. Keep
    # that slot, as subCycleField's gf0_ does: calling oldTime() again once the
    # time index is ahead would roll it again, onto the current alpha1.
    alpha1_old = alpha1.oldTime()
    # The copy subCycleField keeps so the real old time can be restored after.
    alpha1_0 = volScalarField(pyf.Word("alpha1_0_"), 1.0 * alpha1_old)

    runtime.subCycle(n_alpha_sub_cycles)
    # subCycleField::updateTimeIndex(): one ahead of the sub-cycle clock, so the
    # first sub-step keeps the real old-time value and every later one rolls.
    alpha1.setTimeIndex(runtime.timeIndex() + 1)
    alpha1_old.setTimeIndex(runtime.timeIndex() + 1)
    try:
        yield runtime
    finally:
        runtime.endSubCycle()
        # subCycleField's destructor: real old time back, time index back on the
        # global clock so the next real step rolls alpha1 exactly once.
        alpha1_old.assign(alpha1_0)
        alpha1.setTimeIndex(runtime.timeIndex())
        alpha1_old.setTimeIndex(runtime.timeIndex())


class OpenFOAMMulesOps:
    """:class:`~neofoam.algorithms.mules.MulesOps` on pybFoam fields.

    Every branch of the ``alphaEqn.H`` corrector loop. Holds the phase fraction
    it sub-cycles and the interface (mixture or a stand-in) that gives
    ``cAlpha``/``nHatf``. Sub-steps run on the case's ``Foam::Time``
    (:func:`alpha_sub_cycle`); one sub-cycle uses the time step
    as it is, with OpenFOAM's own old-time handling. The methods are
    :class:`~neofoam.algorithms.mules.MulesOps`' and documented there; use
    ``NeoNMulesOps`` (:mod:`neofoam.algorithms.mules.neon`) for NeoN fields.

    Example::

        ops = OpenFOAMMulesOps(alpha1, mixture)
        alpha_eqn(ops, AlphaFields(alpha1, un, phi10, alpha2), VolumetricFlux(phi, phi), controls)
    """

    def __init__(self, alpha1: volScalarField, interface: InterfaceProtocol) -> None:
        self._alpha1 = alpha1
        self._interface = interface

    def crank_nicolson_flux(self, phi: surfaceScalarField, oc_coeff: float) -> surfaceScalarField:
        # Euler must not read phi's old-time slot: that would roll it where native does not.
        if oc_coeff <= 0:
            return phi
        cn_coeff = 1.0 / (1.0 + oc_coeff)
        return surfaceScalarField(
            pyf.Word("phiCN"), cn_coeff * phi + (1.0 - cn_coeff) * phi.oldTime()
        )

    def compression_velocity(self, phi: surfaceScalarField) -> surfaceScalarField:
        mesh = phi.mesh()
        phic = surfaceScalarField(
            pyf.Word("phic"), self._interface.cAlpha() * pyf.mag(phi / mesh.magSf())
        )
        # Index access (fvPatch by reference) — the fvBoundaryMesh iterator returns
        # fvPatch by value, which is invalid for the abstract fvPatch base.
        boundary = mesh.boundary()
        for i in range(len(boundary)):
            patch = boundary[i]
            if not patch.coupled():
                name = str(patch.name())
                phic[name] = pyf.scalarField([0.0] * len(phic[name]))
        return phic

    def phase_flux(
        self, fields: AlphaFields, phi: surfaceScalarField, phic: surfaceScalarField
    ) -> None:
        # fvc.flux takes a surface field, not an expression, so every negation is materialised.
        neg_phir = surfaceScalarField(pyf.Word("negPhir"), -(phic * self._interface.nHatf()))
        neg_phir_flux = surfaceScalarField(
            pyf.Word("negPhirFlux"), -fvc.flux(neg_phir, fields.alpha2, key=_ALPHAR_SCHEME)
        )
        # Assigned in place: a new field of the same name would deregister alphaPhiUn.
        fields.phi_un.assign(
            fvc.flux(phi, fields.alpha1, key=_ALPHA_SCHEME)
            + fvc.flux(neg_phir_flux, fields.alpha1, key=_ALPHAR_SCHEME)
        )

    def implicit_upwind_predictor(
        self, alpha1: volScalarField, phi_cn: surfaceScalarField
    ) -> surfaceScalarField:
        # alphaEqn.H hard-codes both schemes: the predictor stays Euler even under a
        # CrankNicolson ddt(alpha), whose off-centring phiCN carries.
        alpha1_eqn = pyf.fvScalarMatrix(
            fvm.ddt(alpha1, scheme="Euler") + fvm.div(phi_cn, alpha1, scheme="Gauss upwind")
        )
        alpha1_eqn.solve()
        return surfaceScalarField(pyf.Word("alphaPhi1UD"), alpha1_eqn.flux())

    def explicit_solve(
        self, alpha1: volScalarField, phi_cn: surfaceScalarField, alpha_phi: surfaceScalarField
    ) -> None:
        mules_lib.explicit_solve(alpha1, phi_cn, alpha_phi)

    def correct(
        self,
        alpha1: volScalarField,
        alpha_phi: surfaceScalarField,
        alpha_phi_corr: surfaceScalarField,
    ) -> None:
        mules_lib.correct(alpha1, alpha_phi, alpha_phi_corr)

    def copy(self, field: Any) -> Any:
        return type(field)(pyf.Word(f"{field.name()}Copy"), 1.0 * field)

    def linear_combination(self, a: float, x: Any, b: float, y: Any, out: Any) -> None:
        # The loop's coefficients are 1, -1 and 0.5, so a*x + b*y rounds exactly as
        # alphaEqn.H's x + y, x - y and 0.5*x + 0.5*y do.
        out.assign(a * x + b * y)

    def correct_interface(self) -> None:
        self._interface.correct()

    def info(self, message: str) -> None:
        Info(message)

    def sub_steps(self, n_sub_cycles: int) -> Generator[float, None, None]:
        if n_sub_cycles == 1:
            yield 1.0
            return
        total_delta_t = self._alpha1.mesh().time().deltaTValue()
        with alpha_sub_cycle(self._alpha1, n_sub_cycles) as runtime:
            for _ in range(n_sub_cycles):
                runtime.increment()
                yield runtime.deltaTValue() / total_delta_t
