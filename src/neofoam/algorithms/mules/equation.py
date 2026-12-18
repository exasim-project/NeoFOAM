# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's ``alphaEqn.H`` corrector loop and ``alphaEqnSubCycle.H`` driver, for any backend."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import closing
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Protocol

from .controls import MulesAlphaControls

__all__ = ["AlphaFields", "MulesOps", "VolumetricFlux", "alpha_eqn", "sub_cycled_alpha_eqn"]


@dataclass
class AlphaFields:
    """The phase fraction and the phase fluxes of ``createAlphaFluxes.H``, updated in place.

    ``alpha2 = 1 - alpha1`` is ``None`` for a backend whose kernels
    derive it themselves (NeoN). ``phi_un`` (``alphaPhiUn``) and ``phi10`` (``alphaPhi10``)
    are overwritten every corrector; ``corr0`` is the ``talphaPhi1Corr0`` slot, ``None`` when
    empty: :func:`alpha_eqn` rebinds it, and it must survive until the next time step's pass.

    >>> AlphaFields(alpha1, alpha_phi_un, alpha_phi10)  # doctest: +SKIP
    """

    alpha1: Any
    phi_un: Any
    phi10: Any
    alpha2: Any = None
    corr0: Any = None


class VolumetricFlux(NamedTuple):
    """The flux ``phi`` that compresses and the off-centred ``phi_cn`` that transports.

    ``phi_cn`` is ``phi`` itself under Euler and in every sub-cycle; the two must
    not be swapped (``alphaEqn.H``).

    >>> VolumetricFlux(phi, phi)  # doctest: +SKIP
    """

    phi: Any
    phi_cn: Any


class MulesOps(Protocol):
    """The backend operations of one ``alphaEqn.H`` pass.

    Implement it to run :func:`alpha_eqn` on another field backend.
    ``OpenFOAMMulesOps`` implements it on pybFoam fields, ``NeoNMulesOps`` on
    NeoN fields. The loop itself only uses ``assign`` and, on ``alpha2``, field
    arithmetic with scalars; the rest goes through here. Methods that take an ``out``
    or a field to advance update it in place.

    Example::

        ops: MulesOps = OpenFOAMMulesOps(alpha1, mixture)
        alpha_phi10 = alpha_eqn(ops, fields, flux, controls)
    """

    def crank_nicolson_flux(self, phi: Any, oc_coeff: float) -> Any:
        """``phiCN = cnCoeff*phi + (1 - cnCoeff)*phi.oldTime()``; ``phi`` at ``ocCoeff == 0``."""

    def compression_velocity(self, phi: Any) -> Any:
        """``phic = cAlpha*|phi/magSf|``, zero on non-coupled boundary faces."""

    def phase_flux(self, fields: AlphaFields, phi: Any, phic: Any) -> None:
        """``alphaPhiUn`` (scheme flux plus compression) assigned into ``fields.phi_un``."""

    def implicit_upwind_predictor(self, alpha1: Any, phi_cn: Any) -> Any:
        """Solve the Euler implicit-upwind alpha equation in place; return its face flux."""

    def explicit_solve(self, alpha1: Any, phi_cn: Any, alpha_phi: Any) -> None:
        """``MULES::explicitSolve``: limit ``alpha_phi`` and advance ``alpha1``."""

    def correct(self, alpha1: Any, alpha_phi: Any, alpha_phi_corr: Any) -> None:
        """``MULES::correct``: limit ``alpha_phi_corr`` and apply it to ``alpha1``."""

    def copy(self, field: Any) -> Any:
        """A copy of ``field``'s values, valid until the next ``copy`` of the same field."""

    def linear_combination(self, a: float, x: Any, b: float, y: Any, out: Any) -> None:
        """``out = a*x + b*y``; ``out`` may be ``x`` or ``y``."""

    def correct_interface(self) -> None:
        """Refresh the interface state after ``alpha1`` changed (``mixture.correct()``)."""

    def info(self, message: str) -> None:
        """Log ``message`` as the backend's solver output."""

    def sub_steps(self, n_sub_cycles: int) -> Generator[float, None, None]:
        """Set up each of the ``n_sub_cycles`` sub-steps; yield its fraction of the step."""


def alpha_eqn(
    ops: MulesOps, fields: AlphaFields, flux: VolumetricFlux, controls: MulesAlphaControls
) -> Any:
    """One pass of ``alphaEqn.H``: advance ``fields`` in place and return ``fields.phi10``.

    Use :func:`sub_cycled_alpha_eqn` to run a whole time step; call this directly only
    inside a (sub-)step the caller has set up. ``nAlphaSubCycles`` is not read here.

    Example::

        alpha_phi10 = alpha_eqn(ops, fields, VolumetricFlux(phi, phi), controls)
    """
    phic = ops.compression_velocity(flux.phi)
    if controls.MULESCorr:
        _implicit_predictor(ops, fields, flux.phi_cn, controls)

    for corrector in range(controls.nAlphaCorr):
        ops.phase_flux(fields, flux.phi, phic)
        if controls.MULESCorr:
            _limited_correction(ops, fields, first=corrector == 0)
        else:
            fields.phi10.assign(fields.phi_un)
            ops.explicit_solve(fields.alpha1, flux.phi_cn, fields.phi10)
        _update_alpha2(ops, fields)

    _cache_compression_correction(ops, fields, controls)
    return fields.phi10


def sub_cycled_alpha_eqn(
    ops: MulesOps,
    fields: AlphaFields,
    flux: VolumetricFlux,
    controls: MulesAlphaControls,
    after_pass: Optional[Callable[[float, Any], None]] = None,
) -> None:
    """``alphaEqnSubCycle.H``: ``nAlphaSubCycles`` alpha passes over one time step.

    ``after_pass(fraction, alpha_phi10)`` is called after every pass with the sub-step's
    fraction of ``deltaT``, for the ``rhoPhi`` sum. Sub-cycling only runs under Euler, so
    for more than one sub-cycle ``flux.phi_cn`` must be ``phi``.

    Example::

        def add_rho_phi(fraction: float, alpha_phi10: Any) -> None:
            rho_phi_sum.assign(rho_phi_sum + fraction * rho_phi_of(alpha_phi10))

        sub_cycled_alpha_eqn(ops, fields, flux, controls, add_rho_phi)
    """
    # Closed explicitly: a raising pass would otherwise leave the sub-cycle open
    # until its traceback is collected.
    with closing(ops.sub_steps(controls.nAlphaSubCycles)) as sub_steps:
        for fraction in sub_steps:
            alpha_phi10 = alpha_eqn(ops, fields, flux, controls)
            if after_pass is not None:
                after_pass(fraction, alpha_phi10)


def _update_alpha2(ops: MulesOps, fields: AlphaFields) -> None:
    """alpha2 = 1 - alpha1 (when kept), then refresh the interface."""
    if fields.alpha2 is not None:
        fields.alpha2.assign(-fields.alpha1 + 1.0)
    ops.correct_interface()


def _implicit_predictor(
    ops: MulesOps, fields: AlphaFields, phi_cn: Any, controls: MulesAlphaControls
) -> None:
    """The MULESCorr implicit-upwind predictor, plus the previous pass's correction."""
    # The pure upwind flux stays alive alongside alphaPhi10, which is about to grow
    # by the previous pass's correction; the cache at the end measures against it.
    upwind_flux = ops.implicit_upwind_predictor(fields.alpha1, phi_cn)
    fields.phi10.assign(upwind_flux)

    previous_corr = fields.corr0
    if controls.alphaApplyPrevCorr and previous_corr is not None:
        ops.info("Applying the previous iteration compression flux")
        ops.correct(fields.alpha1, fields.phi10, previous_corr)
        ops.linear_combination(1.0, fields.phi10, 1.0, previous_corr, fields.phi10)

    fields.corr0 = upwind_flux
    _update_alpha2(ops, fields)


def _limited_correction(ops: MulesOps, fields: AlphaFields, first: bool) -> None:
    """One MULESCorr corrector: limit and apply the correction to the upwind base."""
    alpha1, phi10 = fields.alpha1, fields.phi10
    # alpha1 before this corrector, so later correctors can under-relax (alpha10).
    alpha10 = ops.copy(alpha1)
    correction = ops.copy(fields.phi_un)
    ops.linear_combination(1.0, fields.phi_un, -1.0, phi10, correction)
    ops.correct(alpha1, fields.phi_un, correction)

    if first:
        ops.linear_combination(1.0, phi10, 1.0, correction, phi10)
        return
    ops.linear_combination(0.5, alpha1, 0.5, alpha10, alpha1)
    ops.linear_combination(1.0, phi10, 0.5, correction, phi10)


def _cache_compression_correction(
    ops: MulesOps, fields: AlphaFields, controls: MulesAlphaControls
) -> None:
    """Turn the cached upwind flux into this pass's correction, or empty the slot."""
    # Any other configuration empties the slot, so switching alphaApplyPrevCorr off
    # mid-run cannot leave a stale correction in use.
    if controls.MULESCorr and controls.alphaApplyPrevCorr:
        ops.linear_combination(1.0, fields.phi10, -1.0, fields.corr0, fields.corr0)
    else:
        fields.corr0 = None
