# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MulesOps on NeoN fields, composed from the NeoN PDE solver and the NeoFOAM VoF bindings."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, NamedTuple, Optional

import neon._neon as nn
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.io import DictFile
from neofoam.io.strategies.openfoam_strategy import foam_key
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings

from .controls import MulesAlphaControls
from .equation import PhaseFractions

# The schemes the NeoN kernels hard-code, keyed by their fvSchemes entry.
_KERNEL_SCHEMES = {
    ("divSchemes", "div(phi,alpha)"): "Gauss vanLeer",
    ("divSchemes", "div(phirb,alpha)"): "Gauss linear",
    ("gradSchemes", "default"): "Gauss linear",
}
# MULES limiter controls OpenFOAM reads from the alpha solver dict and the NeoN
# kernels do not implement; 0 is their OpenFOAM default.
_UNSUPPORTED_LIMITER_CONTROLS = ("extremaCoeff", "boundaryExtremaCoeff", "smoothLimiter")


class NeoNMulesControls(NamedTuple):
    """The alpha solver controls the NeoN MULES kernels take as arguments.

    ``c_alpha`` is ``cAlpha``, ``n_limiter_iter`` is ``nLimiterIter``.

    >>> NeoNMulesControls(1.0, 3).n_limiter_iter
    3
    """

    c_alpha: float
    n_limiter_iter: int


def read_neon_mules_controls(alpha_name: str, controls: MulesAlphaControls) -> NeoNMulesControls:
    """The alpha controls the NeoN kernels take; refuse a case they do not implement.

    Use it before building :class:`NeoNMulesOps`, with ``controls`` from
    :func:`~neofoam.algorithms.mules.read_mules_alpha_controls`; it reads
    ``system/fvSchemes`` from the working directory. It raises ``NotImplementedError`` for a
    nonzero ``extremaCoeff``/``boundaryExtremaCoeff``/``smoothLimiter``, a ``localEuler``
    ``ddt(alpha)``, and alpha schemes other than the kernels' (``div(phi,alpha)`` Gauss
    vanLeer, the ``nHat`` or default gradient Gauss linear, and ``div(phirb,alpha)``
    Gauss linear unless ``cAlpha`` is 0). The ``ddt(alpha)`` off-centring is read by
    ``read_alpha_ddt_off_centring`` on every alpha solve.

    Example::

        controls = read_neon_mules_controls("alpha.water", read_mules_alpha_controls("alpha.water"))
    """
    for key in _UNSUPPORTED_LIMITER_CONTROLS:
        if getattr(controls, key) != 0.0:
            raise NotImplementedError(
                f"solvers/{alpha_name}/{key} is nonzero, but the NeoN MULES limiter does "
                "not implement it"
            )
    schemes = DictFile("system/fvSchemes")
    _check_ddt_scheme(schemes)
    _check_kernel_schemes(schemes, controls.cAlpha)
    return NeoNMulesControls(controls.cAlpha, controls.nLimiterIter)


def _selected_scheme_key(schemes: DictFile, key: tuple[str, str]) -> tuple[str, str]:
    """The entry OpenFOAM reads for ``key``: ``nHat`` overrides the default gradient."""
    if key == ("gradSchemes", "default") and schemes.found(("gradSchemes", "nHat")):
        return ("gradSchemes", "nHat")
    return key


def _check_ddt_scheme(schemes: DictFile) -> None:
    """Refuse local time stepping, which the NeoN MULES kernels do not implement."""
    key = ("ddtSchemes", "ddt(alpha)")
    if not schemes.found(key):
        key = ("ddtSchemes", "default")
    if schemes.found(key) and schemes.get[str](key).split()[0] == "localEuler":
        raise NotImplementedError(
            "ddtSchemes/ddt(alpha) is localEuler, but the NeoN MULES kernels have no "
            "local time stepping; use Euler or CrankNicolson"
        )


def _check_kernel_schemes(schemes: DictFile, c_alpha: float) -> None:
    """Refuse alpha schemes that differ from the ones the NeoN kernels implement."""
    for key, supported in _KERNEL_SCHEMES.items():
        # Without compression the div(phirb,alpha) flux is never formed.
        if key == ("divSchemes", "div(phirb,alpha)") and c_alpha == 0:
            continue
        key = _selected_scheme_key(schemes, key)
        found = schemes.get[str](key) if schemes.found(key) else None
        if found != supported:
            raise NotImplementedError(
                f"{'/'.join(key)} is {found!r}, but the NeoN MULES kernels implement "
                f"only {supported!r}"
            )


class NeoNMulesOps:
    """:class:`~neofoam.algorithms.mules.MulesOps` on NeoN fields.

    MULESCorr yes/no, Euler or CrankNicolson, sub-cycled or not, on the executor of
    ``neon_runtime``; use :class:`~neofoam.algorithms.mules.OpenFOAMMulesOps` for pybFoam
    fields. It does not implement LTS (``localEuler``) or MULES' ``extremaCoeff``,
    ``boundaryExtremaCoeff`` and ``smoothLimiter``: :func:`read_neon_mules_controls`
    rejects them. The methods are ``MulesOps``' and documented there. It caches face
    fields and solvers across steps for one ``alpha``/``phi`` pair, so create one per run
    and drop it before ``nn.finalize()``.

    Old times as OpenFOAM's ``storeOldTimes`` keeps them: ``alpha.oldTime()`` and
    ``phi.oldTime()`` are the fields as the first ``sub_steps``/``crank_nicolson_flux``
    call of a time step sees them. NeoN fields do not store old times on a write, so
    write ``phi`` before the time step starts (advectorVoF) or after the alpha solve
    (interFoam), never in between.

    Example::

        ops = NeoNMulesOps(foam_time, neon_runtime, alpha1, phi, NeoNMulesControls(1.0, 3))
        alpha_eqn(ops, PhaseFractions(alpha1), VolumetricFlux(phi, phi), controls, fluxes)
    """

    def __init__(
        self,
        runtime: pyf.Time,
        neon_runtime: Any,
        alpha: Any,
        phi: Any,
        controls: NeoNMulesControls,
    ) -> None:
        self._runtime = runtime
        self._neon_runtime = neon_runtime
        self._alpha = alpha
        self._phi = phi
        # alpha1.oldTime(): NeoN's old-time slot, which imp.ddt reads and every corrector
        # advances from.
        self._alpha_old: Any = nn.old_time(alpha)
        self._alpha_old.assign(alpha)
        self._alpha_old_time_index: Optional[int] = None
        # subCycleField's copy of the real old time, restored after a sub-cycle.
        self._alpha_real_old: Any = None
        self._c_alpha, self._n_limiter_iter = controls
        self._delta_t = runtime.deltaTValue()
        # A new field costs a device allocation (and ~0.2 ms on host) on every pass.
        self._phic: Any = None
        self._nhatf: Any = None
        self._copies: dict[int, Any] = {}
        self._predictors: dict[int, Any] = {}
        self._upwind_fluxes: list[Any] = []
        self._phi_old: Any = None
        self._phi_cn: Any = None
        self._phi_old_time_index: Optional[int] = None

    def crank_nicolson_flux(self, oc_coeff: float) -> Any:
        """``phiCN = cnCoeff*phi + (1 - cnCoeff)*phi.oldTime()``; ``phi`` at ``ocCoeff == 0``."""
        if oc_coeff <= 0:
            return self._phi
        if self._phi_cn is None:
            self._phi_old = self._phi * 1.0
            self._phi_cn = self._phi * 1.0
            self._phi_cn.name = "phiCN"
        # GeometricField::storeOldTimes: phi.oldTime() is phi as first seen in this time step.
        time_index = self._runtime.timeIndex()
        if time_index != self._phi_old_time_index:
            self._phi_old.assign(self._phi)
            self._phi_old_time_index = time_index
        cn_coeff = 1.0 / (1.0 + oc_coeff)
        nfb.linear_combination(cn_coeff, self._phi, 1.0 - cn_coeff, self._phi_old, self._phi_cn)
        return self._phi_cn

    def compression_velocity(self, phi: Any) -> Any:
        if self._phic is None:
            self._phic = phi * 0.0
        nfb.interface_compression_velocity(phi, self._c_alpha, out=self._phic)
        return self._phic

    def phase_flux(self, phases: PhaseFractions, phi: Any, phic: Any, out: Any) -> Any:
        alpha1 = phases.alpha1
        nfb.vanleer_flux(self._neon_runtime, alpha1, phi, out=out)
        # Without compression the nHatf gradient would be computed for nothing.
        if self._c_alpha != 0.0:
            if self._nhatf is None:
                self._nhatf = phi * 0.0
            nfb.interface_nhatf(self._neon_runtime, alpha1, out=self._nhatf)
            # phir = phic*nHatf and the sum, folded into one kernel: no field per corrector.
            nfb.add_interface_compression_flux(self._neon_runtime, alpha1, phic, self._nhatf, out)
        return out

    def implicit_upwind_predictor(self, alpha1: Any, phi_cn: Any) -> Any:
        predictor = self._predictor(phi_cn)
        # The NeoN runtime's dt is the ddt's step; the sub-step's, then back.
        delta_t = self._neon_runtime.dt
        self._neon_runtime.dt = self._delta_t
        try:
            predictor.solve()
        finally:
            self._neon_runtime.dt = delta_t
        # fvMatrix::solve corrects the boundary values; NeoN's PDE solve does not.
        nfb.correct_boundary_conditions_with_flux(alpha1, self._phi)
        if not self._upwind_fluxes:
            self._upwind_fluxes = [phi_cn * 0.0, phi_cn * 0.0]
        # Two buffers in turn: the loop applies the previous pass's correction, which
        # it keeps in the other buffer, after this pass's upwind flux is formed.
        self._upwind_fluxes.reverse()
        flux = self._upwind_fluxes[0]
        # Equal to fvMatrix::flux() of the upwind matrix: its upwind weights are 0 or 1.
        nfb.upwind_flux(alpha1, phi_cn, out=flux)
        return flux

    def _controls(self) -> Any:
        """The kernels' controls of the current (sub-)cycle time step."""
        return nfb.MulesControls(self._delta_t, self._n_limiter_iter)

    def explicit_solve(self, alpha1: Any, phi_cn: Any, alpha_phi: Any) -> None:
        nfb.mules_explicit_solve(alpha1, self._alpha_old, phi_cn, alpha_phi, self._controls())
        # The kernel corrects the boundary values with the flux it advects with, phiCN;
        # alpha1.correctBoundaryConditions() reads phi (an inletOutlet patch's "phi").
        if phi_cn is not self._phi:
            nfb.correct_boundary_conditions_with_flux(alpha1, self._phi)

    def correct(self, alpha1: Any, alpha_phi: Any, alpha_phi_corr: Any) -> None:
        nfb.mules_correct(alpha1, alpha_phi, alpha_phi_corr, self._controls())
        nfb.correct_boundary_conditions_with_flux(alpha1, self._phi)

    def copy(self, field: Any) -> Any:
        # One buffer per source field: the loop copies only its persistent fields.
        buffer = self._copies.get(id(field))
        if buffer is None:
            buffer = self._copies[id(field)] = field * 1.0
            return buffer
        buffer.assign(field)
        return buffer

    def linear_combination(self, a: float, x: Any, b: float, y: Any, out: Any) -> None:
        nfb.linear_combination(a, x, b, y, out)

    def correct_interface(self) -> None:
        # nHatf is computed from the current alpha on every call: no cached state.
        return None

    def info(self, message: str) -> None:
        pyf.Info(message)

    def sub_steps(self, n_sub_cycles: int) -> Generator[float, None, None]:
        self._delta_t = self._runtime.deltaTValue() / n_sub_cycles
        self._store_old_alpha()
        if n_sub_cycles == 1:
            yield 1.0
            return
        # subCycleField: sub-step one advances from the real old time, every later one
        # from the sub-step before; the real old time is back afterwards.
        if self._alpha_real_old is None:
            self._alpha_real_old = self._alpha * 1.0
        self._alpha_real_old.assign(self._alpha_old)
        try:
            for sub_step in range(n_sub_cycles):
                if sub_step > 0:
                    self._alpha_old.assign(self._alpha)
                yield 1.0 / n_sub_cycles
        finally:
            self._alpha_old.assign(self._alpha_real_old)

    def _store_old_alpha(self) -> None:
        """``alpha.oldTime()`` is alpha as the step's first pass sees it; later passes reuse it."""
        time_index = self._runtime.timeIndex()
        if time_index != self._alpha_old_time_index:
            self._alpha_old.assign(self._alpha)
            self._alpha_old_time_index = time_index

    def _predictor(self, phi_cn: Any) -> Any:
        """``fvm::ddt(alpha1) + fvm::div(phi_cn, alpha1)``, Euler and upwind, once per flux."""
        predictor = self._predictors.get(id(phi_cn))
        if predictor is None:
            # TODO: check whether NeoN still needs this; drop it once it does not.
            # Workaround: the bindings share one out-of-line host loop of NeoN::fill
            # whose nvcc lambda wrapper only create_uniform_volume_field's fill sets
            # up; until that has run once, the linear-system reset inside solve()
            # calls through a null pointer (SIGSEGV). The solvers happen to create
            # nu that way first.
            nfb.create_uniform_volume_field(self._neon_runtime, "fillWarmUp", 0.0)
            _register_predictor_settings(self._neon_runtime, self._alpha.name, phi_cn.name)
            predictor = nfb.PDESolverScalar(
                nn.imp.ddt(self._alpha) + nn.imp.div(phi_cn, self._alpha),
                self._alpha,
                self._neon_runtime,
            )
            self._predictors[id(phi_cn)] = predictor
        return predictor


def _register_predictor_settings(neon_runtime: Any, alpha_name: str, flux_name: str) -> None:
    """The predictor's schemes, which alphaEqn.H hard-codes, and its Ginkgo solver dict."""
    schemes = neon_runtime.fv_schemes_dict
    # NeoN's name for Euler; ddt(alpha) itself may be CrankNicolson, which phiCN carries.
    schemes.subDict("ddtSchemes").insert_string(f"ddt({alpha_name})", "BDF1")
    schemes.subDict("divSchemes").insert_token_list(
        f"div({flux_name},{alpha_name})", nn.TokenList(["Gauss", "upwind"])
    )
    solvers = neon_runtime.fv_solution_dict.subDict("solvers")
    # Ginkgo aborts on keys it does not know: strip the MULES ones from the runtime's copy of
    # the block the predictor solves with.
    settings = solvers.subDict(_selected_key(solvers, alpha_name))
    for mules_key in MulesAlphaControls.model_fields:
        if settings.contains(mules_key):
            settings.remove(mules_key)
    build_neon_solver_settings(solvers, (alpha_name,))


def _selected_key(solvers: Any, name: str) -> str:
    """The key of ``solvers`` OpenFOAM selects ``name`` by: its own, else the last regex."""
    keys = list(solvers.keys())
    # pybFoam matches as OpenFOAM does; each key holds its position, which gives it back.
    index = pyf.dictionary()
    for position, key in enumerate(keys):
        index.set(foam_key(key), position)
    return str(keys[index.get[int](name)])
