# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MulesOps on NeoN fields, composed from the NeoN PDE solver and the NeoFOAM VoF bindings."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, Optional

import neon._neon as nn
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.io import DictFile, to_neon
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings

from .controls import MulesAlphaControls
from .equation import AlphaFields

# MULES limiter controls the NeoN kernels do not implement; 0 is their OpenFOAM default.
_UNSUPPORTED_LIMITER_CONTROLS = ("extremaCoeff", "boundaryExtremaCoeff", "smoothLimiter")


def check_neon_mules_case(alpha_name: str, controls: MulesAlphaControls) -> None:
    """Refuse a case that asks for something the NeoN MULES kernels do not implement.

    :class:`NeoNMulesOps` calls it; call it yourself to judge a case on its dictionaries
    alone, without a mesh. Reads ``system/fvSchemes`` from the working directory. Raises
    ``NotImplementedError`` for a nonzero ``extremaCoeff``, ``boundaryExtremaCoeff`` or
    ``smoothLimiter``, a ``localEuler`` ``ddt(alpha)``, and alpha schemes other than the
    kernels' (Gauss vanLeer and linear, the interface and vanLeer gradients Gauss linear).

    Example::

        check_neon_mules_case("alpha.water", read_mules_alpha_controls("alpha.water"))
    """
    for key in _UNSUPPORTED_LIMITER_CONTROLS:
        if getattr(controls, key) != 0.0:
            raise NotImplementedError(
                f"solvers/{alpha_name}/{key} is nonzero, but the NeoN MULES limiter does "
                "not implement it"
            )
    schemes = DictFile("system/fvSchemes")
    ddt_key = _first_found(schemes, ("ddtSchemes", "ddt(alpha)"), ("ddtSchemes", "default"))
    if ddt_key and schemes.get[str](ddt_key).split()[0] == "localEuler":
        raise NotImplementedError(
            "ddtSchemes/ddt(alpha) is localEuler, but the NeoN MULES kernels have no "
            "local time stepping; use Euler or CrankNicolson"
        )
    _require_scheme(schemes, ("divSchemes", "div(phi,alpha)"), "Gauss vanLeer")
    # Without compression the div(phirb,alpha) flux is never formed.
    if controls.cAlpha != 0:
        _require_scheme(schemes, ("divSchemes", "div(phirb,alpha)"), "Gauss linear")
    default_grad = ("gradSchemes", "default")
    # vanLeer's limiter reads grad(<alpha>), LimitedScheme's fvc::grad of the advected field.
    for name in ("nHat", f"grad({alpha_name})"):
        grad_key = _first_found(schemes, ("gradSchemes", name), default_grad) or default_grad
        _require_scheme(schemes, grad_key, "Gauss linear")


def _first_found(schemes: DictFile, *keys: tuple[str, str]) -> Optional[tuple[str, str]]:
    """The first of ``keys`` the file has: OpenFOAM's order of a named scheme and its default."""
    return next((key for key in keys if schemes.found(key)), None)


def _require_scheme(schemes: DictFile, key: tuple[str, str], supported: str) -> None:
    """Refuse an alpha scheme that differs from the one the NeoN kernels implement."""
    found = schemes.get[str](key) if schemes.found(key) else None
    if found != supported:
        raise NotImplementedError(
            f"{'/'.join(key)} is {found!r}, but the NeoN MULES kernels implement only {supported!r}"
        )


class NeoNMulesOps:
    """:class:`~neofoam.algorithms.mules.MulesOps` on NeoN fields.

    MULESCorr yes/no, Euler or CrankNicolson, sub-cycled or not, on the executor of
    ``neon_runtime``; use :class:`~neofoam.algorithms.mules.OpenFOAMMulesOps` for pybFoam
    fields. It does not implement LTS (``localEuler``) or MULES' ``extremaCoeff``,
    ``boundaryExtremaCoeff`` and ``smoothLimiter``: creating it on such a case raises
    (:func:`check_neon_mules_case`). The methods are ``MulesOps``' and documented there. It
    caches face fields and solvers across steps for one ``alpha``/``phi`` pair, so create
    one per run and drop it before ``nn.finalize()``.

    Old times as OpenFOAM's ``storeOldTimes`` keeps them: ``alpha.oldTime()`` and
    ``phi.oldTime()`` are the fields as the first ``sub_steps``/``crank_nicolson_flux``
    call of a time step sees them. NeoN fields do not store old times on a write, so
    write ``phi`` before the time step starts (advectorVoF) or after the alpha solve
    (interFoam), never in between.

    Example::

        ops = NeoNMulesOps(foam_time, neon_runtime, alpha1, phi, controls)
        alpha_eqn(ops, AlphaFields(alpha1, un, phi10), VolumetricFlux(phi, phi), controls)
    """

    def __init__(
        self,
        runtime: pyf.Time,
        neon_runtime: Any,
        alpha: Any,
        phi: Any,
        controls: MulesAlphaControls,
    ) -> None:
        check_neon_mules_case(alpha.name, controls)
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
        self._controls = controls
        self._delta_t = runtime.deltaTValue()
        # A new field costs a device allocation (and ~0.2 ms on host) on every pass.
        self._phic: Any = None
        self._nhatf: Any = None
        self._copies: dict[int, Any] = {}
        executor, mesh = neon_runtime.executor, neon_runtime.nf_mesh
        self._upwind, self._van_leer = (
            nn.SurfaceInterpolationScalar(executor, mesh, nn.TokenList([scheme]))
            for scheme in ("upwind", "vanLeer")
        )
        self._predictors: dict[int, Any] = {}
        self._upwind_fluxes: list[Any] = []
        self._phi_old: Any = None
        self._phi_cn: Any = None
        self._phi_old_time_index: Optional[int] = None

    def crank_nicolson_flux(self, phi: Any, oc_coeff: float) -> Any:
        if oc_coeff <= 0:
            return phi
        if self._phi_cn is None:
            self._phi_old = phi * 1.0
            self._phi_cn = phi * 1.0
            self._phi_cn.name = "phiCN"
        # GeometricField::storeOldTimes: phi.oldTime() is phi as first seen in this time step.
        time_index = self._runtime.timeIndex()
        if time_index != self._phi_old_time_index:
            self._phi_old.assign(phi)
            self._phi_old_time_index = time_index
        cn_coeff = 1.0 / (1.0 + oc_coeff)
        nfb.linear_combination(cn_coeff, phi, 1.0 - cn_coeff, self._phi_old, self._phi_cn)
        return self._phi_cn

    def compression_velocity(self, phi: Any) -> Any:
        if self._phic is None:
            self._phic = phi * 0.0
        nfb.interface_compression_velocity(phi, self._controls.cAlpha, out=self._phic)
        return self._phic

    def phase_flux(self, fields: AlphaFields, phi: Any, phic: Any) -> None:
        self._van_leer.interpolate_into(phi, fields.alpha1, fields.phi_un)
        fields.phi_un *= phi
        # Without compression the nHatf gradient would be computed for nothing.
        if self._controls.cAlpha == 0.0:
            return
        if self._nhatf is None:
            self._nhatf = phi * 0.0
        nfb.interface_nhatf(fields.alpha1, out=self._nhatf)
        nfb.add_interface_compression_flux(fields.alpha1, phic, self._nhatf, fields.phi_un)

    def implicit_upwind_predictor(self, phi_cn: Any) -> Any:
        predictor = self._predictor(phi_cn)
        # fvMatrix updates the boundary coefficients from phi; NeoN's PDE keeps those of the last
        # correction, stale on an inletOutlet face whose flux has reversed since.
        self._alpha.correct_boundary_conditions(self._phi)
        # The NeoN runtime's dt is the ddt's step; the sub-step's, then back.
        delta_t = self._neon_runtime.dt
        self._neon_runtime.dt = self._delta_t
        try:
            predictor.solve()
        finally:
            self._neon_runtime.dt = delta_t
        # fvMatrix::solve corrects the boundary values; NeoN's PDE solve does not.
        self._alpha.correct_boundary_conditions(self._phi)
        if not self._upwind_fluxes:
            self._upwind_fluxes = [phi_cn * 0.0, phi_cn * 0.0]
        # Two buffers in turn: the loop applies the previous pass's correction, which
        # it keeps in the other buffer, after this pass's upwind flux is formed.
        self._upwind_fluxes.reverse()
        flux = self._upwind_fluxes[0]
        # Equal to fvMatrix::flux() of the upwind matrix: its upwind weights are 0 or 1.
        self._upwind.interpolate_into(phi_cn, self._alpha, flux)
        flux *= phi_cn
        return flux

    def _kernel_controls(self) -> Any:
        """The kernels' controls of the current (sub-)cycle time step."""
        return nfb.MulesControls(self._delta_t, self._controls.nLimiterIter)

    def explicit_solve(self, phi_cn: Any, alpha_phi: Any) -> None:
        # MULES corrects the boundary values before it limits, and an inletOutlet patch reads
        # phi, not phiCN; the kernel leaves both corrections to its caller.
        self._alpha.correct_boundary_conditions(self._phi)
        nfb.mules_explicit_solve(
            self._alpha, self._alpha_old, phi_cn, alpha_phi, self._kernel_controls()
        )
        self._alpha.correct_boundary_conditions(self._phi)

    def correct(self, alpha_phi: Any, alpha_phi_corr: Any) -> None:
        nfb.mules_correct(self._alpha, alpha_phi, alpha_phi_corr, self._kernel_controls())
        self._alpha.correct_boundary_conditions(self._phi)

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
            _register_predictor_settings(
                self._neon_runtime,
                self._alpha.name,
                phi_cn.name,
                self._controls.model_extra or {},
            )
            predictor = nfb.PDESolverScalar(
                nn.imp.ddt(self._alpha) + nn.imp.div(phi_cn, self._alpha),
                self._alpha,
                self._neon_runtime,
            )
            self._predictors[id(phi_cn)] = predictor
        return predictor


def _register_predictor_settings(
    neon_runtime: Any, alpha_name: str, flux_name: str, linear_solver: dict[str, Any]
) -> None:
    """The predictor's schemes, which alphaEqn.H hard-codes, and its Ginkgo solver dict."""
    schemes = neon_runtime.fv_schemes_dict
    # NeoN's name for Euler; ddt(alpha) itself may be CrankNicolson, which phiCN carries.
    schemes.subDict("ddtSchemes").insert_string(f"ddt({alpha_name})", "BDF1")
    schemes.subDict("divSchemes").insert_token_list(
        f"div({flux_name},{alpha_name})", nn.TokenList(["Gauss", "upwind"])
    )
    solvers = neon_runtime.fv_solution_dict.subDict("solvers")
    solvers.insert_dict(alpha_name, to_neon(linear_solver, type(solvers)()))
    build_neon_solver_settings(solvers, (alpha_name,))
