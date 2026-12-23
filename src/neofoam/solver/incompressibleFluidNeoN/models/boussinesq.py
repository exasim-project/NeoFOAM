# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency_resolver
# matches ``Annotated[..., "models"]`` live.

"""Boussinesq buoyancy for incompressibleFluidNeoN, as OpenFOAM's buoyantBoussinesqPimpleFoam."""

import ctypes
import os
from dataclasses import replace
from pathlib import Path
from typing import Callable, Protocol, cast

import neon._neon as nn  # NeoN Python bindings
import numpy as np
import pybFoam as pyf

import neofoam.neofoam_bindings as nfb
from neofoam.algorithms import PressureReference
from neofoam.foam import fvSchemes, fvSolution
from neofoam.framework.annotations import Model
from neofoam.framework.context import FieldUpdates
from neofoam.framework.initialization import ConfigContext, InitStep, field, lazy, model
from neofoam.framework.model import ModelRuntime
from neofoam.framework.operations import Operations
from neofoam.solver.incompressibleFluid.models.boussinesq import (
    BoussinesqConfig,
    GravityConfig,
    after_flow_operations,
    detect_model,
)
from neofoam.turbulence.native import NeoNHandle

from .incompressibleFluidNeoNModel import ModelSpec, incompressibleFluidNeoNModel

__all__ = ["ThermalDiffusivity", "boussinesq", "energy_after_flow"]

# The nutWallFunction coefficients the Jayatilleke wall function reads (wallFunctionCoefficients
# defaults; a case that overrides Cmu/kappa/E on its nut patches is not supported).
_CMU = 0.09
_KAPPA = 0.41
_E = 9.8
# The PIMPLE spec's name; not imported, since the algorithm imports this module's slices.
_PIMPLE = "Pimple"

boussinesq = (
    ModelSpec("boussinesq")
    .register_with(incompressibleFluidNeoNModel)
    .labeled("Buoyancy (Boussinesq)")
)
boussinesq.config(BoussinesqConfig)
boussinesq.config(GravityConfig)
BoussinesqFvSchemes = boussinesq.config(fvSchemes)
BoussinesqFvSolution = boussinesq.config(fvSolution)

boussinesq.detect(detect_model)


class _PimpleState(Protocol):
    """The part of the PIMPLE loop state the energy equation reads."""

    # Not PimpleState itself: pimpleAlgorithm imports this module's config slices.
    control: nfb.PimpleControl
    #: The (initial, final) residuals per field the outer loop converges on.
    residuals: dict[str, tuple[float, float]]


class _HostCopyable(Protocol):
    """A NeoN vector that copies itself to the host."""

    def copy_to_host(self) -> object: ...


@boussinesq.load
def load(case_dir: Path, _instance_id: str, mesh_region: str = "region0") -> BoussinesqConfig:
    """``beta``, ``TRef``, ``Pr``, ``Prt`` of ``constant/transportProperties``.

    Use the model for a natural-convection case: it is *detected* from ``beta`` and
    ``TRef`` there, with ``constant/g``, ``0/T``, ``0/p_rgh`` and ``0/alphat``; the files
    of the native solver, read the same way as by the pybFoam twin
    (:mod:`neofoam.solver.incompressibleFluid.models.boussinesq`, whose configs and
    detection it shares). Not supported: SIMPLE, fvOptions, MRF and a moving mesh
    together with buoyancy. Example (``constant/transportProperties``)::

        nu 1e-05; beta 3e-03; TRef 300; Pr 0.7; Prt 0.85;
    """
    return BoussinesqConfig.load(case_dir=case_dir, mesh_region=mesh_region)


@boussinesq.resolve
def resolve(_config: BoussinesqConfig, ctx: ConfigContext) -> None:
    """Switch the PIMPLE algorithm to its ``*_boussinesq`` momentum and ``p_rgh`` arms."""
    if not ctx.contains(_PIMPLE):
        raise ValueError(
            "incompressibleFluidNeoN: Boussinesq buoyancy needs the transient PIMPLE algorithm"
        )
    pimple = ctx.get(_PIMPLE)
    pimple.config = replace(pimple.config, use_boussinesq=True)


class ThermalDiffusivity:
    """``alphaEff = nu/Pr + alphat`` on the faces, with ``alphat = nut/Prt``.

    As the TEqn.H of buoyantBoussinesqPimpleFoam, called once per energy solve: ``alphat``
    takes the turbulence model's current ``nut``, then its
    ``alphatJayatillekeWallFunction`` faces take the thermal wall law (from the near-wall
    ``k``, so zero for a laminar model). The model builds it as
    ``ctx.models["thermal_diffusivity"]``. Not thread safe. Example::

        T_equation = nn.imp.laplacian(thermal_diffusivity(), T)
    """

    def __init__(
        self,
        runtime: nfb.RunTime,
        config: BoussinesqConfig,
        turbulence: NeoNHandle,
        alphat: nn.ScalarVolumeField,
    ) -> None:
        self._config = config
        self._turbulence = turbulence
        self._alphat = alphat
        self._nu = float(nfb.read_transport_viscosity(runtime))
        self._interpolation = _linear_interpolation(runtime)
        self._walls = _jayatilleke_walls(runtime)
        boundary = runtime.nf_mesh.boundary_mesh()
        self._owners = _host(boundary.face_owners())
        self._wall_distance = _host(
            nfb.build_near_wall_dist(runtime, pyf.nearWallDist(runtime.mesh)).boundary_data_value()
        )

    def __call__(self) -> nn.ScalarSurfaceField:
        """Update ``alphat`` and return the face field ``alphaEff``."""
        self._alphat[:] = self._turbulence.nut() / self._config.Prt
        if self._walls and self._turbulence.has_field("k"):
            self._set_wall_alphat(_host(self._turbulence.field("k").internal_vector()))
        alpha_eff = self._interpolation.interpolate(self._alphat + self._nu / self._config.Pr)
        alpha_eff.name = "alphaEff"
        return alpha_eff

    def _set_wall_alphat(self, k: np.ndarray) -> None:
        """alphatJayatillekeWallFunction::updateCoeffs on every such patch."""
        for patch_id, faces, prt in self._walls:
            y_plus = (
                _CMU**0.25 * self._wall_distance[faces] * np.sqrt(k[self._owners[faces]]) / self._nu
            )
            # the patch is calculated, so the imposed values stay until the next update
            self._alphat.boundary_field[patch_id] = _jayatilleke_alphat(
                y_plus, self._nu, self._config.Pr, prt
            )


def _jayatilleke_alphat(y_plus: np.ndarray, nu: float, pr: float, prt: float) -> np.ndarray:
    """The wall alphat of the Jayatilleke thermal law, zero below the thermal y+."""
    ratio = pr / prt
    p = 9.24 * (ratio**0.75 - 1.0) * (1.0 + 0.28 * np.exp(-0.007 * ratio))
    y_plus_therm = _thermal_y_plus(ratio, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = nu * (y_plus / (prt * (np.log(_E * y_plus) / _KAPPA + p)) - 1.0 / pr)
    return np.where(y_plus > y_plus_therm, np.maximum(0.0, kt), 0.0)


def _thermal_y_plus(ratio: float, p: float) -> float:
    """alphatJayatillekeWallFunction::yPlusTherm: the Newton iteration of OpenFOAM."""
    y_plus = 11.0
    for _ in range(10):
        f = y_plus - (np.log(_E * y_plus) / _KAPPA + p) / ratio
        df = 1.0 - 1.0 / (y_plus * _KAPPA * ratio)
        y_plus_new = y_plus - f / df
        if abs(y_plus_new - y_plus) < 0.01:
            return float(y_plus_new)
        y_plus = y_plus_new
    return float(y_plus)


def _patches_of_type(
    runtime: nfb.RunTime, field_name: str, patch_type: str
) -> list[tuple[int, nn.Dictionary]]:
    """Id and OpenFOAM-resolved start-time entry of each ``patch_type`` patch of ``field_name``."""
    return [
        (patch_id, entry)
        for patch_id, entry in enumerate(nfb.read_patch_dicts(runtime, field_name))
        if entry.get_string("type") == patch_type
    ]


def _jayatilleke_walls(runtime: nfb.RunTime) -> list[tuple[int, slice, float]]:
    """The id, boundary faces and ``Prt`` of every ``alphatJayatillekeWallFunction`` patch."""
    offset = runtime.nf_mesh.boundary_mesh().offset()
    return [
        (
            patch_id,
            slice(offset[patch_id], offset[patch_id + 1]),
            entry.get_double("Prt") if entry.contains("Prt") else 0.85,
        )
        for patch_id, entry in _patches_of_type(runtime, "alphat", "alphatJayatillekeWallFunction")
    ]


def _prgh_pressure_patches(runtime: nfb.RunTime) -> list[tuple[int, float]]:
    """The patch id and ``p`` of every ``prghPressure`` patch of ``p_rgh``."""
    return [
        (patch_id, _uniform(entry.get_token_list("p")))
        for patch_id, entry in _patches_of_type(runtime, "p_rgh", "prghPressure")
    ]


def _uniform(tokens: nn.TokenList) -> float:
    """The value of a ``uniform <scalar>`` entry."""
    if tokens.size() != 2 or tokens.get_string(0) != "uniform":
        raise ValueError("prghPressure: only a uniform scalar p is supported")
    return float(tokens.get_double(1))


def _impose_prgh_pressure(
    p_rgh: nn.ScalarVolumeField,
    rhok: nn.ScalarVolumeField,
    gh: nn.ScalarVolumeField,
    patches: list[tuple[int, float]],
) -> None:
    """Set each prghPressure patch of ``p_rgh`` to ``p - rhok*gh`` with the current ``rhok``."""
    for patch, p in patches:
        p_rgh.boundary_field[patch] = p - rhok.boundary_field[patch] * gh.boundary_field[patch]


# no Model.field declarations: on an optional model they would be synthesised as pybFoam reads
@boussinesq.build
def build(config: BoussinesqConfig) -> list[InitStep]:
    """The Boussinesq fields and the thermal diffusivity the energy equation solves with.

    In createFields.H order: ``T`` and ``p_rgh`` (solved), ``alphat`` (``nut/Prt``,
    ``alphatJayatillekeWallFunction`` walls evaluated here), ``rhok = 1 - beta (T - TRef)``,
    the geopotential ``gh``/``ghf``, then ``p = p_rgh + rhok gh``, shifted to ``pRefValue``
    in the reference cell when ``p_rgh`` needs a reference (``p_rgh`` itself is not
    shifted at start, as in the native solver). The patch types come from the field
    files of the start time of the run's mesh region (``<time>/<region>/`` for a named one).
    """

    def read(name: str) -> Callable[[dict[str, object]], nn.ScalarVolumeField]:
        def create(ctx: dict[str, object]) -> nn.ScalarVolumeField:
            _load_generic_patch_fields()
            return cast(
                nn.ScalarVolumeField, nfb.read_scalar_volume_field(ctx["_neon_runtime"], name)
            )

        return create

    def create_rhok(ctx: dict[str, object]) -> nn.ScalarVolumeField:
        rhok = cast(
            nn.ScalarVolumeField,
            nfb.create_uniform_volume_field(ctx["_neon_runtime"], "rhok", 1.0),
        )
        _update_rhok_field(rhok, cast(nn.ScalarVolumeField, ctx["fields.T"]), config)
        return rhok

    def create_prgh_patches(ctx: dict[str, object]) -> list[tuple[int, float]]:
        # OpenFOAM evaluates a prghPressure patch first in the pressure equation, so until
        # then it holds the value of the file; NeoN needs it imposed to treat it as fixed.
        p_rgh = cast(nn.ScalarVolumeField, ctx["fields.p_rgh"])
        patches = _prgh_pressure_patches(cast(nfb.RunTime, ctx["_neon_runtime"]))
        for patch, _ in patches:
            p_rgh.boundary_field[patch] = p_rgh.boundary_field[patch]
        return patches

    def create_diffusivity(ctx: dict[str, object]) -> ThermalDiffusivity:
        return ThermalDiffusivity(
            cast(nfb.RunTime, ctx["_neon_runtime"]),
            config,
            cast(NeoNHandle, ctx["models.turbulence"]),
            cast(nn.ScalarVolumeField, ctx["fields.alphat"]),
        )

    def initialise_p(ctx: dict[str, object]) -> None:
        p = cast(nn.ScalarVolumeField, ctx["fields.p"])
        rhok = cast(nn.ScalarVolumeField, ctx["fields.rhok"])
        p[:] = cast(nn.ScalarVolumeField, ctx["fields.p_rgh"]) + rhok * cast(
            nn.ScalarVolumeField, ctx["fields.gh"]
        )
        reference = cast(PressureReference, ctx["models.pressure_reference"])
        if reference.needs_ref:
            p += reference.value - nfb.cell_value(p, reference.cell)

    return [
        field("T", read("T"), depends_on=["_neon_runtime"], write=True),
        field("p_rgh", read("p_rgh"), depends_on=["_neon_runtime"], write=True),
        field("alphat", read("alphat"), depends_on=["_neon_runtime"], write=True),
        field("rhok", create_rhok, depends_on=["_neon_runtime", "fields.T"]),
        field("gh", lambda ctx: nfb.create_gh(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]),
        field(
            "ghf", lambda ctx: nfb.create_ghf(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]
        ),
        model("mag_sf", lambda ctx: nfb.mag_sf(ctx["_neon_runtime"]), depends_on=["_neon_runtime"]),
        model(
            "prgh_pressure_patches",
            create_prgh_patches,
            depends_on=["_neon_runtime", "fields.p_rgh", "fields.rhok", "fields.gh"],
        ),
        model(
            "thermal_diffusivity",
            create_diffusivity,
            depends_on=["_neon_runtime", "models.turbulence", "fields.alphat"],
        ),
        lazy(
            "p_hydrostatic",
            initialise_p,
            depends_on=[
                "fields.p",
                "fields.p_rgh",
                "fields.rhok",
                "fields.gh",
                "models.pressure_reference",
            ],
        ),
    ]


def _update_rhok_field(
    rhok: nn.ScalarVolumeField, T: nn.ScalarVolumeField, config: BoussinesqConfig
) -> None:
    """``rhok = 1 - beta*(T - TRef)``, in the native solver's operation order."""
    rhok[:] = 1.0 - (T - config.TRef) * config.beta


@boussinesq.operation(operation_number="2.5", depends_on=["momentum"])
@BoussinesqFvSchemes.add(ddt="default", div="div(phi,T)", laplacian="default")
@BoussinesqFvSolution.add("T")
@BoussinesqFvSolution.relax("T", kind="equations")
def solve_energy(
    T: nn.ScalarVolumeField,
    phi: nn.ScalarSurfaceField,
    thermal_diffusivity: Model[ThermalDiffusivity],
    pimple_state: Model[_PimpleState],
    neon_runtime: Model[nfb.RunTime],
) -> FieldUpdates:
    """TEqn.H: the energy equation with this outer corrector's flux (``TFinal`` on the last).

    Per outer corrector after the momentum predictor and before the pressure correction
    (the native solver's order: U, T, rhok, p_rgh), with ``alphaEff = nu/Pr + alphat``.
    """
    final = bool(pimple_state.control.final_iter())
    # TEqn.solve() enters T into the residuals PIMPLE's residualControl checks
    pimple_state.residuals["T"] = _solve_T(T, phi, thermal_diffusivity, neon_runtime, final)
    return FieldUpdates({"T": T})


def solve_T(
    T: nn.ScalarVolumeField,
    phi: nn.ScalarSurfaceField,
    thermal_diffusivity: Model[ThermalDiffusivity],
    neon_runtime: Model[nfb.RunTime],
) -> FieldUpdates:
    """TEqn.H once after the PIMPLE loop, with the step's final flux and ``TFinal``."""
    _solve_T(T, phi, thermal_diffusivity, neon_runtime, final=True)
    return FieldUpdates({"T": T})


def _solve_T(
    T: nn.ScalarVolumeField,
    phi: nn.ScalarSurfaceField,
    thermal_diffusivity: ThermalDiffusivity,
    runtime: nfb.RunTime,
    final: bool,
) -> tuple[float, float]:
    """Solve the energy equation of TEqn.H for ``T``; its (initial, final) residual."""
    equation = nn.imp.ddt(T) + nn.imp.div(phi, T) - nn.imp.laplacian(thermal_diffusivity(), T)
    solver = nfb.PDESolverScalar(equation, T, runtime)
    solver.set_final_iter(final)
    solver.relax()  # TEqn.relax()
    entry = solver.solve().entries[0]
    # NeoN's solve, unlike OpenFOAM's, leaves a zeroGradient patch at its old values,
    # which rhok reads
    T.correct_boundary_conditions()
    return (entry.initial_residual, entry.final_residual)


@boussinesq.operation(operation_number="2.7", depends_on=["solve_energy"])
def update_rhok(
    self: ModelRuntime,
    T: nn.ScalarVolumeField,
    rhok: nn.ScalarVolumeField,
    p_rgh: nn.ScalarVolumeField,
    gh: nn.ScalarVolumeField,
    prgh_pressure_patches: Model[list[tuple[int, float]]],
) -> None:
    """The end of TEqn.H: ``rhok`` from the new ``T``; the prghPressure patches follow it."""
    _update_rhok_field(rhok, T, self.config)
    _impose_prgh_pressure(p_rgh, rhok, gh, prgh_pressure_patches)


def energy_after_flow(runtime: ModelRuntime) -> Operations:
    """The model's operations for a run that solves the energy once the flow is solved.

    Use them in place of ``runtime.operations`` when a coupling loop repeats the energy
    equation alone (``wraps`` names ``solve_T``): ``solve_T`` and ``update_rhok`` after
    the PIMPLE loop, so the loop leaves momentum and pressure out and the buoyancy of a
    step takes the ``rhok`` of the step before. Without such a loop the energy stays in
    every outer corrector (``runtime.operations``), as in buoyantBoussinesqPimpleFoam.
    The solver steps them after its PIMPLE loop. Example::

        for op in energy_after_flow(boussinesq):
            time_builder.step(op)
    """
    return after_flow_operations(boussinesq, runtime, solve_T, update_rhok)


def _linear_interpolation(runtime: nfb.RunTime) -> nn.SurfaceInterpolationScalar:
    """The linear face interpolation of TEqn.H's ``laplacian(alphaEff, T)``."""
    return nn.SurfaceInterpolationScalar(
        runtime.executor, runtime.nf_mesh, nn.TokenList(["linear"])
    )


def _load_generic_patch_fields() -> None:
    """Load OpenFOAM's generic patch fields, so ``0/alphat`` may name a compressible wall law."""
    # OpenFOAM reads a patch type it does not know (with its value) only through them;
    # NeoFOAM's reader then maps it to calculated. Loading twice is a no-op
    library = Path(os.environ["FOAM_LIBBIN"]) / "libgenericPatchFields.so"
    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)


def _host(vector: _HostCopyable) -> np.ndarray:
    """A host copy of a NeoN vector as numpy."""
    return np.asarray(vector.copy_to_host())
