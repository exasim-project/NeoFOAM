# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Coupled patches of ``T`` on ``calculated`` NeoN patches: a Dirichlet-Neumann pair, or mixed."""

from __future__ import annotations

from typing import Any, Mapping

import neon._neon as nn
import numpy as np

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.framework.coupling import coupled
from neofoam.solver.neon_runtime import NeoNPatch
from neofoam.solver.regions import NearWallTemperature, WallHeatFlux, WallTemperature


class ConductionPatch(NeoNPatch):
    """A coupled patch of the solid: the conductance ``h`` between the cells and the faces."""

    def __init__(self, field: str, patch: str, ctx: Context) -> None:
        super().__init__(field, patch, ctx)
        # per face area
        self.h = ctx.models["conduction"].properties.k * self.delta_coeffs

    def terms(self) -> list[Any]:
        """The terms the patch adds to the right-hand side."""
        return []

    def solved(self) -> None:
        """Called after the field is solved and its boundary corrected."""


@coupled
class CoupledTemperature(ConductionPatch):
    """The Dirichlet side: takes the partner's wall temperature, sends its heat flux."""

    def __init__(self, field: str, patch: str, ctx: Context) -> None:
        super().__init__(field, patch, ctx)
        self.set_wall_T(self.wall_T())

    @coupled.sends
    def send(self) -> WallHeatFlux:
        """The heat flux per face area from the wall into the region."""
        return WallHeatFlux(q=self.h * (self.wall_T() - self.cell_T()))

    @coupled.receives
    def receive(self, data: WallTemperature) -> None:
        """Take the partner's wall temperature as the faces' fixed values."""
        self.set_wall_T(data.T)


@coupled
class CoupledHeatFlux(ConductionPatch):
    """The Neumann side: takes the partner's heat flux, sends its wall temperature.

    NeoN sets no per-face gradient from Python, so the heat flux enters as an explicit
    source in the cells next to the faces.
    """

    def __init__(self, field: str, patch: str, ctx: Context) -> None:
        super().__init__(field, patch, ctx)
        rt = ctx.models["neon_runtime"]
        self.capacities = ctx.models["conduction"].rho_cp * np.asarray(
            rt.nf_mesh.cell_volumes.copy_to_host()
        )
        self.source = nfb.create_uniform_volume_field(rt, f"heatIn({patch})", 0.0)
        # until the partner sends, the heat flux its value in 0/T gives
        self._set_heat_in(self.h * (super().wall_T() - self.cell_T()))

    def _set_heat_in(self, heat_in: Any) -> None:
        """Store the heat flux in per face and spread it as the cells' source."""
        self.heat_in = np.asarray(heat_in, dtype=float)
        source = np.zeros(len(self.capacities))
        np.add.at(source, self.owners, self.heat_in * self.areas)
        nfb.copy_from_host(self.source, source / self.capacities)

    def wall_T(self) -> Any:
        """The wall temperature the heat flux in gives, ``T_cell + q / h``."""
        return self.cell_T() + self.heat_in / self.h

    def terms(self) -> list[Any]:
        return [nn.exp.source(self.source)]

    def solved(self) -> None:
        """Store the sent wall temperature as the face values, so the written ``T`` holds it."""
        # refValue / refGrad stay: the equation reads the flux from the source
        nfb.set_patch_values(
            self.ctx.fields[self.field], self.patch_id, np.ascontiguousarray(self.wall_T())
        )

    @coupled.sends
    def send(self) -> WallTemperature:
        """The wall temperature on the faces."""
        return WallTemperature(T=self.wall_T())

    @coupled.receives
    def receive(self, data: WallHeatFlux) -> None:
        """Take the partner's heat flux, out of its region, as the heat flux in."""
        self._set_heat_in(-np.asarray(data.q, dtype=float))


@coupled
class CoupledMixed(ConductionPatch):
    """A Robin side: takes the partner's near-wall temperature and conductance, sends its own.

    The patch is mixed, as OpenFOAM's ``turbulentTemperatureCoupledBaffleMixed``: the
    partner's cell temperature as reference value, weighted by
    ``kDelta_partner / (kDelta_partner + kDelta_own)``; the laplacian treats the weight
    implicitly. Both sides of the interface are ``coupledMixed``. Until the partner sends,
    the face values of ``0/T`` are fixed.
    """

    def __init__(self, field: str, patch: str, ctx: Context) -> None:
        super().__init__(field, patch, ctx)
        self.set_wall_T(self.wall_T())

    def solved(self) -> None:
        """Refresh the face values from the solved cells, so the written ``T`` holds them."""
        if self.mixed is not None:
            self._set_mixed(*self.mixed)

    @coupled.sends
    def send(self) -> NearWallTemperature:
        """The temperature of the cells next to the faces and their conductance to the faces."""
        return NearWallTemperature(T=self.cell_T(), kDelta=self.h)

    @coupled.receives
    def receive(self, data: NearWallTemperature) -> None:
        """Take the partner's near-wall temperature as reference value, weighted by kDelta."""
        self._set_mixed(data.T, data.value_fraction(self.h))


COUPLED_PATCHES: dict[str, type[ConductionPatch]] = {
    "coupledTemperature": CoupledTemperature,
    "coupledHeatFlux": CoupledHeatFlux,
    "coupledMixed": CoupledMixed,
}

#: the ``type`` of a coupled patch of each condition, for ``coupled_entries``
PATCH_TYPES = {condition: "calculated" for condition in COUPLED_PATCHES}


def coupled_patches(
    field: str, ctx: Context, entries: Mapping[str, str]
) -> dict[str, ConductionPatch]:
    """The coupled patches of ``field`` by patch; ``entries``: patch -> condition."""
    return {
        patch: COUPLED_PATCHES[condition](field, patch, ctx) for patch, condition in entries.items()
    }
