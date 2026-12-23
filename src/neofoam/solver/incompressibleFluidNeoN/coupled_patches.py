# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupled patches of the fluid's ``T``: the Dirichlet side ``coupledTemperature``, or mixed."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.framework.coupling import coupled
from neofoam.solver.incompressibleFluid.coupled_patches import _boussinesq_config
from neofoam.solver.neon_runtime import NeoNPatch
from neofoam.solver.regions import (
    NearWallTemperature,
    WallHeatFlux,
    WallTemperature,
    coupled_entries,
)

#: the ``type`` of a coupled patch of each condition, for ``coupled_entries``
PATCH_TYPES = {"coupledTemperature": "calculated", "coupledMixed": "calculated"}


def _host(vector: Any) -> Any:
    """A NeoN vector as a numpy array on the host."""
    return np.asarray(vector.copy_to_host())


@coupled
class CoupledTemperature(NeoNPatch):
    """The Dirichlet side: takes the partner's wall temperature, sends its heat flux.

    The heat flux into the fluid is ``rho cp (nu/Pr + alphat) (T_wall - T_cell)
    deltaCoeffs`` per face area: the two-point wall flux of the energy equation's
    ``laplacian(alphaEff, T)``. A patch of ``0/T`` is coupled by its entry
    ``coupled coupledTemperature;`` on a ``calculated`` patch (NeoN reapplies any other
    condition when it corrects the boundary). ``T`` is the Boussinesq model's, so a
    coupled ``T`` needs that model, and its ``rho`` and ``cp`` for the heat flux, as
    incompressibleFluid's coupled patch does. Example (``0/T``)::

        interface { type calculated; value uniform 300; coupled coupledTemperature; }
    """

    def __init__(self, field: str, patch: str, ctx: Context) -> None:
        config = _boussinesq_config(ctx, patch)
        super().__init__(field, patch, ctx)
        self.rho_cp = float(config.rho) * float(config.cp)  # type: ignore[arg-type]
        self.alpha = float(nfb.read_transport_viscosity(ctx.models["neon_runtime"])) / config.Pr
        # the face values of 0/T until the partner sends, imposed as fixed
        self.set_wall_T(self.wall_T())

    def kDelta(self) -> Any:
        """The conductance between the cells and the faces, ``rho cp alphaEff deltaCoeffs``."""
        alphat = _host(self.ctx.fields["alphat"].boundary_data_value())[self.faces]
        return self.rho_cp * (self.alpha + alphat) * self.delta_coeffs

    def heat_flux(self) -> Any:
        """The heat flux through each face into the fluid, in W/m^2."""
        return self.kDelta() * (self.wall_T() - self.cell_T())

    @coupled.sends
    def send(self) -> WallHeatFlux:
        return WallHeatFlux(q=self.heat_flux())

    @coupled.receives
    def receive(self, data: WallTemperature) -> None:
        self.set_wall_T(data.T)


@coupled
class CoupledMixed(CoupledTemperature):
    """A Robin side: takes the partner's near-wall temperature and conductance, sends its own.

    The patch is mixed, as OpenFOAM's ``turbulentTemperatureCoupledBaffleMixed``: the
    partner's cell temperature as reference value, weighted by
    ``kDelta_partner / (kDelta_partner + kDelta_own)``, implicit in the energy equation's
    laplacian; ``kDelta`` is the fluid's ``rho cp (nu/Pr + alphat) deltaCoeffs``. Needs
    what :class:`CoupledTemperature` needs. Example (``0/T``)::

        interface { type calculated; value uniform 300; coupled coupledMixed; }
    """

    @coupled.sends
    def send(self) -> NearWallTemperature:  # type: ignore[override]
        # no hook follows the fluid's T solve: refresh the face values (written T, the
        # wallHeatFlux source) from the solved cells here, before every send
        if self.mixed is not None:
            self._set_mixed(*self.mixed)
        return NearWallTemperature(T=self.cell_T(), kDelta=self.kDelta())

    @coupled.receives
    def receive(self, data: NearWallTemperature) -> None:  # type: ignore[override]
        self._set_mixed(data.T, data.value_fraction(self.kDelta()))


COUPLED_PATCHES: dict[str, type[CoupledTemperature]] = {
    "coupledTemperature": CoupledTemperature,
    "coupledMixed": CoupledMixed,
}


def start_entries(time_dir: Path) -> dict[str, str]:
    """The coupled entries of ``<time_dir>/T``; none without the file."""
    path = time_dir / "T"
    return coupled_entries(path, PATCH_TYPES) if path.is_file() else {}


def coupled_patches(
    field: str, ctx: Context, entries: Mapping[str, str]
) -> dict[str, CoupledTemperature]:
    """The coupled patches of ``field`` by patch; ``entries``: patch -> condition."""
    return {
        patch: COUPLED_PATCHES[condition](field, patch, ctx) for patch, condition in entries.items()
    }
