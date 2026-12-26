# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The coupled patches of the fluid: of ``T`` (heat)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from pybFoam import fvc

from neofoam.framework.context import Context
from neofoam.framework.coupling import coupled
from neofoam.io import region_path
from neofoam.solver.regions import WallHeatFlux, WallTemperature, coupled_entries

from .models.boussinesq import BoussinesqConfig


def _boussinesq_config(ctx: Context, patch: str) -> BoussinesqConfig:
    """The run's Boussinesq config with ``rho`` and ``cp``; ``ValueError`` without them.

    Matches the model by its name, so the NeoN fluid's boussinesq model is found too.
    """
    model = next(
        (
            m
            for m in ctx.models.values()
            if getattr(getattr(m, "spec", None), "name", None) == "boussinesq"
        ),
        None,
    )
    if model is None:
        raise ValueError(
            f"the coupled patch {patch} of T (CoupledTemperature) needs the boussinesq "
            "model: beta and TRef in constant/transportProperties"
        )
    config: BoussinesqConfig = model.config
    missing = [name for name in ("rho", "cp") if getattr(config, name) is None]
    if missing:
        raise ValueError(
            f"the coupled patch {patch} of T (CoupledTemperature) exchanges the heat flux "
            f"rho cp (nu/Pr + alphat) dT/dn: set {' and '.join(missing)} (SI units) in "
            "constant/transportProperties"
        )
    return config


class FoamPatch:
    """A patch of the OpenFOAM field ``field`` of the case's mesh region ``mesh_region``."""

    def __init__(
        self,
        field: str,
        patch: str,
        ctx: Context,
        case_dir: Path = Path("."),
        mesh_region: str = "region0",
    ) -> None:
        self.field = field
        self.patch = patch
        self.ctx = ctx
        self.case_dir = Path(case_dir)
        self.mesh_region = mesh_region

    def wall_T(self) -> Any:
        """The values of the patch, a copy."""
        return np.array(np.asarray(self.ctx.fields[self.field][self.patch]))

    def set_wall_T(self, values: Any) -> None:
        # through the numpy view: OpenFOAM disables operator= of a fixedValue patch
        np.asarray(self.ctx.fields[self.field][self.patch])[:] = np.asarray(values, dtype=float)


@coupled
class CoupledTemperature(FoamPatch):
    """The Dirichlet side: takes the partner's wall temperature, sends its heat flux.

    A patch of ``0/T`` is coupled by its entry ``coupled coupledTemperature;`` on an
    OpenFOAM ``fixedValue`` patch. Raises ``ValueError`` without the boussinesq model or
    its ``rho`` and ``cp``.
    """

    def __init__(
        self,
        field: str,
        patch: str,
        ctx: Context,
        case_dir: Path = Path("."),
        mesh_region: str = "region0",
    ) -> None:
        config = _boussinesq_config(ctx, patch)
        super().__init__(field, patch, ctx, case_dir, mesh_region)
        self.rho_cp = float(config.rho) * float(config.cp)  # type: ignore[arg-type]
        self.Pr = float(config.Pr)

    def heat_flux(self) -> Any:
        """The heat flux through each face into the fluid, ``rho cp (nu/Pr + alphat) dT/dn``."""
        T = self.ctx.fields[self.field]
        sn_grad = fvc.snGrad(T)
        gradient = np.array(np.asarray(sn_grad()[self.patch]))
        nu = self.ctx.models["turbulence"].nu()
        nu_wall = np.array(np.asarray(nu()[self.patch]))
        alphat = np.array(np.asarray(self.ctx.fields["alphat"][self.patch]))
        return self.rho_cp * (nu_wall / self.Pr + alphat) * gradient

    @coupled.sends
    def send(self) -> WallHeatFlux:
        return WallHeatFlux(q=self.heat_flux())

    @coupled.receives
    def receive(self, data: WallTemperature) -> None:
        self.set_wall_T(data.T)


COUPLED_PATCHES: dict[str, type[FoamPatch]] = {
    "coupledTemperature": CoupledTemperature,
}

#: the ``type`` of a coupled patch of each condition, for ``coupled_entries``
PATCH_TYPES = {"coupledTemperature": "fixedValue"}

#: the coupled field files of the fluid and their conditions
COUPLED_FIELDS = {"T": PATCH_TYPES}


def start_entries(
    case_dir: Path, time_name: str, field: str = "T", mesh_region: str = "region0"
) -> dict[str, str]:
    """The coupled entries of the region's ``field`` at the start time; none without its file."""
    path = region_path(case_dir / time_name, mesh_region) / field
    return coupled_entries(path, COUPLED_FIELDS[field]) if path.is_file() else {}


def coupled_patches(
    field: str,
    ctx: Context,
    entries: Mapping[str, str],
    case_dir: Path = Path("."),
    mesh_region: str = "region0",
) -> dict[str, FoamPatch]:
    """The coupled patches of ``field`` by patch; ``entries``: patch -> condition."""
    return {
        patch: COUPLED_PATCHES[condition](field, patch, ctx, case_dir, mesh_region)
        for patch, condition in entries.items()
    }
