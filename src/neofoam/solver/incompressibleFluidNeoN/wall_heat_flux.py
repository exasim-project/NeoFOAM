# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — a source's ``resolve`` takes the
# live Context (see neofoam.postprocess.node).

"""The ``wallHeatFlux`` post-processing source: the heat flux into the fluid through a patch."""

from typing import Any, Literal

import numpy as np

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.postprocess import NeoNPatchGeometry, PatchDataSet, Source
from neofoam.solver.incompressibleFluid.coupled_patches import _boussinesq_config


def _host(vector: Any) -> Any:
    """A NeoN vector as a numpy array on the host."""
    return np.asarray(vector.copy_to_host())


@Source.register
class WallHeatFlux(Source):
    """The heat flux into the fluid through each face of a patch, in W/m^2.

    The flux of the energy equation's ``laplacian(alphaEff, T)`` at the wall, as the
    coupled patch ``coupledTemperature`` sends it:
    ``rho cp (nu/Pr + alphat) (T_wall - T_cell) deltaCoeffs``, laminar plus turbulent
    conduction, with ``alphat`` on the faces. It needs the Boussinesq model with ``rho``
    and ``cp`` in ``constant/transportProperties``. Integrate it over the patch for the
    heat flow in W, positive into the fluid (``system/postProcess.yaml``)::

        tables:
          - name: heat_heatSink
            source: {type: wallHeatFlux, patch: air_to_heatSink}
            pipeline: [{type: surfIntegrate, name: heat_heatSink}]
    """

    type: Literal["wallHeatFlux"] = "wallHeatFlux"
    patch: str
    field: str = "T"

    def resolve(self, ctx: Context) -> PatchDataSet:
        config = _boussinesq_config(ctx, self.patch)
        temperature = ctx.fields[self.field]
        geometry = NeoNPatchGeometry(ctx.mesh, self.patch, ctx.fields, temperature.mesh())
        faces = geometry.faces
        owners = _host(geometry.boundary.face_owners())[faces]
        cell_T = _host(temperature.internal_vector())[owners]
        alphat = geometry.sample("alphat")
        alpha = float(nfb.read_transport_viscosity(ctx.models["neon_runtime"])) / config.Pr
        conductance = (
            float(config.rho)  # type: ignore[arg-type]
            * float(config.cp)  # type: ignore[arg-type]
            * (alpha + alphat)
            * _host(geometry.boundary.delta_coeffs())[faces]
        )
        heat_flux = conductance * (geometry.sample(self.field) - cell_T)
        return PatchDataSet(name="wallHeatFlux", field=heat_flux, geometry=geometry)
