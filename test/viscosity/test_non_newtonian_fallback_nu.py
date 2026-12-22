# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The OpenFOAM viscosity fallback publishes a real transport model's ``nu``.

``select_viscosity_model`` returns an ``OpenFOAMViscosityModel`` for every
``transportModel`` with no registered native model, and the solver then asks it
for ``fields.nu``. Every other test of that adapter injects a fake factory, so
they all passed while pybFoam's ``singlePhaseTransportModel`` exposed no ``nu()``
binding at all and the fallback died on its first real use (a non-Newtonian
tutorial, ``AttributeError: … has no attribute 'nu'``). This test therefore uses
the *real* pybFoam transport.

The case (:data:`NON_NEWTONIAN_CASE`, built from the turbulence tests'
:data:`~turbulence._parity_case.TURBULENCE_BOX`) is a unit cube of 1 x 1 x 4 uniform
cells whose two z faces are noSlip walls, carrying a uniform ``U = (1 0 0)``; the single
cell column in x/y keeps the strain rate purely a z-derivative. With
``Gauss linear`` gradients the two interior cells see a uniform neighbourhood, so
their strain rate is 0; the two near-wall cells see the wall's 0 against their own
1 across half a cell, giving ``dUx/dz = 1/0.25 = 4`` and hence
``strainRate = sqrt(2)*mag(symm(grad U)) = 4 1/s``. Feeding those into
:data:`CROSS_POWER_LAW` — which the case is built with —
``nu = (nu0 - nuInf)/(1 + (m*strainRate)^n) + nuInf`` gives the two expected values
below. They are exact rational arithmetic on an orthogonal mesh, so the tolerance is
at round-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run
from pybFoam.turbulence import singlePhaseTransportModel
from turbulence._parity_case import (
    TURBULENCE_BOX,
    TURBULENCE_SCHEMES,
    TURBULENCE_SOLVERS,
    box_mesh,
)

from neofoam.fields.bc import NoSlipBC
from neofoam.tooling.casebuild import block_mesh, field, patch
from neofoam.viscosity.config import TransportPropertiesConfig
from neofoam.viscosity.selection import select_viscosity_model

#: The ``CrossPowerLawCoeffs`` block of the case, chosen so the expected nu values
#: below come out as short exact decimals.
CROSS_POWER_LAW = {"nu0": 1e-3, "nuInf": 1e-5, "m": 1, "n": 2}

#: The CrossPowerLaw box: ``nu = (nu0 - nuInf)/(1 + (m*strainRate)^n) + nuInf``, for
#: which no native NeoFOAM viscosity model is registered, so the solver's selection
#: resolves to the OpenFOAM fallback adapter. ``Gauss linear`` gradients (the base's)
#: make the strain rate analytically derivable. No equation is solved (the transport
#: model is only constructed and asked for nu), so the base's turbulence schemes and
#: every solver entry go.
NON_NEWTONIAN_CASE = (
    TURBULENCE_BOX
    | box_mesh((1, 1, 4), ("zMin", "zMax"))
    | field("U", internal=(1.0, 0.0, 0.0), bc=dict.fromkeys(("zMin", "zMax"), NoSlipBC()))
    | patch(
        "constant/transportProperties",
        transportModel="CrossPowerLaw",
        CrossPowerLawCoeffs=CROSS_POWER_LAW,
        remove=["nu"],
    )
    | patch("system/fvSchemes", remove=TURBULENCE_SCHEMES)
    | patch(
        "system/fvSolution",
        {"PIMPLE.nCorrectors": 1},
        remove=[*TURBULENCE_SOLVERS, "PIMPLE.momentumPredictor"],
    )
    | block_mesh()
)

#: Zero strain rate ⇒ nu = (nu0 - nuInf)/1 + nuInf = nu0.
NU_UNSHEARED = 1e-3

#: strainRate = 4 1/s ⇒ nu = (1e-3 - 1e-5)/(1 + 4**2) + 1e-5.
NU_SHEARED = 9.9e-4 / 17.0 + 1e-5

#: Cell order along z for a 1 x 1 x 4 block: the two outer cells touch the walls.
NU_PER_CELL = [NU_SHEARED, NU_UNSHEARED, NU_UNSHEARED, NU_SHEARED]


@dataclass(frozen=True)
class Viscosity:
    """The selected viscosity model, and the name and cell values of its ``nu``."""

    model: str
    name: str
    nu: np.ndarray


def build_viscosity() -> Viscosity:
    """Select and build the case's viscosity model with the calls the solver makes.

    They are those of ``incompressibleFluid.create_fields``: ``create_laminar_transport``,
    ``select_viscosity_model``, ``build_viscosity`` and ``create_nu``.
    """
    runtime = pyf.Time(pyf.argList(["nonNewtonianNu"]))
    mesh = pyf.fvMesh(runtime)
    U = pyf.volVectorField.read_field(mesh, "U")
    phi = pyf.createPhi(U)
    transport = singlePhaseTransportModel(U, phi)

    model = select_viscosity_model(TransportPropertiesConfig.load(case_dir=Path.cwd()))
    nu = model.build(transport=transport).nu_field()

    return Viscosity(
        model=type(model).__name__,
        name=str(nu.name()),
        nu=np.asarray(nu.internalField()).copy(),
    )


def test_non_newtonian_fallback_publishes_transport_nu(tmp_path: Path) -> None:
    case = NON_NEWTONIAN_CASE.build_at(tmp_path / "case")

    viscosity = run(case, build_viscosity)

    assert viscosity.model == "OpenFOAMViscosityModel"
    assert viscosity.name == "nu"
    assert viscosity.nu == pytest.approx(NU_PER_CELL, rel=1e-12, abs=0)
