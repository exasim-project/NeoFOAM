# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The pybFoam side of the VoF parity tests: each op as interFoam writes it.

An op is a function of the case and the request's parameters. It advances a copy of its
field, so no op sees what another one changed. Face results hold the internal faces, then
the faces of the non-empty patches: NeoN's layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pybFoam as pyf
from _alpha_eqn import AlphaRun, advance, controls_of
from _outputs import pack
from _worker import serve
from pybFoam import (
    fvc,
    multiphase,
    surfaceScalarField,
    surfaceVectorField,
    volScalarField,
    volVectorField,
)

from neofoam.algorithms.mules import AlphaFields, OpenFOAMMulesOps

_VELOCITIES = ("URotation", "UTranslation")
_SCALAR_FIELDS = (
    "alpha",
    "alphaFixed",
    "alphaFixedShifted",
    "alphaInletOutlet",
    "alphaOutletInlet",
    "alphaSmooth",
    "T",
    "TfixedGradient",
    "p_rgh",
    "p_rghFixed",
    "rAU",
)


@dataclass(frozen=True)
class _Case:
    runtime: Any
    mesh: Any
    phi: Any
    mixture: Any
    fields: dict[str, Any]

    def use_velocity(self, name: str) -> None:
        self.phi.assign(fvc.flux(self.fields[name]))


def _with_boundary(case: _Case, field: Any) -> np.ndarray:
    """Internal then wall values: the mesh has one patch."""
    return np.concatenate([np.asarray(field.internalField()), np.asarray(field["walls"])])


def _alpha(case: _Case, name: str, velocity: str) -> Any:
    """A copy with its boundary corrected by the flux of *velocity*, which becomes ``phi``."""
    case.use_velocity(velocity)
    alpha = volScalarField(case.fields[name])
    alpha.correctBoundaryConditions()
    return alpha


def _nhatf_values(case: _Case, alpha: Any) -> np.ndarray:
    """interfaceProperties::calculateK's ``gradAlphaf/(|gradAlphaf| + deltaN) & Sf``."""
    grad = surfaceVectorField(
        pyf.Word("gradAlphaf"),
        fvc.interpolate(fvc.grad(alpha, scheme="Gauss linear"), scheme="linear"),
    )
    grad_f, sf = _with_boundary(case, grad), _with_boundary(case, case.mesh.Sf())
    delta_n = 1e-8 / np.cbrt(np.asarray(case.mesh.V()).mean())
    magnitude = np.sqrt(np.sum(grad_f * grad_f, axis=1))
    return np.sum(grad_f / (magnitude + delta_n)[:, None] * sf, axis=1)


def _nhatf_field(case: _Case, alpha: Any) -> Any:
    # an oriented, dimensioned copy of phi to hold the values; phic zeroes its boundary
    unit_velocity = pyf.dimensionedScalar("unitVelocity", pyf.dimVelocity, 1.0)
    nhatf = surfaceScalarField(pyf.Word("nHatf"), case.phi / unit_velocity)
    internal = np.asarray(nhatf.internalField())
    internal[:] = _nhatf_values(case, alpha)[: len(internal)]
    return nhatf


def _phic(case: _Case, c_alpha: float) -> Any:
    """alphaEqn.H's phic = cAlpha*|phi/magSf|, zero on the non-coupled walls."""
    phic = surfaceScalarField(pyf.Word("phic"), pyf.mag(case.phi / case.mesh.magSf()) * c_alpha)
    phic["walls"] = pyf.scalarField([0.0] * len(phic["walls"]))
    return phic


def _compression_flux(phir: Any, alpha: Any) -> Any:
    """fvc::flux(-fvc::flux(-phir, 1 - alpha, linear), alpha, linear)."""
    alpha2 = volScalarField(pyf.Word("alpha2"), -alpha + 1.0)
    neg_phir = surfaceScalarField(pyf.Word("negPhir"), -phir)
    flux2 = surfaceScalarField(
        pyf.Word("flux2"), fvc.flux(neg_phir, alpha2, key="div(phirb,alpha)")
    )
    neg_flux2 = surfaceScalarField(pyf.Word("negFlux2"), -flux2)
    return surfaceScalarField(
        pyf.Word("compressionFlux"), fvc.flux(neg_flux2, alpha, key="div(phirb,alpha)")
    )


def _alpha_phi_un(case: _Case, alpha: Any, c_alpha: float) -> Any:
    phir = surfaceScalarField(pyf.Word("phir"), _phic(case, c_alpha) * _nhatf_field(case, alpha))
    return surfaceScalarField(
        pyf.Word("alphaPhiUn"),
        fvc.flux(case.phi, alpha, key="div(phi,alpha)") + _compression_flux(phir, alpha),
    )


def phase_flux(case: _Case, field: str, velocity: str, c_alpha: float) -> np.ndarray:
    return _with_boundary(case, _alpha_phi_un(case, _alpha(case, field, velocity), c_alpha))


def compression_velocity(case: _Case, velocity: str, c_alpha: float) -> np.ndarray:
    case.use_velocity(velocity)
    return _with_boundary(case, _phic(case, c_alpha))


def compression_flux(case: _Case, field: str, velocity: str) -> np.ndarray:
    """The compression flux with ``phir = phi``."""
    alpha = _alpha(case, field, velocity)
    return _with_boundary(case, _compression_flux(case.phi, alpha))


def nhatf(case: _Case, field: str, velocity: str) -> np.ndarray:
    return _nhatf_values(case, _alpha(case, field, velocity))


def corrected_walls(case: _Case, field: str, velocity: str) -> np.ndarray:
    """The wall values after correctBoundaryConditions."""
    return np.array(_alpha(case, field, velocity)["walls"])


def courant_numbers(case: _Case, field: str, velocity: str, delta_t: float) -> np.ndarray:
    """CourantNo.H and advectorVoF's alphaCourantNo.H."""
    alpha = np.array(_alpha(case, field, velocity).internalField())
    sum_phi = volScalarField(pyf.Word("sumPhi"), fvc.surfaceSum(pyf.mag(case.phi)))
    courant = np.array(sum_phi.internalField()) / np.array(case.mesh.V())
    interface = (alpha > 0.01) & (alpha < 0.99)
    return np.array([0.5 * np.max(courant) * delta_t, 0.5 * np.max(interface * courant) * delta_t])


def mules_explicit(
    case: _Case, field: str, velocity: str, delta_t: float, n_steps: int, n_corr: int
) -> np.ndarray:
    """*n_steps* of alphaEqn.H, each of *n_corr* correctors that advance from the step's start."""
    alpha = _alpha(case, field, velocity)
    case.runtime.setDeltaT(delta_t, False)
    for _ in range(n_steps):
        # MULES advances from oldTime(), which only a new time index would update
        alpha.oldTime().assign(alpha)
        for _ in range(n_corr):
            alpha_phi = _alpha_phi_un(case, alpha, 1.0)
            pyf.mules.explicit_solve(alpha, case.phi, alpha_phi)
    return pack(
        alpha=np.array(alpha.internalField()),
        walls=np.array(alpha["walls"]),
        flux=_with_boundary(case, alpha_phi),
    )


def mules_correct(
    case: _Case, field: str, base: str, velocity: str, delta_t: float, relax_old: float
) -> np.ndarray:
    """MULES::correct with ``alphaPhiUn(field) - upwind(base)``, then alphaEqn.H's blend."""
    alpha, base_alpha = _alpha(case, field, velocity), _alpha(case, base, velocity)
    case.runtime.setDeltaT(delta_t, False)
    before = np.asarray(alpha.internalField()).copy()  # np.array would share the memory
    alpha_phi_un = _alpha_phi_un(case, alpha, 1.0)
    base_flux = fvc.flux(case.phi, base_alpha, key="divT_upwind")
    correction = surfaceScalarField(pyf.Word("alphaPhiCorr"), alpha_phi_un - base_flux)
    pyf.mules.correct(alpha, alpha_phi_un, correction)
    after = np.array(alpha.internalField())
    blended = (1.0 - relax_old) * after + relax_old * before if relax_old else after
    return pack(alpha=blended, flux=_with_boundary(case, correction))


@dataclass(frozen=True)
class _Interface:
    """The mixture's ``cAlpha``/``nHatf`` for *alpha*: the case's mixture has a field of its own."""

    case: _Case
    alpha: Any
    c_alpha: float

    def cAlpha(self) -> float:
        return self.c_alpha

    def nHatf(self) -> Any:
        return _nhatf_field(self.case, self.alpha)

    def correct(self) -> None:
        """nHatf is computed from the current alpha."""


def alpha_eqn(
    case: _Case, field: str, oc_coeff: float, second_flux: float, delta_t: float, **settings: Any
) -> np.ndarray:
    alpha, phi = _alpha(case, field, "UTranslation"), case.phi
    case.mesh.setFluxRequired(pyf.Word(field))
    case.runtime.setDeltaT(delta_t, False)
    controls = controls_of(field, settings)
    ops = OpenFOAMMulesOps(alpha, _Interface(case, alpha, controls.cAlpha))
    fields = AlphaFields(
        alpha,
        surfaceScalarField(pyf.Word("alphaPhiUn"), 0.0 * phi),
        surfaceScalarField(pyf.Word("alphaPhi10"), 0.0 * phi),
        alpha2=volScalarField(pyf.Word("alpha2"), -alpha + 1.0),
    )
    phi0 = surfaceScalarField(pyf.Word("phi0"), 1.0 * phi)
    run = AlphaRun(case.runtime, ops, fields, phi, phi0, second_flux)
    flux = advance(run, controls, oc_coeff, lambda faces: _with_boundary(case, faces))
    return pack(alpha=np.array(alpha.internalField()), walls=np.array(alpha["walls"]), flux=flux)


def _rho(case: _Case) -> Any:
    alpha1 = case.mixture.alpha1()
    alpha2 = volScalarField(pyf.Word("alpha2"), -alpha1 + 1.0)
    return volScalarField(
        pyf.Word("rho"), alpha1 * case.mixture.rho1() + alpha2 * case.mixture.rho2()
    )


def density(case: _Case) -> np.ndarray:
    return _with_boundary(case, _rho(case))


def viscosity(case: _Case) -> np.ndarray:
    case.mixture.correct()
    return _with_boundary(case, volScalarField(pyf.Word("nuMixture"), case.mixture.nu()))


def _rauf(case: _Case) -> Any:
    return surfaceScalarField(pyf.Word("rAUf"), fvc.interpolate(case.fields["rAU"]))


def _phig(case: _Case) -> Any:
    """pEqn.H's gravity flux, with ``ghRef = 0``."""
    g = pyf.uniformDimensionedVectorField(case.mesh, "g")
    ghf_sn_grad = surfaceScalarField(
        pyf.Word("ghfSnGradRho"), (g & case.mesh.Cf()) * fvc.snGrad(_rho(case))
    )
    return surfaceScalarField(pyf.Word("phig"), -ghf_sn_grad * _rauf(case) * case.mesh.magSf())


def constrained_pressure(case: _Case, field: str) -> np.ndarray:
    """pEqn.H's constrainPressure for phiHbyA = phi + phig, then the patch evaluation."""
    case.use_velocity("URotation")
    phi_hbya = surfaceScalarField(pyf.Word("phiHbyA"), case.phi + _phig(case))
    pressure = volScalarField(case.fields[field])
    pyf.constrainPressure(pressure, case.fields["URotation"], phi_hbya, _rauf(case))
    pressure.correctBoundaryConditions()
    return _with_boundary(case, pressure)


def buoyant_velocity(case: _Case) -> np.ndarray:
    """U + rAU*reconstruct((phig - phi)/rAUf): HbyA = U and phi as the pressure flux."""
    case.use_velocity("URotation")
    update = case.fields["rAU"] * fvc.reconstruct((_phig(case) - case.phi) / _rauf(case))
    velocity = volVectorField(pyf.Word("velocity"), case.fields["URotation"] + update)
    return np.array(velocity.internalField())


def sn_grad(case: _Case, field: str) -> np.ndarray:
    values = case.mixture.alpha1() if field == "alpha.water" else case.fields[field]
    return _with_boundary(case, surfaceScalarField(pyf.Word("snGrad"), fvc.snGrad(values)))


def curvature(case: _Case) -> np.ndarray:
    """``-fvc::div(rhoPhi)`` in the curvature's place: phi itself is free of divergence."""
    case.use_velocity("URotation")
    rho_phi = surfaceScalarField(pyf.Word("rhoPhi"), fvc.interpolate(_rho(case)) * case.phi)
    return _with_boundary(case, volScalarField(pyf.Word("K"), -fvc.div(rho_phi)))


def surface_tension_force(case: _Case) -> np.ndarray:
    case.mixture.correct()
    force = surfaceScalarField(pyf.Word("stf"), case.mixture.surfaceTensionForce())
    return _with_boundary(case, force)


def n_wall_faces(case: _Case) -> np.ndarray:
    return np.array(len(case.phi["walls"]))


def volumes(case: _Case) -> np.ndarray:
    return np.array(case.mesh.V())


def _main() -> None:
    # pybFoam holds raw references across these objects: they stay in this frame while serving
    arg_list = pyf.argList(["openfoamVofWorker"])
    runtime = pyf.Time(arg_list)
    mesh = pyf.fvMesh(runtime)
    fields = {name: volScalarField.read_field(mesh, name) for name in _SCALAR_FIELDS}
    fields |= {name: volVectorField.read_field(mesh, name) for name in _VELOCITIES}
    phi = pyf.createPhi(fields["URotation"])
    mixture = multiphase.immiscibleIncompressibleTwoPhaseMixture(fields["URotation"], phi)
    case = _Case(runtime, mesh, phi, mixture, fields)
    serve(lambda request: globals()[request["func"]](case, **request["params"]))


if __name__ == "__main__":
    _main()
