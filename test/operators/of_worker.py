# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Persistent pybFoam evaluation worker for one staged case.

Started as ``python of_worker.py`` in the case directory by ``_parity.Worker``. At
startup it reads the mesh the stager meshed and serves JSON-line
requests from stdin (``{"func", "args", "scheme", "out", "data"?}``), saving each array
result as ``<out>.npy`` and replying ``#RESULT {...}`` on stdout.

Field values come from the tests: ``field.set`` copies a pushed numpy array
into the field's ``internalField``, corrects the boundary conditions, and
persists ``0/<name>`` (``writePrecision 17`` — round-trips unchanged) so
the neon workers can reload exactly the same values. ``flux.update``
re-derives ``phi = fvc::flux(U)`` from the current ``U``.

Operator notes:
- ``fvc.gradTensor(U)``: the tensor gradient under the requested grad scheme,
  returned as the flat 9 components per cell.
- ``fvc.simplecFluxCorrection(rAU, rAtU, T)``: the SIMPLEC flux correction as
  the ``incompressibleFluid`` solver writes it, with ``T`` standing in for the
  pressure. ``fvc.snGrad`` takes the requested scheme inline, so ``corrected``
  / ``uncorrected`` need no fvSchemes staging.
- ``fvc.snGrad(T)`` and ``mesh.magSf`` / ``mesh.Cf``: internal faces followed by the
  ``walls`` faces, NeoN's surface layout (the case has the one patch).
- ``constrainPressure``: ``constrainPressure(p_rgh, U, phiHbyA, rAUf)`` with
  ``phiHbyA = flux(U) + flux(U)*interpolate(T)`` standing in for a buoyancy flux
  (one that differs from ``Sf & U`` on the walls), answered with the ``walls``
  snGrad of ``p_rgh`` (its fixedFluxPressure gradient). ``_unit`` makes the
  dimensions of these stand-ins check out without changing a value.
- ``updateVelocityBuoyant``: ``U + rAU*reconstruct(flux(U)*snGrad(T)/rAUf)``, the
  buoyant velocity corrector with ``U`` standing in for HbyA.
- ``fvm.*`` return the assembled matrix applied to the current field,
  ``M & psi``. ``operator&`` is not bound, but per component
  ``M & psi == A()*psi - H()`` (the component-average boundary-diagonal terms
  cancel).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pybFoam as pyf
from _serve import Op, serve_ops
from _worker import arg_list, in_neon_order
from pybFoam import (
    fvc,
    fvm,
    fvScalarMatrix,
    fvVectorMatrix,
    surfaceScalarField,
    volScalarField,
    volVectorField,
)
from schemes import div_scheme, grad_scheme


def _internal(result: Any) -> np.ndarray:
    return in_neon_order(result.ref())


def _with_walls(field: Any) -> np.ndarray:
    """The cells or internal and processor faces, then the ``walls`` faces."""
    return in_neon_order(field, ["walls"])


def _unit(dimensions: Any) -> Any:
    """A 1 with ``dimensions``: T stands in for quantities of other units, the values stay."""
    return pyf.dimensionedScalar("unit", dimensions, 1.0)


def _constrain_pressure(p_rgh: Any, u: Any, rau: Any, t: Any) -> np.ndarray:
    """The fixedFluxPressure gradient constrainPressure sets on the walls."""
    rauf = pyf.surfaceScalarField(pyf.Word("rAUf"), fvc.interpolate(rau))
    flux_unit = _unit(pyf.dimless / pyf.dimTemperature)
    phi_hbya = pyf.surfaceScalarField(
        pyf.Word("phiHbyA"), fvc.flux(u) + fvc.flux(u) * fvc.interpolate(t) * flux_unit
    )
    pyf.constrainPressure(p_rgh, u, phi_hbya, rauf)
    p_rgh.correctBoundaryConditions()
    return np.asarray(fvc.snGrad(p_rgh).ref()["walls"])


def _update_velocity_buoyant(u: Any, rau: Any, t: Any) -> np.ndarray:
    """``U + rAU*reconstruct(flux(U)*snGrad(T)/rAUf)``, U standing in for HbyA."""
    numerator = fvc.flux(u) * fvc.snGrad(t) * _unit(pyf.dimLength / pyf.dimTemperature)
    return _internal(u + rau * fvc.reconstruct(numerator / fvc.interpolate(rau)))


def _matrix_apply(matrix: Any, psi: Any) -> np.ndarray:
    """M & psi from the bound accessors: A()*psi - H() (per unit volume)."""
    a = _internal(matrix.A())
    h = _internal(matrix.H())
    x = np.asarray(psi.internalField())
    return a[:, None] * x - h if x.ndim == 2 else a * x - h


def _relaxed_diagonal(matrix: Any, alpha: float) -> np.ndarray:
    """A() of the matrix after fvMatrix::relax(alpha): the relaxed diagonal per unit volume."""
    matrix.relax(alpha)
    return _internal(matrix.A())


def _bounded(t: Any, lower: float) -> np.ndarray:
    """The cells of a copy of T after ``Foam::bound``, then its linear face values."""
    field = volScalarField(t)
    pyf.bound(field, pyf.dimensionedScalar("lower", pyf.dimTemperature, lower))
    return np.concatenate(
        [np.asarray(field.internalField()), _with_walls(fvc.interpolate(field).ref())]
    )


def _set_field(field: Any, values: np.ndarray | None, correct: bool = True) -> None:
    """Copy pushed values into the field and persist 0/<name> for neon.

    On two ranks *values* are those of rank 0, then those of rank 1.
    """
    # correct=False for a fixedFluxPressure field, which may not evaluate its boundary
    # before constrainPressure gave it a gradient
    assert values is not None
    view = np.asarray(field.internalField())
    own = values[: len(view)] if pyf.Pstream.master() else values[-len(view) :]
    view[:] = own.reshape(view.shape)
    if correct:
        field.correctBoundaryConditions()
    pyf.write(field)


def run() -> None:
    """Read the mesh and the fields, then serve requests.

    Everything lives in this frame for the whole serve loop — the operator
    closures capture the fields, but ``args``/``runtime``/``mesh`` must
    stay referenced too (pybFoam holds raw references across these objects).
    """
    args = arg_list("ofOpsWorker")
    runtime = pyf.Time(args)
    mesh = pyf.fvMesh(runtime)

    t = volScalarField.read_field(mesh, "T")
    u = volVectorField.read_field(mesh, "U")
    gamma = volScalarField.read_field(mesh, "Gamma")
    dt = volScalarField.read_field(mesh, "DT")
    rau = volScalarField.read_field(mesh, "rAU")
    ratu = volScalarField.read_field(mesh, "rAtU")
    p_rgh = volScalarField.read_field(mesh, "p_rgh")
    phi = pyf.createPhi(u)
    centres = np.array(mesh.C().internalField())

    ops: dict[tuple[str, tuple[str, ...]], Op] = {
        ("mesh.C", ()): lambda s, d: centres,
        ("mesh.C.walls", ()): lambda s, d: _with_walls(mesh.C()),
        ("field.get", ("T",)): lambda s, d: np.array(t.internalField()),
        ("field.get", ("U",)): lambda s, d: np.array(u.internalField()),
        ("field.get", ("Gamma",)): lambda s, d: np.array(gamma.internalField()),
        ("field.get", ("DT",)): lambda s, d: np.array(dt.internalField()),
        ("field.get", ("rAU",)): lambda s, d: np.array(rau.internalField()),
        ("field.get", ("rAtU",)): lambda s, d: np.array(ratu.internalField()),
        ("field.get", ("p_rgh",)): lambda s, d: np.array(p_rgh.internalField()),
        ("field.set", ("T",)): lambda s, d: _set_field(t, d),
        ("field.set", ("U",)): lambda s, d: _set_field(u, d),
        ("field.set", ("Gamma",)): lambda s, d: _set_field(gamma, d),
        ("field.set", ("DT",)): lambda s, d: _set_field(dt, d),
        ("field.set", ("rAU",)): lambda s, d: _set_field(rau, d),
        ("field.set", ("rAtU",)): lambda s, d: _set_field(ratu, d),
        ("field.set", ("p_rgh",)): lambda s, d: _set_field(p_rgh, d, correct=False),
        ("mesh.Cf", ()): lambda s, d: _with_walls(mesh.Cf()),
        ("mesh.magSf", ()): lambda s, d: _with_walls(mesh.magSf()),
        ("fvc.snGrad", ("T",)): lambda s, d: _with_walls(fvc.snGrad(t, scheme=s).ref()),
        ("constrainPressure", ("p_rgh", "U", "rAU", "T")): lambda s, d: _constrain_pressure(
            p_rgh, u, rau, t
        ),
        ("updateVelocityBuoyant", ("U", "rAU", "T")): lambda s, d: _update_velocity_buoyant(
            u, rau, t
        ),
        ("flux.update", ("U",)): lambda s, d: phi.assign(fvc.flux(u)),
        ("fvc.interpolate", ("T",)): lambda s, d: _internal(fvc.interpolate(t)),
        ("fvc.flux", ("U",)): lambda s, d: _internal(fvc.flux(u)),
        ("phi", ()): lambda s, d: _with_walls(phi),
        ("flux.written", ()): lambda s, d: _with_walls(
            surfaceScalarField.read_field(mesh, "phiWritten", False)
        ),
        ("bound", ("T",)): lambda s, d: _bounded(t, float(s)),
        ("fvc.grad", ("T",)): lambda s, d: _internal(fvc.grad(t)),
        ("fvc.gradTensor", ("U",)): lambda s, d: _internal(fvc.grad(u, scheme=grad_scheme(s))),
        ("fvc.div", ("phi",)): lambda s, d: _internal(fvc.div(phi)),
        ("fvc.div", ("phi", "T")): lambda s, d: _internal(
            fvc.div(phi, t, scheme=div_scheme(s, "T"))
        ),
        ("fvc.div", ("phi", "U")): lambda s, d: _internal(
            fvc.div(phi, u, scheme=div_scheme(s, "U"))
        ),
        ("fvc.simplecFluxCorrection", ("rAU", "rAtU", "T")): lambda s, d: _internal(
            fvc.interpolate(ratu - rau) * fvc.snGrad(t, scheme=s) * mesh.magSf()
        ),
        ("fvc.laplacian", ("Gamma", "T")): lambda s, d: _internal(fvc.laplacian(gamma, t)),
        ("fvc.laplacian", ("Gamma", "U")): lambda s, d: _internal(fvc.laplacian(gamma, u)),
        ("fvc.laplacian", ("DT", "T")): lambda s, d: _internal(fvc.laplacian(dt, t, scheme=s)),
        ("fvm.div", ("phi", "T")): lambda s, d: _matrix_apply(
            fvScalarMatrix(fvm.div(phi, t, scheme=div_scheme(s, "T"))), t
        ),
        ("fvm.div", ("phi", "U")): lambda s, d: _matrix_apply(
            fvVectorMatrix(fvm.div(phi, u, scheme=div_scheme(s, "U"))), u
        ),
        ("fvm.div.relax.A", ("phi", "U")): lambda s, d: _relaxed_diagonal(
            fvVectorMatrix(fvm.div(phi, u)), float(s)
        ),
        ("fvm.div.flux", ("phi", "T")): lambda s, d: _internal(
            fvScalarMatrix(fvm.div(phi, t)).flux()
        ),
        ("fvm.laplacian", ("Gamma", "T")): lambda s, d: _matrix_apply(
            fvScalarMatrix(fvm.laplacian(gamma, t)), t
        ),
        ("fvm.laplacian.flux", ("Gamma", "T")): lambda s, d: _internal(
            fvScalarMatrix(fvm.laplacian(gamma, t)).flux()
        ),
        ("fvm.laplacian", ("Gamma", "U")): lambda s, d: _matrix_apply(
            fvVectorMatrix(fvm.laplacian(gamma, u)), u
        ),
    }
    serve_ops(ops)


def main() -> None:
    run()


if __name__ == "__main__":
    main()
