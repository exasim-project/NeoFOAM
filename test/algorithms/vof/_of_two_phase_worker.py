# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Persistent pybFoam worker of the two-phase parity tests, for one staged case."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
from _of_parity_worker import _generate_mesh, _set_field, _write_initial_fields
from _worker_protocol import _Ops, _serve
from pybFoam import fvc, multiphase, surfaceScalarField, volScalarField, volVectorField

# The cases' patches that carry faces, in their mesh (and NeoN face) order; frontAndBack is empty.
_PATCHES = ("walls", "atmosphere")


def _with_patches(mesh: Any, field: Any) -> np.ndarray:
    """Internal then boundary values of every non-empty patch, in patch order."""
    names = [name for name in _PATCHES if mesh.boundary().findPatchID(name) >= 0]
    return np.concatenate(
        [np.asarray(field.internalField())] + [np.asarray(field[name]) for name in names]
    )


class _TwoPhase:
    """interFoam's mixture terms on the case's alpha.water."""

    def __init__(self, mesh: Any, fields: dict[str, Any]) -> None:
        self.mesh = mesh
        self.t, self.u, self.phi, self.rau = (fields[n] for n in ("T", "U", "phi", "rAU"))
        self.mixture = multiphase.immiscibleIncompressibleTwoPhaseMixture(self.u, self.phi)
        self.alpha1 = self.mixture.alpha1()

    def rho(self) -> Any:
        alpha2 = volScalarField(pyf.Word("alpha2"), -self.alpha1 + 1.0)
        return volScalarField(
            pyf.Word("rho"),
            self.alpha1 * self.mixture.rho1() + alpha2 * self.mixture.rho2(),
        )

    def nu(self) -> Any:
        self.mixture.correct()
        return volScalarField(pyf.Word("nuMixture"), self.mixture.nu())

    def rho_phi(self) -> Any:
        return surfaceScalarField(pyf.Word("rhoPhi"), fvc.interpolate(self.rho()) * self.phi)

    def rauf(self) -> Any:
        return surfaceScalarField(pyf.Word("rAUf"), fvc.interpolate(self.rau))

    def ops(self) -> _Ops:
        mesh = self.mesh
        alpha = ("alpha.water",)
        return {
            ("field.get", alpha): lambda d: np.array(self.alpha1.internalField()),
            ("field.set", alpha): lambda d: _set_field(self.alpha1, d),
            ("twoPhase.density", alpha): lambda d: _with_patches(mesh, self.rho()),
            ("twoPhase.viscosity", alpha): lambda d: _with_patches(mesh, self.nu()),
            ("twoPhase.rhoPhi", alpha): lambda d: _with_patches(mesh, self.rho_phi()),
            ("twoPhase.interpolate", ("rAU",)): lambda d: _with_patches(mesh, self.rauf()),
            ("twoPhase.multiply", ("T", "rAU")): lambda d: _with_patches(
                mesh, volScalarField(pyf.Word("TrAU"), self.t * self.rau)
            ),
        }


def _run(case_dir: Path) -> None:
    """Generate the mesh and inputs, read the fields, then serve requests."""
    os.chdir(case_dir)
    # pybFoam holds raw references across these objects: they stay in this frame while serving
    arg_list = pyf.argList(["ofTwoPhaseParityWorker"])
    runtime = pyf.Time(arg_list)
    _generate_mesh(case_dir, runtime)
    _write_initial_fields(case_dir, ("setExprFields",))
    mesh = pyf.fvMesh(runtime)

    t = volScalarField.read_field(mesh, "T")
    u = volVectorField.read_field(mesh, "U")
    rau = volScalarField.read_field(mesh, "rAU")
    phi = pyf.createPhi(u)
    centres = np.array(mesh.C().internalField())
    volumes = np.array(mesh.V())

    ops: _Ops = {
        ("mesh.C", ()): lambda d: centres,
        ("mesh.V", ()): lambda d: volumes,
        ("mesh.nInternalFaces", ()): lambda d: np.array(
            [len(np.asarray(mesh.Sf().internalField()))]
        ),
        ("field.get", ("T",)): lambda d: np.array(t.internalField()),
        ("field.get", ("U",)): lambda d: np.array(u.internalField()),
        ("field.get", ("rAU",)): lambda d: np.array(rau.internalField()),
        ("field.set", ("T",)): lambda d: _set_field(t, d),
        ("field.set", ("U",)): lambda d: _set_field(u, d),
        ("field.set", ("rAU",)): lambda d: _set_field(rau, d),
        ("flux.update", ("U",)): lambda d: phi.assign(fvc.flux(u)),
    }
    two_phase = _TwoPhase(mesh, {"T": t, "U": u, "phi": phi, "rAU": rau})
    ops |= two_phase.ops()
    print("#READY", flush=True)
    _serve(ops)


if __name__ == "__main__":
    _run(Path(sys.argv[1]).resolve())
